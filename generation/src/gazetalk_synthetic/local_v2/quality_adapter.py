"""Prompt-only feasibility guidance around the preserved gv2/budget adapters.

No generated utterance is rewritten into a canned answer. All original validators,
one-copula relation, word limits, schedules and complete three-stage calls remain.
"""
from contextlib import contextmanager
import re
from .common import *
from gazetalk_synthetic import generate as gen
from . import budget_adapter, baseline_adapter

def copula_options(message):
    return [{'omitted_token':m.group(),'core_surface':(message[:m.start()]+message[m.end():]).strip()}
            for m in re.finditer(r'\b(?:is|are|was|were)\b',message,re.I)]

def turn_budgets(contract):
    rr=[];profile=contract['job']['profile'];limit=budget_adapter.HARD_LIMITS[profile]
    for i,t in enumerate(contract['source_schedule']['turns']):
        types={e['type'] for e in t['events']}
        prefix=int(i>0 and contract['source_schedule']['turns'][i-1]['support_strategy_after']=='yes-no confirmation when support is needed')
        filler=int('filled_pause' in types);deleted=int('agrammatic_omission' in types)
        rr.append({'turn':i+1,'hard_surface_words':limit,'reserved_filler':filler,'reserved_confirmation_prefix':prefix,
            'single_copula_deleted':bool(deleted),'normal_words_that_fit_without_other_loss':min(limit+deleted-filler-prefix,contract['source_schedule']['style_specification']['content_plan_hard_maximum'])})
    return rr

@contextmanager
def installed(contract):
    names=['build_content_plan_prompt','build_patient_prompt'];old={n:getattr(gen,n) for n in names}
    def plan_prompt(job,schedule):
        system,user=old['build_content_plan_prompt'](job,schedule)
        user+='\n\nFeasibility guidance (unchanged hard constraints): '+json.dumps(turn_budgets(contract))
        user+='\nChoose one concrete noun anchor and keep its actual noun form naturally in EVERY normal/altered message AND in each content_units list. Do not rely on automatic anchor insertion. Each content unit is a complete small meaning concept, not a token list: keep phrases such as "wrong date", "too much water", or "lower volume" together. Put the minimal requested detail into one/two units before optional actor/time/context. Do not demand a named title for a generic what/which item question; a kind or distinguishing property is allowed unless name/title is explicitly requested. A WHEN activity question needs a concrete step; an enjoy/prefer ABOUT question needs an aspect. Broad action questions can be answered by an appropriate action.'
        if job['profile']=='broca':
            user+='\nFor a scheduled grammar omission, create a grammatical normal clause with a single removable is/are/was/were AND the actual requested answer. An action can fit a copula clause: "My plan is to check the badge."; an item kind can fit "The booklet was about gardens."; a problem can fit "The badge was damaged." These generic examples are not prescribed answers. Do not change an action question into a bare problem/property. Non-omission turns can use any short grammatical clause. Keep the selected answer, anchor and temporal facts coherent across all turns.'
        return system,user
    def patient_prompt(**kw):
        system,user=old['build_patient_prompt'](**kw)
        types={e['type'] for e in kw['planned_events']}
        if 'agrammatic_omission' in types:
            user+='\n\nSingle-omission core options mechanically derived from the normal plan: '+json.dumps(copula_options(kw['content_turn']['intended_message']))
            user+='\nChoose one core without deleting/substituting other words. Add exactly the scheduled um/uh and only a justified confirmation prefix. This is a planning aid, not postprocessing; the actual generated surface must pass the original validators.'
        if types&{'word_finding_failure','cued_retrieval_attempt'}:
            user+='\nPreserve the short surrounding proposition while searching for the supplied target. Do not return only a target description. Reserve exactly one filler when scheduled, none otherwise, and preserve the required repair outcome inside the unchanged word limit.'
        return system,user
    gen.build_content_plan_prompt=plan_prompt;gen.build_patient_prompt=patient_prompt
    try:yield
    finally:
        for n,f in old.items():setattr(gen,n,f)

def generate(client,contract,gate):
    with installed(contract):result=budget_adapter.generate(client,contract,gate)
    result['trace'].update(adapter_version='gv2-budget-feasibility-candidate-v1',
        feasibility_word_budgets=turn_budgets(contract),surface_rewritten_by_quality_adapter=False)
    result['record']['variant']='candidate_feasibility_v1'
    return result
