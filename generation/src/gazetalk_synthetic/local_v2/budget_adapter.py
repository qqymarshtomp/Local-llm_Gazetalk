"""Single intervention: shorter Anomic lexical plans and explicit word reservation."""
from .common import *
import copy
from contextlib import contextmanager
from gazetalk_synthetic import generate as gen
from . import baseline_adapter as base

MAX_LEXICAL_PLAN_WORDS=6
HARD_LIMITS={'anomic':12,'broca':10,'wernicke':12,'global':7}
def lexical_budget(turn,scheduled,preceding=None):
    types={e['type'] for e in scheduled['events']}
    if not types&{'word_finding_failure','cued_retrieval_attempt'}:return None
    target_words=len(base.words(turn.get('lexical_target') or ''))
    filler=int('filled_pause' in types);prefix=int(preceding=='yes-no confirmation when support is needed')
    n=len(base.words(turn['intended_message']))
    outcome=next((e['repair_outcome'] for e in scheduled['events'] if e['type']=='word_finding_failure'),None)
    surrounding=n-target_words
    remaining=12-filler-prefix-surrounding
    return {'intact_plan_words':n,'intact_plan_maximum':MAX_LEXICAL_PLAN_WORDS,'target_words':target_words,
        'surrounding_words':surrounding,'reserved_filler_words':filler,'reserved_confirmation_words':prefix,
        'remaining_for_target_search_and_repair':remaining,'repair_outcome':outcome,
        'hard_maximum':12,'circumlocution_prompt_maximum':min(4,remaining-(target_words if outcome=='successful_independent' else 0))}

def check_budget(plan,contract):
    if contract['job']['profile']!='anomic':return
    for t,s in zip(plan['turns'],contract['source_schedule']['turns']):
        if {e['type'] for e in s['events']}&{'word_finding_failure','cued_retrieval_attempt'}:
            if len(base.words(t['intended_message']))>MAX_LEXICAL_PLAN_WORDS:
                raise ValueError('Length-budget adapter: scheduled Anomic lexical-search normal plan must have at most six words, including the target. Keep the requested information and concrete anchor; shorten optional context before realization.')

@contextmanager
def installed(contract,gate):
    with base.installed(contract,gate):
        names=['build_content_plan_prompt','validate_content_plan','build_patient_prompt'];old={n:getattr(gen,n) for n in names}
        def plan_prompt(job,schedule):
            system,user=old['build_content_plan_prompt'](job,schedule)
            if job['profile']=='anomic':
                constrained=[i+1 for i,s in enumerate(schedule['turns']) if {e['type'] for e in s['events']}&{'word_finding_failure','cued_retrieval_attempt'}]
                if constrained:user+='\n\nLexical word-reservation adapter: for normal plans on patient turns '+json.dumps(constrained)+', use at most SIX words INCLUDING the lexical target. Preserve the answer-bearing detail and concrete anchor. Use a short idiomatic clause; remove optional time, companion or secondary detail already present in the question. This leaves room for the scheduled search/repair and filler within the unchanged 12-word hard surface limit. Other turns retain existing rules.'
            return system,user
        def plan_validate(p,schedule):check_budget(p,contract);return old['validate_content_plan'](p,schedule)
        def patient_prompt(**kw):
            system,user=old['build_patient_prompt'](**kw)
            if kw['job']['profile']=='anomic':
                b=lexical_budget(kw['content_turn'],kw['schedule']['turns'][kw['patient_turn_index']-1],kw.get('preceding_strategy'))
                if b:user+='\n\nLexical word-reservation contract (data): '+json.dumps(b)+'\nKeep the short surrounding proposition. Use a compact target-linked search phrase, ideally at most four words. Leave room for the required repaired target when successful_independent is scheduled. Add exactly the scheduled filler; do not add secondary scene details. Keep the visible response within the unchanged hard limit, while preserving actual search/repair evidence rather than only a filler.'
            return system,user
        for n,f in [('build_content_plan_prompt',plan_prompt),('validate_content_plan',plan_validate),('build_patient_prompt',patient_prompt)]:setattr(gen,n,f)
        try:yield
        finally:
            for n,f in old.items():setattr(gen,n,f)

def generate(client,contract,gate):
    with installed(contract,gate):
        record,trace=gen._generate_one_dialogue(client=client,job=contract['job'],seed=SEED,max_attempts=3,retry_wait=.25,request_pause=0)
    assert trace['behaviour_schedule']==contract['source_schedule'] and gate.accepted
    record.update(dialogue_id=contract['repaired_dialogue_id'],source_dialogue_id=contract['source_dialogue_id'],data_version=VERSION,split='train',persona_family=contract['job']['persona_family'])
    audits=[]
    if contract['job']['profile']=='anomic':
        for i,t in enumerate(trace['turn_traces']):
            b=lexical_budget(t['content_plan'],trace['behaviour_schedule']['turns'][i],trace['behaviour_schedule']['turns'][i-1]['support_strategy_after'] if i else None)
            if b:audits.append({'turn':i+1,**b,'actual_surface_words':len(base.words(t['patient_output']['surface_utterance']))})
    trace.update(dialogue_id=record['dialogue_id'],source_dialogue_id=contract['source_dialogue_id'],data_version=VERSION,
        adapter_version='gv2-lexical-budget-20261011',plan_gate_assessments=gate.records,accepted_answer_contract=gate.accepted,
        lexical_budget_audit=audits,usage_note='complete ledger includes all stage attempts and process/final reviews')
    return {'job':contract['job'],'job_hash':digest(contract['job']),'record':record,'trace':trace,
        'api_requests':client.requests,'plan_gate_requests':[r['request_id'] for r in gate.records],
        'source_dialogue_id':contract['source_dialogue_id'],'contract_hash':digest(contract)}
