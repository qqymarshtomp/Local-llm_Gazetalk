"""Generic scoped adapter, no per-case expected answers. Frozen v2 is unmodified."""
from contextlib import contextmanager
import copy,re
from .common import *
from gazetalk_synthetic import generate as gen, controlled_schema as cs

PLAN_ADDENDUM='''
Generic alignment adapter gv1 (apply identically to all cases):
Keep the supplied opening question EXACTLY. Build a NEW coherent three-turn plan
from the scenario and scheduled events; do not weaken the question to fit an answer.
Before writing turn 1, identify the minimum information requested:
- which/what kind asks for a specific kind or distinguishing property;
- what problem asks for what went wrong, not just what activity occurred;
- where/when/who asks for a place/time/person as appropriate;
- action questions ask for the action; open follow-ups allow compatible new detail.
Put the answer-bearing content first in content_units, before optional context.
Make that information short enough for this profile's surface budget. Global may
use one or two SALIENT units; brevity must not erase the answer. Plan enough room
for any scheduled filler, cue or Yes/No prefix. Facts may be ordinary fictional
details; avoid identifying people. Keep one actual concrete noun anchor naturally
in all three planned messages and content-unit lists, including altered messages.
Do not force unnatural sentences just to repeat the anchor, and do not let anchor
normalization silently replace a noun with a verb. Choose a compatible situation.
Maintain actor, object, property, time and place consistently through all turns.
Unless linked retrieval or confirmation requires repetition, add a compatible
new detail, then an outcome in the correct tense. A forced-choice distractor must
not replace an already established fact. A planned mismatch changes exactly one
detail; follow the frozen rule for continuing its visible interpretation. A normal
plan stays grammatical even when its later surface has impairment.
For a scheduled agrammatic_omission, this adapter uses ONE copula omission:
write a short intact clause containing is/are/was/were and an explicit predicate
(e.g. adjective or location), so deleting ONLY that copula creates an actual
grammar gap. Keep every other word. Do not merely drop an optional article. This
is a deliberately narrow operational subtype, not a complete account of aphasia.
For a semantic substitution keep the normal referent stable. If a later confirmation
returns to the intended word, surface it as an explicit correction, not a silent Yes.
Preserve every schema field, three-stage workflow and scheduled event.
'''

PATIENT_ADDENDUM='''
Generic alignment adapter gv1:
Answer the ACTUAL current question with its minimal requested information. Preserve
answer-bearing detail ahead of optional scene context. Do not add arbitrary content
just to sound fluent, and do not delete extra grammar to hit the nominal length.
Scheduled impairment applies only to its specified scope. A retrieval failure may
hide the target, but keep the surrounding proposition; a mismatch may change one
planned detail, not unrelated facts. For limited information retain the central
answer in one or two meaningful units, not merely the topic/activity.
When agrammatic_omission is scheduled, copy the intact short clause and omit exactly
ONE is/are/was/were copula, preserving every other word. Add only the scheduled um/uh
and, if required, a Yes/No/Actually confirmation prefix. Never remove an additional
article, preposition, subject, or content word. Other impairment events retain their
existing rules; no impairment is required unless it is scheduled on this turn.
For Did you SAY X?, Yes must accurately acknowledge the quoted proposition. If you
are changing its concrete detail, use No or Actually explicitly. An unambiguous
pronoun resolution to the same established entity is allowed and is not a new fact.
Check all earlier visible turns as well as this plan for consistency. Preserve a
previously selected option; never silently switch to the distractor.
'''

def check_plan(p,contract):
    if p['opening_therapist_utterance']!=contract['opening_question']:
        raise ValueError('Keep the original opening question exactly; no weakening.')
    if any(a.get('type')=='scenario_anchor_binding' for a in p.get('normalization_actions',[])):
        raise ValueError('Plan an explicit concrete noun anchor that appears naturally in every visible message and content-unit list, so no automatic anchor replacement is needed.')
    for t,s in zip(p['turns'],contract['source_schedule']['turns']):
        if any(e['type']=='agrammatic_omission' for e in s['events']):
            if not re.search(r'\b(?:is|are|was|were)\b',t['intended_message'],re.I):
                raise ValueError('Scheduled agrammatism requires a short grammatical clause with one copula is/are/was/were available for omission.')
    return p

def check_single_copula(intended,surface,confirmation=False):
    a=cs.WORD_RE.findall(intended.lower());b=[w for w in cs.WORD_RE.findall(surface.lower()) if w not in {'um','uh'}]
    if confirmation and b and b[0] in {'yes','no','actually'}:b=b[1:]
    if not any(w in {'is','are','was','were'} and a[:i]+a[i+1:]==b for i,w in enumerate(a)):
        raise ValueError('Agrammatism must delete exactly one copula from the intact clause, without other deletions, substitutions or additions (apart from scheduled filler/confirmation prefix).')

@contextmanager
def installed(contract):
    names=['build_content_plan_prompt','validate_content_plan','build_patient_prompt','validate_patient_turn']
    old={n:getattr(gen,n) for n in names};current={}
    def plan_prompt(job,schedule):
        system,user=old['build_content_plan_prompt'](job,schedule)
        return system,user+'\n\n'+PLAN_ADDENDUM+'\nFixed opening question (data):\n'+json.dumps(contract['opening_question'])
    def plan_validate(p,schedule):return check_plan(old['validate_content_plan'](p,schedule),contract)
    def patient_prompt(**kw):
        current.clear();current.update(copy.deepcopy(kw));system,user=old['build_patient_prompt'](**kw)
        return system,user+'\n\n'+PATIENT_ADDENDUM
    def patient_validate(p,**kw):
        p=old['validate_patient_turn'](p,**kw)
        if any(e['type']=='agrammatic_omission' for e in kw['planned_events']):
            check_single_copula(kw['content_turn']['intended_message'],p['surface_utterance'],
                kw.get('preceding_strategy')=='yes-no confirmation when support is needed')
        return p
    for n,f in [('build_content_plan_prompt',plan_prompt),('validate_content_plan',plan_validate),('build_patient_prompt',patient_prompt),('validate_patient_turn',patient_validate)]:setattr(gen,n,f)
    try:yield
    finally:
        for n,f in old.items():setattr(gen,n,f)

