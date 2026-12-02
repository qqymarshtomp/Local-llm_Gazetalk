"""GV2: frozen v2 workflow with a plan gate and audited runtime-only adapters."""
from contextlib import contextmanager
import copy,re
from .common import *
from gazetalk_synthetic import generate as gen,controlled_schema as cs,constraints
from .prior_adapter import PLAN_ADDENDUM,PATIENT_ADDENDUM,check_plan
from .plan_gate import Gate

UNICODE_WORD_RE=re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?",re.UNICODE)
def words(text):return [w.replace('’',"'") for w in UNICODE_WORD_RE.findall(text.lower())]
@contextmanager
def unicode_tokens():
    old1,old2=cs.WORD_RE,constraints.WORD_RE
    cs.WORD_RE=constraints.WORD_RE=UNICODE_WORD_RE
    try:yield
    finally:cs.WORD_RE,constraints.WORD_RE=old1,old2

def check_single_copula(intended,surface,confirmation=False):
    a=words(intended);b=[w for w in words(surface) if w not in {'um','uh'}]
    if confirmation and b and b[0] in {'yes','no','actually'}:b=b[1:]
    if not any(w in {'is','are','was','were'} and a[:i]+a[i+1:]==b for i,w in enumerate(a)):
        raise ValueError('Agrammatism must delete exactly one copula, retaining all other words except the scheduled filler/confirmation prefix.')

def required_answer_units(assessment,turn,events):
    units=list(assessment['answer_units']);types={e['type'] for e in events}
    if 'comprehension_mismatch' in types:
        units=[u for u in units if cs._contains_content_unit(turn.get('misunderstood_message') or '',u)]
    targets=[e.get('target') for e in events if e['type'] in {'semantic_paraphasia','word_finding_failure','cued_retrieval_attempt'}]
    return [u for u in units if not any(t and (cs._contains_content_unit(u,t) or cs._contains_content_unit(t,u)) for t in targets)]

def check_answer_retention(surface,assessment,turn,events):
    for u in required_answer_units(assessment,turn,events):
        if not cs._contains_content_unit(surface,u):raise ValueError('First answer lost required answer-bearing content outside its scheduled impairment: '+u)

def normalise_grounded(raw,content_turn,question,normalizer=cs.normalise_patient_turn):
    output=normalizer(copy.deepcopy(raw),content_turn)
    events={e['type'] for e in raw.get('realised_events',[])}
    quote=re.fullmatch(r'Did you say, "(.*)"\?',question)
    if not quote or not {'limited_information','supported_choice_response'}<=events:return output
    if not re.match(r'^yes\b',str(raw.get('surface_utterance','')),re.I):return output
    if not any(a.get('type')=='limited_information_content_fallback' for a in output.get('normalization_actions',[])):return output
    candidates=[u for u in content_turn['content_units'] if cs._contains_content_unit(quote[1],u)
                and cs._contains_content_unit(raw['surface_utterance'],u)]
    if not candidates:raise ValueError('Confirmation compression has no quoted content unit in the raw answer; supply a grounded answer instead of adding a new fact.')
    if any(cs._contains_content_unit(output['surface_utterance'],u) for u in candidates):return output
    selected=min(candidates,key=lambda u:len(cs.WORD_RE.findall(u)))
    temporary=copy.deepcopy(content_turn);temporary['content_units']=[selected];temporary['misunderstood_content_units']=[]
    output=normalizer(copy.deepcopy(raw),temporary)
    if not cs._contains_content_unit(output['surface_utterance'],selected):raise ValueError('Grounded compression failed.')
    output['normalization_actions'].append({'type':'grounded_quoted_unit_compaction','selected_content':selected,
        'evidence':'unit present in raw response, intact plan, and immediate confirmation quote','adapter_version':'alignment-gv2-20261003'})
    return output

@contextmanager
def installed(contract,gate):
    names=['build_content_plan_prompt','validate_content_plan','build_patient_prompt','validate_patient_turn','normalise_patient_turn']
    old={n:getattr(gen,n) for n in names};current={};first={}
    def plan_prompt(job,schedule):
        system,user=old['build_content_plan_prompt'](job,schedule)
        return system,user+'\n\n'+PLAN_ADDENDUM.replace('gv1','gv2')+'''\nA separate plan audit will check the FIRST answer before patient realization.
A specific fact delayed to the second answer does not fix an empty first answer.
When asked what you check ON a map, say the checked detail; when asked what you
write IN a diary, name the content. These are general examples, not your scenario.
For what you enjoy/prefer ABOUT an activity, state the aspect or feature. For what
you do WHEN doing an activity, state a concrete step rather than repeat its name.
Keep clauses short enough for later fillers and confirmation prefixes, and use
atomic content_units for the answer-bearing detail.\nFixed opening question:\n'''+json.dumps(contract['opening_question'])
    def plan_validate(p,schedule):
        check_plan(old['validate_content_plan'](p,schedule),contract)
        first.clear();first.update(gate(p));return p
    def patient_prompt(**kw):
        current.clear();current.update(copy.deepcopy(kw));system,user=old['build_patient_prompt'](**kw)
        extra=PATIENT_ADDENDUM.replace('gv1','gv2')
        if kw['patient_turn_index']==1:
            extra+='\nThe separate plan audit identified these minimal answer units: '+json.dumps(first['answer_units'])
            extra+='\nRetain those units unless the scheduled target impairment explicitly changes/hides that unit. Preserve other answer units. Never merely restate the activity or setting.'
        return system,user+'\n\n'+extra
    def patient_normalize(p,turn):
        output=normalise_grounded(p,turn,current.get('therapist_utterance',''),old['normalise_patient_turn'])
        p.clear();p.update(output);return p
    def patient_validate(p,**kw):
        p=old['validate_patient_turn'](p,**kw)
        if current.get('patient_turn_index')==1:check_answer_retention(p['surface_utterance'],first,kw['content_turn'],kw['planned_events'])
        if any(e['type']=='agrammatic_omission' for e in kw['planned_events']):
            check_single_copula(kw['content_turn']['intended_message'],p['surface_utterance'],kw.get('preceding_strategy')=='yes-no confirmation when support is needed')
        quote=re.fullmatch(r'Did you say, "(.*)"\?',current.get('therapist_utterance',''))
        if kw['profile']=='global' and quote and re.match(r'^yes\b',p['surface_utterance'],re.I):
            if not any(cs._contains_content_unit(quote[1],u) and cs._contains_content_unit(p['surface_utterance'],u) for u in kw['content_turn']['content_units']):
                raise ValueError('Affirmative Global confirmation must retain a content unit from the immediate quoted question, not an unrelated earlier detail.')
        return p
    with unicode_tokens():
        for n,f in [('build_content_plan_prompt',plan_prompt),('validate_content_plan',plan_validate),('build_patient_prompt',patient_prompt),('validate_patient_turn',patient_validate),('normalise_patient_turn',patient_normalize)]:setattr(gen,n,f)
        try:yield
        finally:
            for n,f in old.items():setattr(gen,n,f)

