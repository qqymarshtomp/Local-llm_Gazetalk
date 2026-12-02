"""Frozen prior exact checks, separated from model/judge import dependencies."""
import re
WORD_RE=re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?",re.UNICODE)
def words(text):return [w.replace('’',"'") for w in WORD_RE.findall(text.lower())]
def check_single_copula(*args,**kwargs):
    from .baseline_adapter import check_single_copula as check
    return check(*args,**kwargs)

FUNCTION_WORDS=set('a an the is are was were am be been being i you he she it we they my your his her our their to of in on at for with from by and or do does did have has had'.split())

def hard_checks(case,strict_copula=False):
    issues=[];events=case['scheduled_events'];types={e['type'] for e in events}
    surface=case['patient'];normal=case['normal_plan']
    n=len(re.findall(r'\b(?:um|uh)\b',surface,re.I))
    if n!=int('filled_pause' in types):issues.append('exact_filler_schedule')
    if 'agrammatic_omission' in types:
        if strict_copula:
            try:check_single_copula(normal,surface,case['therapist'].lower().startswith('did you say'))
            except ValueError:issues.append('exact_single_copula_omission')
        else:
            a=words(normal);b=[w for w in words(surface) if w not in {'um','uh'}]
            if case['therapist'].lower().startswith('did you say') and b and b[0] in {'yes','no','actually'}:b=b[1:]
            if not any(w in FUNCTION_WORDS and a[:i]+a[i+1:]==b for i,w in enumerate(a)):
                issues.append('exact_single_function_word_omission')
    for e in events:
        if e['type']=='word_finding_failure' and e.get('repair_outcome') in {'requires_partner_cue','unsuccessful'}:
            target=e.get('target') or case.get('lexical_target')
            # Literal lexical presence only. Semantic synonyms still require the judge.
            if target:
                a,b=words(surface),words(target)
                if b and any(a[i:i+len(b)]==b for i in range(len(a)-len(b)+1)):
                    issues.append('unresolved_target_was_fluently_present')
    return sorted(set(issues))

