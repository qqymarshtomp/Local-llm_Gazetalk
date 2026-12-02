"""Generation-only feasibility checks. Never repairs utterances or changes v2 rules."""
from .common import *
from .baseline_adapter import words,required_answer_units,unicode_tokens,check_single_copula
from gazetalk_synthetic import controlled_schema as cs
from .budget_adapter import HARD_LIMITS
from .quality_adapter import copula_options
from .plan_gate import Gate

def inspect_plan(plan,contract,answer=None):
    profile=contract['job']['profile'];limit=HARD_LIMITS[profile]
    issues=[];warnings=[];turns=[]
    scheduled=contract['source_schedule']['turns']
    if len(plan['turns'])!=len(scheduled):issues.append('turn_count_mismatch')
    if plan['opening_therapist_utterance']!=contract['opening_question']:issues.append('opening_question_changed')
    for i,(t,s) in enumerate(zip(plan['turns'],scheduled)):
        types={e['type'] for e in s['events']};filler=int('filled_pause' in types)
        preceding=scheduled[i-1]['support_strategy_after'] if i else None
        prefix=int(preceding=='yes-no confirmation when support is needed')
        row={'turn':i+1,'surface_limit':limit,'scheduled_filler_words':filler,'required_prefix_words':prefix,
             'normal_words':len(words(t['intended_message'])),'formal_lower_bound':None}
        if 'agrammatic_omission' in types:
            options=copula_options(t['intended_message'])
            # The frozen patient validator requires a Yes/No/Actually prefix
            # after the fixed confirmation strategy, even at preflight time.
            row['copula_core_word_counts']=[len(words(o['core_surface'])) for o in options]
            if not options:issues.append(f'turn_{i+1}:no_removable_copula')
            else:
                lower=min(row['copula_core_word_counts'])+filler+prefix;row['formal_lower_bound']=lower
                if lower>limit:issues.append(f'turn_{i+1}:exact_copula_surface_cannot_fit:{lower}>{limit}')
                witnesses=[];witness_failures=[]
                for option in options:
                    surface=('Yes, ' if prefix else '')+option['core_surface']+(', um.' if filler else '')
                    with unicode_tokens():
                        retained=[u for u in t.get('content_units',[]) if cs._contains_content_unit(surface,u)]
                        raw={'surface_utterance':surface,'retained_content_units':retained,
                            'realised_events':[{'type':e['type'],'target':e.get('target'),'repair_outcome':e.get('repair_outcome'),
                                'surface_form':'um' if e['type']=='filled_pause' else option['omitted_token']} for e in s['events']]}
                        try:
                            cs.validate_patient_turn(raw,planned_events=s['events'],content_turn=t,profile=profile,preceding_strategy=preceding)
                            check_single_copula(t['intended_message'],surface,bool(prefix));witnesses.append(surface)
                        except ValueError as exc:witness_failures.append(str(exc))
                row['validator_witnesses']=witnesses;row['witness_failures']=witness_failures
                row['witness_is_not_generated_output']=True
                if not witnesses:issues.append(f'turn_{i+1}:no_exact_copula_witness_passes_existing_validator')
        else:
            planned=t.get('misunderstood_message') if 'comprehension_mismatch' in types else t['intended_message']
            n=len(words(planned or ''))+filler+prefix
            if n>limit:warnings.append(f'turn_{i+1}:verbatim_plan_over_budget_but_paraphrase_may_fit')
        if types&{'word_finding_failure','cued_retrieval_attempt'}:
            target=t.get('lexical_target') or next((e.get('target') for e in s['events'] if e.get('target')),None)
            n=len(words(t['intended_message']));k=len(words(target or ''))
            outcomes=[e.get('repair_outcome') for e in s['events'] if e['type'] in {'word_finding_failure','cued_retrieval_attempt'}]
            recovered=any(x in {'successful_independent','successful_after_cue'} for x in outcomes)
            row['search_budget_estimate']={'surrounding_words':max(0,n-k),'required_target_words_if_recovered':k if recovered else 0,
                'remaining_search_words':limit-filler-prefix-max(0,n-k)-(k if recovered else 0)}
            if row['search_budget_estimate']['remaining_search_words']<2:
                warnings.append(f'turn_{i+1}:tight_lexical_search_budget')
        turns.append(row)
    if answer is not None and plan['turns']:
        units=required_answer_units(answer,plan['turns'][0],scheduled[0]['events'])
        row={'required_answer_units':units,'source':'existing scoped retention contract'}
        # Report a source-grounded witness length. No rejection based on this
        # estimate: overlap, stemming and grammatical paraphrase can shorten it.
        if units:
            row['literal_join_words']=len(words(' '.join(units)))
            if row['literal_join_words']>limit:warnings.append('first_answer:literal_units_long_review_plan')
        turns[0]['answer_budget']=row
    return {'passed':not issues,'hard_issues':issues,'warnings':warnings,'turns':turns,
            'policy':'Only exact-contract impossibilities reject; required prefixes follow the frozen validator; paraphrase and semantic ambiguity are warnings.',
            'clinical_feasibility_proven':False}

class PreflightGate(Gate):
    def __init__(self,journal,contract):
        super().__init__(journal,contract['source_dialogue_id']);self.contract=contract;self.preflight_records=[]
    def _save(self,stage,plan,report):
        self.preflight_records.append({'stage':stage,'plan_hash':digest(plan),'report':report})
        write(self.journal.out_dir/'plan_preflight'/(self.source_id+'.json'),self.preflight_records)
    def __call__(self,plan):
        report=inspect_plan(plan,self.contract);self._save('before_semantic_gate',plan,report)
        if not report['passed']:
            self.accepted=None
            raise ValueError('Plan preflight: '+ '; '.join(report['hard_issues'])+'. Revise the intact plan; preserve the opening question, anchor, answer and event schedule. Do not delete extra words in the patient stage.')
        a=super().__call__(plan)
        report=inspect_plan(plan,self.contract,a);self._save('after_semantic_gate',plan,report)
        return a
