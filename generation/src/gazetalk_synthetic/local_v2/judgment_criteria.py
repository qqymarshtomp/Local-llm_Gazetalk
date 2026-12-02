"""Model-visible option meanings, distinct from grammar-only output schemas."""
CRITERIA={
 'question_fit':{
  'detail_present':'The reply supplies the information requested, even briefly: a colour, location, action, problem, time, person, item kind, state or property. A yes/no confirmation, a faithful denial or an explicit correction answers a confirmation question; use detail_present for that answer. Whether a Yes silently changes the quoted fact is a SEPARATE confirmation task, not an excuse to relabel an answered question. A kind/distinguishing property identifies an item unless its title/name was explicitly requested. For a broad Tell me what happened / What is X like question, a substantive outcome, condition or status is sufficient; do not invent an action-only or appearance-only requirement. Understand an omitted copula without penalizing grammatical fluency. Do not demand elaboration or extra scene context.',
  'topic_only':'The reply mentions or repeats the question topic/activity but omits its requested distinguishing detail. Use only when an actual requested detail is missing; a short substantive answer is not topic-only.',
  'irrelevant':'The reply is unrelated to the information requested.',
  'not_applicable':'ONLY the therapist utterance requests no information, such as a greeting. A yes/no confirmation DOES request information and is NEVER not_applicable. Do not use to excuse an unanswered factual question.',
  'uncertain':'The visible question/reply do not allow a reliable choice among the other options.'},
 'lexical_meaning':{
  'equivalent':'The intended target is replaced by a synonym or paraphrase with the same meaning. Different words alone are not an error.',
  'related_change':'The target is replaced by a semantically related but different entity, action or property, changing the intended meaning.',
  'unrelated_change':'The substitution changes the intended meaning to something semantically unrelated.',
  'target_unchanged':'The intended target remains literally unchanged; no substitution is present.',
  'uncertain':'The relation cannot be determined from the visible intended and observed text.'},
 'confirmation':{
  'faithful_acknowledgement':'The reply affirms what was actually quoted/said, without switching its concrete fact.',
  'explicit_correction':'No, Actually, I meant or an equally explicit correction introduces a corrected proposition. A plain Yes is not an explicit correction.',
  'silent_change_after_yes':'An affirmative Yes is followed by a different concrete fact from the quoted proposition, without explicitly correcting prior speech.',
  'not_confirmation':'The therapist utterance is not a confirmation question.',
  'uncertain':'Visible speech does not resolve the confirmation relationship.'},
 'mismatch':{
  'altered_detail_realized':'The reply realizes the designated altered reference rather than the normal detail. No second error is needed.',
  'normal_detail_retained':'The reply retains the unchanged normal detail rather than the designated altered detail.',
  'unrelated_change':'The reply changes to a different detail that is not the designated alteration.',
  'uncertain':'The designated altered/normal relationship cannot be resolved.'},
 'search':{
  'realized':'Visible target-linked search/circumlocution is present and matches the specified repair outcome: successful outcomes recover the target; unsuccessful/requires_partner_cue leave it unrecovered.',
  'absent':'Search is absent/unrelated, or its recovery outcome contradicts the specified outcome. A filler alone or fluent target use alone is insufficient.',
  'uncertain':'Search or its specified outcome cannot be determined.'},
 'limited_units':{
  'one_or_two':'The reply contains one or two substantive concepts, even if several grammatical words express them.',
  'too_many':'The reply contains more than two substantive information units.',
  'no_content':'No substantive information unit is present.',
  'uncertain':'The information-unit count is unresolved.'},
 'supported_choice':{
  'realized':'The reply selects or confirms an offered option compatibly with visible speech, or explicitly corrects the prior choice.',
  'absent':'The reply fails to respond to the visible offer/confirmation, switches facts after plain Yes, or asserts an unrelated option.',
  'uncertain':'Visible history is insufficient to decide whether support was used appropriately.'},
 'loss_scope':{
  'explained_by_explicit_scope':'Every missing/changed requested detail is attributable to the explicitly scheduled target impairment and designated altered reference; unrelated content is retained.',
  'unexplained_gap':'At least one requested detail is lost/changed beyond that explicit impairment scope. Limited information, a filler or one grammar omission alone does not license unrelated loss.',
  'uncertain':'The scope of the missing/changed detail cannot be resolved.'},
 'rationale_consistency':{
  'consistent':'The rationale, taken as stated, logically supports the selected label under the supplied option definitions. Check the conclusion of its claims, not whether its factual or linguistic judgment is correct. Resolve negation and qualifications in context. Uncertain with an explanation of uncertainty is consistent.',
  'contradictory':'The rationale clearly supports a different option or explicitly denies the selected option. In particular, saying the requested information is supplied while labelling it topic_only is contradictory. Disagreeing with the rationale about what a reply means is NOT by itself a rationale-label contradiction.',
  'uncertain':'It is unclear whether the rationale supports the selected label.'}
}

def visible_options(task):
    return '\n'.join('- '+label+': '+meaning for label,meaning in CRITERIA[task].items())
