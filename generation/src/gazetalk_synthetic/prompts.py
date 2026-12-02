from __future__ import annotations

import json
from typing import Any

from .behaviour import EVENT_GUIDANCE


PROMPT_VERSION = "v2.7-pragmatic-dialogue"


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def build_content_plan_prompt(
    job: dict[str, Any],
    schedule: dict[str, Any],
) -> tuple[str, str]:
    system = """
You are the semantic-content planner for a controlled synthetic conversation.
Plan what a fictional patient intends to communicate before any language
impairment is applied. Do not imitate aphasia, add fillers, omit grammar, or
generate non-verbal action markup. Return only the requested JSON object.
""".strip()

    persona_context = {
        "age_band": job.get("age_band"),
        "occupation_category": job.get("occupation_category"),
        "communication_goal": job.get("communication_goal"),
        "interests": job.get("topics") or [],
    }
    event_requirements = [
        {
            "turn_index": turn["turn_index"],
            "preceding_support_strategy": (
                schedule["turns"][turn["turn_index"] - 2][
                    "support_strategy_after"
                ]
                if turn["turn_index"] > 1
                else None
            ),
            "events": [
                {
                    "type": event["type"],
                    "link_id": event.get("link_id"),
                }
                for event in turn["events"]
            ],
            "requires_lexical_target": any(
                event["type"] in {
                    "word_finding_failure",
                    "cued_retrieval_attempt",
                    "semantic_paraphasia",
                }
                for event in turn["events"]
            ),
            "requires_misunderstood_message": any(
                event["type"] == "comprehension_mismatch"
                for event in turn["events"]
            ),
            "requires_two_support_options": (
                turn["turn_index"] > 1
                and schedule["turns"][turn["turn_index"] - 2][
                    "support_strategy_after"
                ] == "choice between two options"
            ),
        }
        for turn in schedule["turns"]
    ]
    user = f"""
Prompt version: {PROMPT_VERSION}

Fictional persona context:
{_json(persona_context)}

Session:
{_json({
    "session_number": job.get("session_index"),
    "topic": job.get("session_topic"),
    "scenario_variant": schedule.get("scenario_variant"),
})}

Profile-specific intact-message word target:
{_json(schedule['style_specification']['content_plan_words_per_turn'])}

Absolute intact-message hard maximum:
{schedule['style_specification']['content_plan_hard_maximum']} words

Scheduled event requirements:
{_json(event_requirements)}

Create one coherent fictional scenario and an intact semantic plan for exactly
three patient turns.

Rules:
1. Plan one ordinary event, routine, preference, or problem. Choose one
   scenario_anchor consisting of exactly one concrete content word. It must appear verbatim in
   every visible planned patient message and in the corresponding content_units.
   All three patient turns must stay within that same situation. Each adjacent
   pair of turns must also share at least one concrete anchor word or short phrase. Normally use
   intended_message and content_units; on a comprehension-mismatch turn, use
   misunderstood_message and misunderstood_content_units because those become
   visible. The anchor may progress naturally, for example from a setting in
   turns 1--2 to an object in turns 2--3. A time word alone is not valid.
2. The opening therapist utterance must be one concise question that invites a
   concrete response about the session topic. Use exactly the supplied temporal
   mode, time frame, social frame, and discourse goal. Do not mix past, routine,
   and future language. Never combine "alone" with doing the same event with a
   friend, neighbour, or family member. Do not add a second social partner.
3. Organise the three turns using the supplied turn_progression: turn 1 gives the main answer;
   turn 2 repairs the linked target when scheduled, otherwise adds one
   compatible detail; turn 3 repairs the linked target when scheduled,
   otherwise adds the compatible detail required by that progression. For a
   future plan, turn 3 is an expected outcome, never a past result. For a
   routine, it is a usual benefit. Do not introduce an
   unrelated second event, contradict an earlier turn, or repeat a complete
   message unless two scheduled events share a link_id.
   Exception: when a turn follows yes-no confirmation, it must confirm or
   correct the immediately preceding visible message instead of advancing to a
   new event. Reuse the preceding message's concrete detail as well as the
   scenario anchor. Do not add a new result, benefit, tool, action, or person in
   that confirmation response.
4. Every intended_message must be ordinary, fluent English representing what
   the fictional patient means to say before impairment. Keep it to one short,
   concrete proposition within the supplied intact-message word range and aim
   near its typical value. Do not add optional reasons, descriptions, or
   subordinate clauses merely to make it sound richer. It must never exceed the supplied absolute hard
   maximum. Before returning the JSON, count ordinary word tokens in every
   intended_message and shorten any message that exceeds that maximum.
5. content_units must be one to five atomic content words that appear verbatim
   in intended_message. Prefer nouns, main verbs, adjectives, and concrete time
   words; do not use clauses or phrases containing function words.
6. Each therapist_goal after turn 1 must describe a natural response to the
   previous planned patient turn and a way to elicit the next planned turn. It
   must not reveal a detail the patient has not yet said. If the preceding
   event is a misunderstanding or a failed retrieval, make the goal a direct
   clarification or cue rather than an unrelated question.
7. When a turn includes word_finding_failure, cued_retrieval_attempt, or
   semantic_paraphasia, choose one lexical_target that appears verbatim in the
   intended_message.
8. Events sharing a link_id must use the same lexical_target and refer to the
   same intended message; the later turn is the linked repair attempt.
9. For comprehension_mismatch, provide one plausible but different
   misunderstood_message and exact misunderstood_content_units that appear
   verbatim in that message. Change exactly one semantic detail, while retaining
   the same person, activity, place, and time wherever those details exist. The
   misunderstanding must remain connected to the same concrete scenario and
   shared anchor; it must not jump to a new topic or replace the whole event.
   Treat misunderstood_message as what becomes visible in conversation. If the
   mismatch occurs before the final turn, the following intended_message must
   continue that visible interpretation and repeat at least one concrete
   misunderstood_content_unit other than the scenario_anchor. Treat the
   changed detail as conversationally established; do not silently return to
   hidden content that the patient never said.
   Otherwise use null and an empty list.
10. If a patient turn follows a scheduled choice-between-two-options strategy,
   provide exactly two support_options of one to four words each. The correct
   option must be copied verbatim from intended_message and contain at least
   one content_unit; the other must be a plausible contrast of the same semantic
   type. Both options must be natural guesses after the preceding visible
   message and must not create an incompatible new situation. Do not use full
   sentences as options. Once one option is selected, later turns must not
   silently switch to the other option. Otherwise return an empty list.
11. The opening contains one request only. Do not join two questions with
    phrases such as "and can you", "and why", or "and what".
12. Avoid visual actions, diagnostic labels, and aphasic surface language.
13. Do not copy any real transcript or identifiable case.
14. For Anomic and Wernicke-like profiles, all intact messages must be
    idiomatic grammatical English. A word-finding event may interrupt lexical
    access, but it must not create non-native syntax or an unrelated grammar
    error. Only a scheduled agrammatic_omission may deliberately alter grammar.
15. Match the scenario to the ordinary meaning of the session topic. A home
    routine happens at home; a school memory is recalled or shared rather than
    newly happening; an appointment is not a generic daily routine. Do not use
    the supplied social frame as a reason to move an incompatible activity to
    a community centre, clinic, or workplace.
""".strip()
    return system, user


def build_patient_prompt(
    *,
    job: dict[str, Any],
    schedule: dict[str, Any],
    content_turn: dict[str, Any],
    planned_events: list[dict[str, Any]],
    therapist_utterance: str,
    visible_history: list[dict[str, str]],
    patient_turn_index: int,
    preceding_strategy: str | None = None,
) -> tuple[str, str]:
    system = """
You are a controlled patient-turn surface-realisation module. Transform one
intact intended message into one fictional patient utterance. Apply exactly the
scheduled communication events and no others. Do not decide the diagnosis or
invent additional symptoms. A filled pause is permitted only when explicitly
scheduled; otherwise do not use fillers or ellipses as decoration.
Return only the requested JSON object.
""".strip()

    guidance = {
        event["type"]: EVENT_GUIDANCE[event["type"]]
        for event in planned_events
    }
    user = f"""
Prompt version: {PROMPT_VERSION}
Session number: {job['session_index']}
Patient turn: {patient_turn_index}

Visible conversation so far:
{_json(visible_history)}

Current therapist utterance:
{therapist_utterance}

Support strategy used in the current therapist utterance:
{preceding_strategy if preceding_strategy else 'opening question'}

Intact content plan:
{_json(content_turn)}

Operational communication style:
{_json(schedule['style_specification'])}

Strict surface word budget, including any filled-pause token:
{_json(schedule['style_specification']['target_words_per_turn'])}

Scheduled events, in the required annotation order:
{_json(planned_events)}

Event-specific guidance:
{_json(guidance)}

Forbidden event types:
{_json(schedule['forbidden_events'])}

Rules:
1. Produce one surface_utterance responding to the visible therapist turn.
2. The surface utterance must stay within the explicit strict surface word
   budget above, including any filled-pause token. Aim for the typical count,
   not the maximum. If shortening is needed, remove optional descriptions,
   reasons, time, or place details first. Preserve, in this order: the scheduled
   event, the central meaning, and a recognisable subject-predicate or
   predicate-object grammar skeleton. Do not delete function words merely to
   reduce length. Count the words before returning the JSON.
3. Apply every scheduled event once, in order, and no forbidden event.
   Do not realise an event merely because it appears in another patient turn.
4. realised_events must use the exact scheduled type, target, and
   repair_outcome values.
5. For semantic_paraphasia, surface_form must be the related incorrect word
   that actually appears in surface_utterance. For other events it may be null
   or a concise description of the realised form.
6. The program derives retained content units directly from surface_utterance;
   do not return a retained_content_units field.
7. A target with requires_partner_cue or unsuccessful must not appear in the
   utterance. A successful_after_cue target must appear.
8. For filled_pause, use exactly one ordinary token, either "um" or "uh", and
   report that same token as surface_form. Do not add a second filler.
9. For a supported_choice_response, follow the scheduled realisation exactly:
   select one supplied option, or begin with yes/no when that mode is stated.
10. Retain a short grammatical clause on every turn without
    agrammatic_omission or limited_information. When agrammatic_omission is
    scheduled, omit only one function word or inflection.
    Limited-information turns may remain fragments, but keep articles,
    pronouns, and prepositions when they fit inside the word budget.
    When no grammar event is scheduled, preserve ordinary English word order;
    lexical difficulty must not be expressed through an unscheduled grammar
    error.
    In particular, use normal subject--verb agreement and idiomatic quantity
    expressions. Do not produce forms such as "cooking make", "garden look",
    or "cooked it little" unless an agrammatic event explicitly requires the
    single relevant omission.
11. The response must be understandable as a reply to the current therapist
    utterance and must not introduce a new event or contradict visible history.
    Keep the same actor, activity, time frame, and setting unless the one
    scheduled event explicitly changes exactly one of those details.
12. If the current therapist strategy is yes-no confirmation, begin the
    surface utterance with "Yes", "No", or "Actually" so the confirmation is
    explicitly answered. Then restate or correct the confirmed detail; do not
    volunteer an unrelated new fact. Reuse one meaningful content word from
    the earlier visible patient language.
    A word-finding response must still communicate the surrounding proposition:
    embed the hesitation, circumlocution, or repaired word inside a reply to the
    therapist instead of returning only a synonym pair or the target word.
13. Use normal text only: no brackets, gesture descriptions, diagnostic labels,
   or explanatory notes.
""".strip()
    return system, user


STRATEGY_RULES = {
    "open questions followed by one focused prompt": (
        "Ask one concise question grounded in the patient's visible response. "
        "Do not answer for the patient."
    ),
    "yes-no confirmation when support is needed": (
        "Use one concise yes/no question to confirm only a claim already "
        "present in the visible conversation. Do not guess a new fact."
    ),
    "semantic cueing": (
        "Give a meaning- or category-based cue without saying the target word."
    ),
    "phonological cueing": (
        "Give only the first sound, first letter, or first syllable of the target."
    ),
    "extra response time with minimal interruption": (
        "Explicitly allow time or say there is no rush, with minimal new content."
    ),
    "choice between two options": (
        "Present exactly two short text options joined by 'or'."
    ),
}


def build_therapist_prompt(
    *,
    job: dict[str, Any],
    visible_history: list[dict[str, str]],
    assigned_strategy: str,
    next_therapist_goal: str,
    cue_target: str | None,
    choice_options: list[str] | None,
    therapist_turn_index: int,
) -> tuple[str, str]:
    # The semantic planner produces next_therapist_goal for trace-level
    # inspection, but it is deliberately not exposed to the therapist model.
    # It can contain words from the patient's hidden intended message.
    _ = next_therapist_goal
    if assigned_strategy == "yes-no confirmation when support is needed":
        conversation_phase = (
            "Confirm one claim already supported by the visible conversation. "
            "Do not guess a new tool, person, place, action, or result."
        )
    elif assigned_strategy in {"semantic cueing", "phonological cueing"}:
        conversation_phase = (
            "Provide only the assigned cue for the visible word-search attempt."
        )
    elif assigned_strategy == "extra response time with minimal interruption":
        conversation_phase = (
            "Allow the patient to continue without introducing a new question."
        )
    elif therapist_turn_index == 2:
        conversation_phase = (
            "Follow up on one visible detail and invite one compatible detail."
        )
    else:
        conversation_phase = (
            "Follow up on visible language and invite an outcome, preference, "
            "or next step about the same situation."
        )
    system = """
You generate one therapist turn after observing the conversation so far. You
do not know the patient's hidden intended message. Respond only to visible
language and any explicitly supplied cue target. Use exactly the assigned
support strategy, remain concise, and do not complete the patient's answer.
The turn must sound like a natural continuation, not a new interview question.
Return only the requested JSON object.
""".strip()

    user = f"""
Prompt version: {PROMPT_VERSION}
Session number: {job['session_index']}
Therapist turn: {therapist_turn_index}

Visible conversation:
{_json(visible_history)}

Safe conversation phase:
{conversation_phase}

Assigned support strategy:
{assigned_strategy}

Operational strategy rule:
{STRATEGY_RULES[assigned_strategy]}

Cue target known to therapist, if any:
{cue_target if cue_target else 'null'}

Required text options, when using forced choice:
{_json(choice_options or [])}

Rules:
1. Generate only the next therapist utterance.
2. Do not use hidden patient intentions or mention event annotations.
3. Directly acknowledge, clarify, cue, or follow up on the patient's most
   recent visible response. For an open question or yes/no confirmation, reuse
   at least one meaningful word from that response. Do not introduce an
   unrelated person, place, object, or event.
   For yes-no confirmation, every concrete content word must already have been
   spoken by the patient. Do not add exclusivity, certainty, preference, or
   emotion with words such as only, exactly, definitely, enjoy, or prefer.
4. Ask at most one question. Keep the utterance supportive, non-diagnostic,
   text-only, and normally under 18 words.
5. strategy_used must exactly equal the assigned strategy.
6. Set repair_action consistently: semantic_cue, phonological_cue,
   forced_choice, wait_time, confirmation/clarification, or none.
7. A semantic cue must not reveal the supplied target; a phonological cue may
   reveal only its first sound, letter, or syllable.
""".strip()
    return system, user
