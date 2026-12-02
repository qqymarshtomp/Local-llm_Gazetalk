from __future__ import annotations

import json
import re
from typing import Any


EVENT_TYPES = (
    "word_finding_failure",
    "cued_retrieval_attempt",
    "agrammatic_omission",
    "semantic_paraphasia",
    "comprehension_mismatch",
    "limited_information",
    "supported_choice_response",
    "filled_pause",
)

REPAIR_OUTCOMES = (
    "none",
    "successful_independent",
    "requires_partner_cue",
    "successful_after_cue",
    "unsuccessful",
)

V2_STRATEGIES = (
    "open questions followed by one focused prompt",
    "yes-no confirmation when support is needed",
    "semantic cueing",
    "phonological cueing",
    "extra response time with minimal interruption",
    "choice between two options",
)

REPAIR_ACTIONS = (
    "none",
    "clarification",
    "confirmation",
    "semantic_cue",
    "phonological_cue",
    "forced_choice",
    "wait_time",
)


def _format(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": schema,
        },
    }


PLAN_RESPONSE_FORMAT = _format(
    "aphasia_v2_content_plan",
    {
        "type": "object",
        "properties": {
            "opening_therapist_utterance": {"type": "string", "minLength": 1},
            "scenario_anchor": {"type": "string", "minLength": 1},
            "turns": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "properties": {
                        "therapist_goal": {"type": "string", "minLength": 1},
                        "intended_message": {"type": "string", "minLength": 1},
                        "content_units": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 5,
                            "items": {"type": "string", "minLength": 1},
                        },
                        "lexical_target": {
                            "type": ["string", "null"],
                        },
                        "misunderstood_message": {
                            "type": ["string", "null"],
                        },
                        "misunderstood_content_units": {
                            "type": "array",
                            "maxItems": 5,
                            "items": {"type": "string", "minLength": 1},
                        },
                        "support_options": {
                            "type": "array",
                            "maxItems": 2,
                            "items": {"type": "string", "minLength": 1},
                        },
                    },
                    "required": [
                        "therapist_goal",
                        "intended_message",
                        "content_units",
                        "lexical_target",
                        "misunderstood_message",
                        "misunderstood_content_units",
                        "support_options",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["opening_therapist_utterance", "scenario_anchor", "turns"],
        "additionalProperties": False,
    },
)


PATIENT_RESPONSE_FORMAT = _format(
    "aphasia_v2_patient_turn",
    {
        "type": "object",
        "properties": {
            "surface_utterance": {"type": "string", "minLength": 1},
            "realised_events": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": list(EVENT_TYPES)},
                        "target": {"type": ["string", "null"]},
                        "surface_form": {"type": ["string", "null"]},
                        "repair_outcome": {
                            "type": "string",
                            "enum": list(REPAIR_OUTCOMES),
                        },
                    },
                    "required": [
                        "type",
                        "target",
                        "surface_form",
                        "repair_outcome",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": [
            "surface_utterance",
            "realised_events",
        ],
        "additionalProperties": False,
    },
)


THERAPIST_RESPONSE_FORMAT = _format(
    "aphasia_v2_therapist_turn",
    {
        "type": "object",
        "properties": {
            "utterance": {"type": "string", "minLength": 1},
            "strategy_used": {
                "type": "string",
                "enum": list(V2_STRATEGIES),
            },
            "repair_action": {
                "type": "string",
                "enum": list(REPAIR_ACTIONS),
            },
        },
        "required": ["utterance", "strategy_used", "repair_action"],
        "additionalProperties": False,
    },
)


WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
FILLED_PAUSE_RE = re.compile(r"\b(?:um|uh)\b", re.IGNORECASE)
GENERIC_PLAN_UNITS = {
    "day",
    "morning",
    "afternoon",
    "evening",
    "night",
    "today",
    "yesterday",
    "recently",
    "usually",
    "time",
    "week",
    "weekend",
}
THERAPIST_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "he", "her", "him", "his", "i", "if", "in", "is", "it", "me",
    "my", "no", "not", "of", "on", "or", "our", "she", "so", "that",
    "the", "their", "them", "then", "there", "they", "this", "to", "up",
    "was", "we", "were", "what", "when", "where", "which", "who", "will",
    "with", "would", "yes", "you", "your", "um", "uh",
}
LOCAL_FUNCTION_WORDS = {
    "a", "an", "the", "at", "by", "for", "from", "in", "into", "of",
    "on", "to", "with", "my", "our", "your", "his", "her", "their",
}


def parse_json_object(text: str, stage: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{stage} response is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{stage} response must be a JSON object.")
    return parsed


def _contains_term(text: str, term: str | None) -> bool:
    if not term:
        return False
    text_words = " ".join(WORD_RE.findall(text.lower()))
    term_words = " ".join(WORD_RE.findall(term.lower()))
    return bool(term_words) and term_words in text_words


def _unit_key(value: str) -> str:
    return " ".join(WORD_RE.findall(value.lower()))


def _light_stem(word: str) -> str:
    """Return a conservative surface stem for cohesion checks only."""

    value = word.lower()
    if len(value) > 5 and value.endswith("ing"):
        value = value[:-3]
        if len(value) > 3 and value[-1:] == value[-2:-1]:
            value = value[:-1]
    elif len(value) > 4 and value.endswith("ies"):
        value = value[:-3] + "y"
    elif len(value) > 4 and value.endswith("ed"):
        value = value[:-2]
        if value.endswith("i"):
            value = value[:-1] + "y"
    elif len(value) > 3 and value.endswith("s") and not value.endswith("ss"):
        value = value[:-1]
    return value


def _content_stems(text: str) -> list[str]:
    return [
        _light_stem(word)
        for word in WORD_RE.findall(text.lower())
        if word not in THERAPIST_STOPWORDS
    ]


def _contains_content_unit(text: str, unit: str | None) -> bool:
    if not unit:
        return False
    text_stems = _content_stems(text)
    unit_stems = _content_stems(unit)
    if not unit_stems:
        return _contains_term(text, unit)
    width = len(unit_stems)
    return any(
        text_stems[index : index + width] == unit_stems
        for index in range(len(text_stems) - width + 1)
    )


def _anchor_stems(units: list[str]) -> set[str]:
    return {
        stem
        for unit in units
        for stem in _content_stems(unit)
        if stem and stem not in GENERIC_PLAN_UNITS
    }


def _meaningful_words(text: str) -> set[str]:
    return {
        _light_stem(word)
        for word in WORD_RE.findall(text.lower())
        if word not in THERAPIST_STOPWORDS and len(word) > 1
    }


def _missing_local_function_links(
    intended: str,
    surface: str,
    retained_units: list[str],
) -> set[tuple[str, str]]:
    """Find local noun links removed while their content word was retained."""

    intended_words = WORD_RE.findall(intended.lower())
    surface_words = WORD_RE.findall(surface.lower())
    missing: set[tuple[str, str]] = set()
    for unit in retained_units:
        unit_words = WORD_RE.findall(str(unit).lower())
        if len(unit_words) != 1:
            continue
        target = unit_words[0]
        intended_positions = [
            index for index, word in enumerate(intended_words) if word == target
        ]
        surface_positions = [
            index for index, word in enumerate(surface_words) if word == target
        ]
        if not intended_positions or not surface_positions:
            continue
        intended_index = intended_positions[0]
        surface_index = surface_positions[0]
        required: list[str] = []
        cursor = intended_index - 1
        while cursor >= 0 and len(required) < 2:
            word = intended_words[cursor]
            if word not in LOCAL_FUNCTION_WORDS:
                break
            required.append(word)
            cursor -= 1
        nearby_surface = set(surface_words[max(0, surface_index - 2):surface_index])
        for function_word in required:
            if function_word not in nearby_surface:
                missing.add((function_word, target))
    return missing


def normalise_content_plan(
    parsed: dict[str, Any],
    schedule: dict[str, Any],
) -> dict[str, Any]:
    """Clear conditionally irrelevant planner fields before validation.

    Strict structured output guarantees the field types, but JSON Schema does
    not conveniently express the turn-specific conditions imposed by a
    separately generated behaviour schedule. Extra values in fields that the
    program has already determined are irrelevant are therefore discarded.
    Conditionally irrelevant values are cleared. For a scheduled linked
    retrieval, the later turn is deterministically bound to the first turn's
    message and target; that reconciliation is recorded for audit.
    """

    turns = parsed.get("turns")
    if not isinstance(turns, list):
        return parsed
    actions: list[dict[str, Any]] = list(
        parsed.get("normalization_actions") or []
    )
    opening = parsed.get("opening_therapist_utterance")
    if isinstance(opening, str):
        compacted = re.split(
            r"\s*,?\s+and\s+(?=(?:(?:can|could|would|will)\s+you\b|"
            r"why\b|what\b|how\b|where\b|when\b))",
            opening,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip().rstrip(".?!") + "?"
        if compacted != opening.strip():
            parsed["opening_therapist_utterance"] = compacted
            actions.append({
                "type": "opening_single_request_compaction",
                "original": opening,
                "normalized": compacted,
            })
    link_sources: dict[str, dict[str, Any]] = {}
    for index, (turn, scheduled) in enumerate(
        zip(turns, schedule.get("turns", [])), start=1
    ):
        if not isinstance(turn, dict):
            continue
        event_types = {
            str(event.get("type")) for event in scheduled.get("events", [])
        }
        for event in scheduled.get("events", []):
            link_id = event.get("link_id")
            if not link_id:
                continue
            key = str(link_id)
            source = link_sources.get(key)
            if source is None:
                link_sources[key] = {
                    "turn_index": index,
                    "intended_message": turn.get("intended_message"),
                    "content_units": list(turn.get("content_units") or []),
                    "lexical_target": turn.get("lexical_target"),
                }
                continue
            changed = any((
                turn.get("intended_message") != source["intended_message"],
                list(turn.get("content_units") or []) != source["content_units"],
                turn.get("lexical_target") != source["lexical_target"],
            ))
            if changed:
                turn["intended_message"] = source["intended_message"]
                turn["content_units"] = list(source["content_units"])
                turn["lexical_target"] = source["lexical_target"]
                actions.append({
                    "type": "linked_retrieval_plan_binding",
                    "link_id": key,
                    "source_turn": source["turn_index"],
                    "bound_turn": index,
                })
        if not event_types.intersection({
            "word_finding_failure",
            "cued_retrieval_attempt",
            "semantic_paraphasia",
        }):
            turn["lexical_target"] = None
        if "comprehension_mismatch" not in event_types:
            turn["misunderstood_message"] = None
            turn["misunderstood_content_units"] = []
        preceding_strategy = (
            schedule["turns"][index - 2].get("support_strategy_after")
            if index > 1
            else None
        )
        if (
            preceding_strategy == "yes-no confirmation when support is needed"
            and index > 1
            and "comprehension_mismatch" not in event_types
            and not event_types.intersection({
                "word_finding_failure",
                "cued_retrieval_attempt",
                "semantic_paraphasia",
            })
        ):
            previous_turn = turns[index - 2]
            previous_event_types = {
                str(event.get("type"))
                for event in schedule["turns"][index - 2].get("events", [])
            }
            previous_message = (
                previous_turn.get("misunderstood_message")
                if "comprehension_mismatch" in previous_event_types
                else previous_turn.get("intended_message")
            )
            previous_units = (
                previous_turn.get("misunderstood_content_units")
                if "comprehension_mismatch" in previous_event_types
                else previous_turn.get("content_units")
            )
            if isinstance(previous_message, str) and previous_message.strip() and previous_units:
                changed = (
                    turn.get("intended_message") != previous_message
                    or list(turn.get("content_units") or []) != list(previous_units)
                )
                turn["intended_message"] = previous_message
                turn["content_units"] = list(previous_units)
                if changed:
                    actions.append({
                        "type": "confirmation_response_plan_binding",
                        "source_turn": index - 1,
                        "bound_turn": index,
                    })
        if preceding_strategy != "choice between two options":
            turn["support_options"] = []
    visible_sets: list[set[str]] = []
    visible_units_by_turn: list[list[str]] = []
    for turn, scheduled in zip(turns, schedule.get("turns", [])):
        if not isinstance(turn, dict):
            continue
        event_types = {
            str(event.get("type")) for event in scheduled.get("events", [])
        }
        units = (
            turn.get("misunderstood_content_units")
            if "comprehension_mismatch" in event_types
            else turn.get("content_units")
        ) or []
        surface_units = [str(value) for value in units]
        visible_units_by_turn.append(surface_units)
        visible_sets.append(_anchor_stems(surface_units))
    shared = set.intersection(*visible_sets) if visible_sets else set()
    requested_anchor = str(parsed.get("scenario_anchor") or "").strip()
    requested_stems = _anchor_stems([requested_anchor])
    visible_anchor_words = {
        word.lower()
        for units in visible_units_by_turn
        for unit in units
        for word in WORD_RE.findall(unit)
    }
    if (
        len(WORD_RE.findall(requested_anchor)) != 1
        or not requested_stems.issubset(shared)
        or requested_anchor.lower() not in visible_anchor_words
    ):
        if shared:
            selected_stem = sorted(shared)[0]
            # Store a word that actually appeared in the plan, not the
            # morphology-normalized stem used internally for comparison.
            # Otherwise "cooking" could become the unnatural surface anchor
            # "cook" when therapist prompts are compiled later.
            normalized_anchor = next(
                (
                    word
                    for unit in visible_units_by_turn[0]
                    for word in WORD_RE.findall(unit)
                    if _light_stem(word) == selected_stem
                ),
                selected_stem,
            )
            parsed["scenario_anchor"] = normalized_anchor
            actions.append({
                "type": "scenario_anchor_binding",
                "original": requested_anchor or None,
                "normalized": normalized_anchor,
            })
    parsed["normalization_actions"] = actions
    return parsed


def validate_content_plan(
    parsed: dict[str, Any],
    schedule: dict[str, Any],
) -> dict[str, Any]:
    opening = parsed.get("opening_therapist_utterance")
    turns = parsed.get("turns")
    if not isinstance(opening, str) or not opening.strip():
        raise ValueError("Content plan has no opening therapist utterance.")
    if "[" in opening or "]" in opening:
        raise ValueError("Content plan opening contains bracketed action markup.")
    if opening.count("?") != 1:
        raise ValueError("Content plan opening must contain exactly one question.")
    if re.search(r"\band (?:can|could|would|will|why|what|how|where|when)\b", opening, re.IGNORECASE):
        raise ValueError("Content plan opening must contain one request, not two coordinated questions.")
    if len(WORD_RE.findall(opening)) > 22:
        raise ValueError("Content plan opening must contain at most 22 words.")
    scenario = schedule.get("scenario_variant") or {}
    temporal_mode = str(scenario.get("temporal_mode") or "")
    opening_lower = opening.lower()
    future_markers = ("next time", "next weekend", "later today", " will ")
    past_markers = ("yesterday", "last weekend", "this morning", "recently")
    if temporal_mode == "future" and any(
        marker in f" {opening_lower} " for marker in past_markers
    ):
        raise ValueError("Future scenario opening contains a past-time marker.")
    if temporal_mode == "past" and any(
        marker in f" {opening_lower} " for marker in future_markers
    ):
        raise ValueError("Past scenario opening contains a future-time marker.")
    social_frame = str(scenario.get("social_frame") or "")
    if social_frame == "alone" and re.search(
        r"\bwith (?:a |your )?(?:friend|neighbou?r|family|sister|brother|daughter|son|wife|husband)\b",
        opening_lower,
    ):
        raise ValueError("An alone scenario cannot place a social partner in the same event.")
    if social_frame != "alone" and "when you were alone" in opening_lower:
        raise ValueError("A social scenario cannot also say the patient was alone.")
    if not isinstance(turns, list) or len(turns) != 3:
        raise ValueError("Content plan must contain exactly three patient turns.")

    scenario_anchor = parsed.get("scenario_anchor")
    if (
        not isinstance(scenario_anchor, str)
        or not scenario_anchor.strip()
        or len(WORD_RE.findall(scenario_anchor)) != 1
        or not _anchor_stems([scenario_anchor])
    ):
        raise ValueError("Content plan needs one concrete single-word scenario_anchor.")

    link_targets: dict[str, str] = {}
    link_messages: dict[str, str] = {}
    intact_word_target = schedule["style_specification"][
        "content_plan_words_per_turn"
    ]
    intact_hard_maximum = schedule["style_specification"][
        "content_plan_hard_maximum"
    ]
    # The intact plan is an internal semantic representation, not the measured
    # patient surface. A two-word tolerance avoids paying for repeated plan
    # rewrites while the final patient-turn validator remains unchanged.
    intact_validation_maximum = intact_hard_maximum + 2
    unit_sets: list[set[str]] = []
    visible_unit_sets: list[set[str]] = []
    normalised_messages: list[str] = []
    link_ids_by_turn: list[set[str]] = []
    for index, (turn, scheduled) in enumerate(
        zip(turns, schedule["turns"]), start=1
    ):
        if not isinstance(turn, dict):
            raise ValueError(f"Content plan turn {index} must be an object.")
        intended = turn.get("intended_message")
        units = turn.get("content_units")
        if not isinstance(intended, str) or not intended.strip():
            raise ValueError(f"Content plan turn {index} has no intended message.")
        intended_word_count = len(WORD_RE.findall(intended))
        if not (
            intact_word_target["minimum"]
            <= intended_word_count
            <= intact_validation_maximum
        ):
            raise ValueError(
                f"Content plan turn {index} has {intended_word_count} words; "
                "the profile-specific hard intact-message range is "
                f"{intact_word_target['minimum']}--"
                f"{intact_validation_maximum}."
            )
        if (
            not isinstance(units, list)
            or not units
            or not all(isinstance(value, str) and value.strip() for value in units)
        ):
            raise ValueError(f"Content plan turn {index} has invalid content units.")
        if any(not _contains_term(intended, unit) for unit in units):
            raise ValueError(
                f"Content plan turn {index} has a content unit that does not "
                "appear in intended_message."
            )
        unit_sets.append(_anchor_stems(units))
        normalised_messages.append(" ".join(WORD_RE.findall(intended.lower())))
        link_ids_by_turn.append({
            str(event.get("link_id"))
            for event in scheduled["events"]
            if event.get("link_id")
        })

        event_types = {event["type"] for event in scheduled["events"]}
        needs_target = bool(event_types & {
            "word_finding_failure",
            "cued_retrieval_attempt",
            "semantic_paraphasia",
        })
        target = turn.get("lexical_target")
        if needs_target and (
            not isinstance(target, str)
            or not target.strip()
            or not _contains_term(intended, target)
        ):
            raise ValueError(
                f"Content plan turn {index} needs a lexical_target that appears "
                "in intended_message."
            )
        if not needs_target and target is not None:
            raise ValueError(
                f"Content plan turn {index} has an unneeded lexical_target."
            )

        if "comprehension_mismatch" in event_types:
            misunderstood = turn.get("misunderstood_message")
            misunderstood_units = turn.get("misunderstood_content_units")
            if not isinstance(misunderstood, str) or not misunderstood.strip():
                raise ValueError(
                    f"Content plan turn {index} needs misunderstood_message."
                )
            if (
                not isinstance(misunderstood_units, list)
                or not misunderstood_units
                or not all(
                    isinstance(value, str) and value.strip()
                    for value in misunderstood_units
                )
            ):
                raise ValueError(
                    f"Content plan turn {index} needs misunderstood_content_units."
                )
            if any(
                not _contains_term(misunderstood, unit)
                for unit in misunderstood_units
            ):
                raise ValueError(
                    f"Content plan turn {index} has a misunderstood content unit "
                    "that does not appear in misunderstood_message."
                )
            visible_unit_sets.append(_anchor_stems(misunderstood_units))
            visible_message = misunderstood
            visible_units = misunderstood_units
        else:
            if turn.get("misunderstood_message") is not None:
                raise ValueError(
                    f"Content plan turn {index} has an unneeded misunderstood_message."
                )
            if turn.get("misunderstood_content_units") not in ([], None):
                raise ValueError(
                    f"Content plan turn {index} has unneeded misunderstood content units."
                )
            visible_unit_sets.append(set(unit_sets[-1]))
            visible_message = intended
            visible_units = units

        if not _contains_content_unit(visible_message, scenario_anchor) or not any(
            _contains_content_unit(unit, scenario_anchor)
            or _contains_content_unit(scenario_anchor, unit)
            for unit in visible_units
        ):
            raise ValueError(
                f"Content plan turn {index} does not preserve scenario_anchor "
                f"{scenario_anchor!r} in its visible message and content units."
            )

        support_options = turn.get("support_options")
        preceding_strategy = (
            schedule["turns"][index - 2]["support_strategy_after"]
            if index > 1
            else None
        )
        if preceding_strategy == "choice between two options":
            if (
                not isinstance(support_options, list)
                or len(support_options) != 2
                or not all(
                    isinstance(value, str) and value.strip()
                    for value in support_options
                )
            ):
                raise ValueError(
                    f"Content plan turn {index} needs exactly two support_options."
                )
            if not any(
                _contains_term(option, unit)
                for option in support_options
                for unit in units
            ):
                raise ValueError(
                    f"Content plan turn {index} needs a support option containing "
                    "at least one planned content unit."
                )
            if any(len(WORD_RE.findall(option)) > 4 for option in support_options):
                raise ValueError(
                    f"Content plan turn {index} support_options must contain no "
                    "more than four words each."
                )
        elif support_options not in ([], None):
            raise ValueError(
                f"Content plan turn {index} has unneeded support_options."
            )

        for event in scheduled["events"]:
            link_id = event.get("link_id")
            if link_id and target:
                previous = link_targets.setdefault(link_id, target.lower())
                if previous != target.lower():
                    raise ValueError(
                        f"Linked retrieval events {link_id!r} use different targets."
                    )
                previous_message = link_messages.setdefault(
                    link_id, " ".join(WORD_RE.findall(intended.lower()))
                )
                if previous_message != " ".join(WORD_RE.findall(intended.lower())):
                    raise ValueError(
                        f"Linked retrieval events {link_id!r} use different "
                        "intended messages."
                    )

    coherence_warnings: list[dict[str, Any]] = []
    for left_index, right_index in ((0, 1), (1, 2)):
        shared_units = visible_unit_sets[left_index].intersection(
            visible_unit_sets[right_index]
        )
        if not shared_units:
            coherence_warnings.append({
                "type": "no_surface_anchor_overlap",
                "left_turn": left_index + 1,
                "right_turn": right_index + 1,
                "note": (
                    "No morphology-normalized content-unit overlap; inspect "
                    "semantic continuity in the final dialogue screen."
                ),
            })

    anchor_stems = _anchor_stems([str(scenario_anchor)])
    for current_index in (1, 2):
        preceding_strategy = schedule["turns"][current_index - 1].get(
            "support_strategy_after"
        )
        if preceding_strategy != "yes-no confirmation when support is needed":
            continue
        confirmation_overlap = (
            visible_unit_sets[current_index - 1]
            .intersection(visible_unit_sets[current_index])
            .difference(anchor_stems)
        )
        if not confirmation_overlap:
            raise ValueError(
                f"Content plan turn {current_index + 1} follows yes-no "
                "confirmation but does not repeat a concrete confirmed detail "
                "other than scenario_anchor."
            )

    for current_index in (1, 2):
        previous_event_types = {
            event["type"]
            for event in schedule["turns"][current_index - 1]["events"]
        }
        if "comprehension_mismatch" not in previous_event_types:
            continue
        mismatch_continuity = (
            visible_unit_sets[current_index - 1]
            .intersection(visible_unit_sets[current_index])
            .difference(anchor_stems)
        )
        if not mismatch_continuity:
            raise ValueError(
                f"Content plan turn {current_index + 1} silently abandons the "
                "preceding visible comprehension-mismatch detail."
            )

    parsed["coherence_warnings"] = coherence_warnings

    for left in range(len(normalised_messages)):
        for right in range(left + 1, len(normalised_messages)):
            if normalised_messages[left] != normalised_messages[right]:
                continue
            follows_confirmation = (
                right == left + 1
                and schedule["turns"][left].get("support_strategy_after")
                == "yes-no confirmation when support is needed"
            )
            if (
                not link_ids_by_turn[left].intersection(link_ids_by_turn[right])
                and not follows_confirmation
            ):
                raise ValueError(
                    "Content plan repeats a complete intended message without "
                    "a linked retrieval event."
                )
    return parsed


def resolve_turn_events(
    scheduled_turn: dict[str, Any],
    content_turn: dict[str, Any],
) -> list[dict[str, Any]]:
    resolved: list[dict[str, Any]] = []
    for event in scheduled_turn["events"]:
        item = dict(event)
        if event["type"] in {
            "word_finding_failure",
            "cued_retrieval_attempt",
            "semantic_paraphasia",
        }:
            item["target"] = content_turn["lexical_target"]
        else:
            item["target"] = None
        resolved.append(item)
    return resolved


def normalise_patient_turn(
    parsed: dict[str, Any],
    content_turn: dict[str, Any],
) -> dict[str, Any]:
    """Derive retained content units from the accepted surface text.

    Retention is an observable text check, so it should not depend on a model's
    self-report. The order follows the semantic plan. If no planned unit is
    present, validation still fails and the stage is retried.
    """

    utterance = parsed.get("surface_utterance")
    if not isinstance(utterance, str):
        return parsed
    actions: list[dict[str, Any]] = list(
        parsed.get("normalization_actions") or []
    )
    realised_events = [
        event
        for event in parsed.get("realised_events") or []
        if isinstance(event, dict)
    ]
    if not any(event.get("type") == "filled_pause" for event in realised_events):
        unscheduled_fillers = FILLED_PAUSE_RE.findall(utterance)
        if unscheduled_fillers:
            utterance = re.sub(
                r",\s*\b(?:um|uh)\b\s*,?",
                " ",
                utterance,
                flags=re.IGNORECASE,
            )
            utterance = re.sub(
                r"\b(?:um|uh)\b\s*,?\s*",
                "",
                utterance,
                flags=re.IGNORECASE,
            )
            utterance = re.sub(r"\s+", " ", utterance).strip()
            utterance = re.sub(r"\s+([,.!?])", r"\1", utterance)
            actions.append({
                "type": "unscheduled_filled_pause_removal",
                "removed_tokens": [value.lower() for value in unscheduled_fillers],
            })
    for event in realised_events:
        if (
            isinstance(event, dict)
            and event.get("type") == "word_finding_failure"
            and event.get("repair_outcome") == "successful_independent"
        ):
            target = event.get("target")
            surface_form = event.get("surface_form")
            if (
                isinstance(target, str)
                and target.strip()
                and isinstance(surface_form, str)
                and surface_form.strip()
                and not _contains_term(utterance, target)
                and _contains_term(utterance, surface_form)
            ):
                repaired_form = (
                    f"{surface_form.strip().rstrip('.!?')}... {target.strip()}"
                )
                pattern = (
                    r"(?<![A-Za-z])"
                    + re.escape(surface_form.strip()).replace(r"\ ", r"\s+")
                    + r"(?![A-Za-z])"
                )
                revised, replacements = re.subn(
                    pattern,
                    repaired_form,
                    utterance,
                    count=1,
                    flags=re.IGNORECASE,
                )
                utterance = (
                    revised
                    if replacements
                    else f"{utterance.rstrip('.!?')}... {target.strip()}."
                )
                actions.append({
                    "type": "independent_retrieval_target_completion",
                    "target": target,
                    "surface_form": surface_form,
                })
        if not isinstance(event, dict) or event.get("type") != "semantic_paraphasia":
            continue
        target = event.get("target")
        surface_form = event.get("surface_form")
        if (
            isinstance(target, str)
            and target.strip()
            and isinstance(surface_form, str)
            and surface_form.strip()
            and target.lower() != surface_form.lower()
            and _contains_term(utterance, target)
        ):
            pattern = (
                r"(?<![A-Za-z])"
                + re.escape(target.strip()).replace(r"\ ", r"\s+")
                + r"(?![A-Za-z])"
            )
            revised, replacements = re.subn(
                pattern,
                surface_form.strip(),
                utterance,
                flags=re.IGNORECASE,
            )
            if replacements:
                utterance = revised
                actions.append({
                    "type": "semantic_paraphasia_surface_reconciliation",
                    "target": target,
                    "surface_form": surface_form,
                    "replacement_count": replacements,
                })
    parsed["surface_utterance"] = utterance
    parsed["normalization_actions"] = actions
    uses_misunderstood_message = any(
        isinstance(event, dict)
        and event.get("type") == "comprehension_mismatch"
        for event in parsed.get("realised_events") or []
    )
    allowed = list(
        content_turn.get("misunderstood_content_units") or []
        if uses_misunderstood_message
        else content_turn.get("content_units") or []
    )
    parsed["retained_content_units"] = [
        unit
        for unit in allowed
        if isinstance(unit, str) and _contains_content_unit(utterance, unit)
    ]
    event_types = {event.get("type") for event in realised_events}
    limited_only = (
        "limited_information" in event_types
        and event_types.issubset({
            "limited_information",
            "supported_choice_response",
            "filled_pause",
        })
    )
    options = [
        str(option).strip()
        for option in content_turn.get("support_options") or []
        if isinstance(option, str) and option.strip()
    ]
    yes_no_led = "supported_choice_response" in event_types and not options
    original_words = WORD_RE.findall(utterance.lower())
    yes_no_maximum = 4 if "filled_pause" in event_types else 3
    needs_yes_no_compaction = (
        yes_no_led
        and (
            not original_words
            or original_words[0] not in {"yes", "no"}
            or len(original_words) > yes_no_maximum
        )
    )
    compile_supported_response = (
        yes_no_led
        or ("supported_choice_response" in event_types and bool(options))
    )
    if limited_only and (
        not parsed["retained_content_units"]
        or needs_yes_no_compaction
        or compile_supported_response
    ):
        content_units = [
            str(unit).strip()
            for unit in content_turn.get("content_units") or []
            if isinstance(unit, str) and unit.strip()
        ]
        chosen = None
        if "supported_choice_response" in event_types and options:
            chosen = next(
                (
                    option
                    for option in options
                    if _contains_term(
                        str(content_turn.get("intended_message") or ""),
                        option,
                    )
                ),
                None,
            )
            chosen = chosen or next(
                (
                    option
                    for option in options
                    if any(_contains_term(option, unit) for unit in content_units)
                ),
                None,
            )
        candidates = parsed["retained_content_units"] or content_units
        if chosen is None and candidates:
            chosen = min(candidates, key=lambda value: len(WORD_RE.findall(value)))
        if chosen:
            filler = next(
                (
                    str(event.get("surface_form")).lower()
                    for event in realised_events
                    if event.get("type") == "filled_pause"
                    and str(event.get("surface_form")).lower() in {"um", "uh"}
                ),
                None,
            )
            prefix = (
                original_words[0].capitalize()
                if yes_no_led and original_words
                and original_words[0] in {"yes", "no"}
                else ("Yes" if yes_no_led else None)
            )
            parts = [value for value in (prefix, filler, chosen) if value]
            utterance = ", ".join(parts).rstrip(".?!") + "."
            actions.append({
                "type": "limited_information_content_fallback",
                "selected_content": chosen,
                "yes_no_led": yes_no_led,
                "preserved_filler": filler,
                "reason": (
                    "yes_no_compaction"
                    if needs_yes_no_compaction
                    else "missing_retained_content"
                ),
            })
            parsed["surface_utterance"] = utterance
            parsed["normalization_actions"] = actions
            parsed["retained_content_units"] = [
                unit
                for unit in allowed
                if isinstance(unit, str) and _contains_content_unit(utterance, unit)
            ]
    return parsed


def validate_patient_turn(
    parsed: dict[str, Any],
    *,
    planned_events: list[dict[str, Any]],
    content_turn: dict[str, Any],
    profile: str,
    preceding_strategy: str | None = None,
    visible_patient_context: str | None = None,
) -> dict[str, Any]:
    utterance = parsed.get("surface_utterance")
    realised = parsed.get("realised_events")
    retained = parsed.get("retained_content_units")
    planned_types = [event["type"] for event in planned_events]
    if not isinstance(utterance, str) or not utterance.strip():
        raise ValueError("Patient response has no surface_utterance.")
    if "[" in utterance or "]" in utterance:
        raise ValueError("Patient surface utterance contains bracketed action markup.")
    if not isinstance(realised, list):
        raise ValueError("Patient response has no realised_events list.")
    words = WORD_RE.findall(utterance.lower()) if isinstance(utterance, str) else []
    valid_global_yes_no = (
        profile == "global"
        and "supported_choice_response" in planned_types
        and words
        and words[0] in {"yes", "no"}
        and len(words) <= (4 if "filled_pause" in planned_types else 3)
    )
    if not isinstance(retained, list) or (not retained and not valid_global_yes_no):
        raise ValueError("Patient response has no retained content units.")
    if (
        preceding_strategy == "yes-no confirmation when support is needed"
        and (not words or words[0] not in {"yes", "no", "actually"})
    ):
        raise ValueError(
            "A patient turn after yes/no confirmation must begin with Yes, No, "
            "or Actually before adding detail."
        )
    if (
        preceding_strategy == "yes-no confirmation when support is needed"
        and visible_patient_context
    ):
        current_meaning = _meaningful_words(utterance).difference({"actually"})
        previous_meaning = _meaningful_words(visible_patient_context)
        if not current_meaning.intersection(previous_meaning):
            raise ValueError(
                "A patient response after yes-no confirmation must restate or "
                "correct a meaningful detail already present in patient context."
            )

    allowed_units = set(content_turn["content_units"])
    allowed_units.update(content_turn.get("misunderstood_content_units") or [])
    if any(unit not in allowed_units for unit in retained):
        raise ValueError("Patient response reports an unplanned content unit.")
    if any(not _contains_content_unit(utterance, unit) for unit in retained):
        raise ValueError(
            "Patient response reports a retained content unit absent from the "
            "surface utterance."
        )

    realised_types = [event.get("type") for event in realised]
    if realised_types != planned_types:
        raise ValueError(
            f"Realised events {realised_types!r} do not match planned events "
            f"{planned_types!r}."
        )
    if "filled_pause" not in planned_types and FILLED_PAUSE_RE.search(utterance):
        raise ValueError("Patient response contains an unscheduled filled pause.")

    if profile == "anomic" and set(planned_types).intersection({
        "word_finding_failure", "cued_retrieval_attempt"
    }):
        targets = {
            str(event.get("target")).lower()
            for event in planned_events
            if event.get("target")
        }
        contextual_units = {
            str(unit)
            for unit in content_turn.get("content_units") or []
            if str(unit).lower() not in targets
        }
        if contextual_units and not contextual_units.intersection(set(retained)):
            raise ValueError(
                "Anomic lexical retrieval is present, but the surrounding "
                "planned proposition has been lost."
            )

    for planned, actual in zip(planned_events, realised):
        if actual.get("target") != planned.get("target"):
            raise ValueError("Realised event target differs from the planned target.")
        if actual.get("repair_outcome") != planned.get("repair_outcome"):
            raise ValueError("Realised repair outcome differs from the plan.")
        target = planned.get("target")
        event_type = planned["type"]
        surface_form = actual.get("surface_form")
        if event_type == "word_finding_failure" and planned.get(
            "repair_outcome"
        ) in {"requires_partner_cue", "unsuccessful"}:
            if _contains_term(utterance, target):
                raise ValueError("Unrecovered lexical target appears in the utterance.")
        if event_type == "word_finding_failure" and planned.get(
            "repair_outcome"
        ) == "successful_independent":
            if not _contains_term(utterance, target):
                raise ValueError("Independently recovered target is absent.")
        if event_type == "cued_retrieval_attempt" and planned.get(
            "repair_outcome"
        ) == "successful_after_cue":
            if not _contains_term(utterance, target):
                raise ValueError("Successful cued target is absent from the utterance.")
        if event_type == "semantic_paraphasia":
            if _contains_term(utterance, target):
                raise ValueError("Semantic-paraphasia target was not replaced.")
            if (
                not isinstance(surface_form, str)
                or not surface_form.strip()
                or not _contains_term(utterance, surface_form)
            ):
                raise ValueError(
                    "Semantic paraphasia needs a traceable surface_form in the utterance."
                )
        if event_type == "filled_pause":
            fillers = FILLED_PAUSE_RE.findall(utterance)
            if len(fillers) != 1:
                raise ValueError(
                    "A scheduled filled_pause requires exactly one 'um' or 'uh'."
                )
            if not isinstance(surface_form, str) or surface_form.lower() not in {
                "um",
                "uh",
            }:
                raise ValueError(
                    "A filled_pause event must report 'um' or 'uh' as surface_form."
                )
            if fillers[0].lower() != surface_form.lower():
                raise ValueError(
                    "The reported filled_pause surface_form is absent from the utterance."
                )
        if event_type == "supported_choice_response":
            realisation = str(planned.get("realisation", "")).lower()
            words = WORD_RE.findall(utterance.lower())
            if "begin with yes or no" in realisation:
                maximum = 4 if "filled_pause" in planned_types else 3
                if not words or words[0] not in {"yes", "no"} or len(words) > maximum:
                    raise ValueError(
                        "The scheduled yes/no-led response must begin with yes or "
                        f"no and contain at most {maximum} words."
                    )
            elif "select one supplied text option" in realisation:
                options = content_turn.get("support_options") or []
                identifies_option = any(
                    unit in retained and _contains_term(str(option), unit)
                    for option in options
                    for unit in content_turn.get("content_units") or []
                )
                if len(options) != 2 or not identifies_option:
                    raise ValueError(
                        "The supported choice response must clearly identify one "
                        "planned option."
                    )

    word_count = len(WORD_RE.findall(utterance))
    # Allow a small tolerance above the prompt target so a single natural
    # outlier does not discard an otherwise valid dialogue. Distributional
    # fit is assessed across the pilot rather than forced record by record.
    hard_maximum = {
        "anomic": 12,
        "broca": 10,
        "wernicke": 12,
        "global": 7,
    }.get(profile, 15)
    if word_count > hard_maximum:
        raise ValueError(
            f"{profile} patient turn has {word_count} words; hard pilot "
            f"maximum is {hard_maximum}. Rewrite the surface utterance within "
            "that limit by removing secondary details while preserving the "
            "scheduled event and one central content unit."
        )
    return parsed


def normalise_therapist_turn(
    parsed: dict[str, Any],
    *,
    assigned_strategy: str,
    choice_options: list[str] | None,
) -> dict[str, Any]:
    """Compile an exact forced-choice surface when the model paraphrases it."""

    actions = list(parsed.get("normalization_actions") or [])
    utterance = parsed.get("utterance")
    if (
        assigned_strategy == "choice between two options"
        and isinstance(utterance, str)
        and choice_options
        and len(choice_options) == 2
        and any(not _contains_term(utterance, option) for option in choice_options)
    ):
        first, second = (option.strip() for option in choice_options)
        parsed["utterance"] = f"Would you say {first}, or {second}?"
        actions.append({
            "type": "forced_choice_surface_compilation",
            "options": [first, second],
        })
    parsed["normalization_actions"] = actions
    return parsed


def build_deterministic_forced_choice(
    choice_options: list[str] | None,
) -> dict[str, Any]:
    """Build a forced-choice therapist turn without an LLM call.

    The two options are already produced by the intact semantic planner and
    validated before patient generation. Compiling this small surface form
    deterministically avoids paying for a model call whose output previously
    required frequent normalization.
    """

    if not choice_options or len(choice_options) != 2:
        raise ValueError("Forced-choice generation needs exactly two options.")
    first, second = (
        str(option).strip().rstrip(".?!") for option in choice_options
    )
    if not first or not second:
        raise ValueError("Forced-choice options must be non-empty.")
    return {
        "utterance": f"Would you say {first}, or {second}?",
        "strategy_used": "choice between two options",
        "repair_action": "forced_choice",
        "normalization_actions": [],
        "generation_mode": "deterministic",
    }


def build_deterministic_yes_no_confirmation(
    visible_patient_utterance: str,
) -> dict[str, Any]:
    """Confirm the visible response without inventing a new proposition."""

    if not isinstance(visible_patient_utterance, str) or not visible_patient_utterance.strip():
        raise ValueError("Yes/no confirmation needs a visible patient utterance.")
    claim = re.sub(
        r"\b(?:um|uh)\b\s*,?",
        "",
        visible_patient_utterance,
        flags=re.IGNORECASE,
    )
    claim = re.sub(r"\s+", " ", claim).strip().rstrip(" \t.,;:?!")
    if not claim:
        raise ValueError("Yes/no confirmation has no content to confirm.")
    utterance = f'Did you say, "{claim}"?'
    return {
        "utterance": utterance,
        "strategy_used": "yes-no confirmation when support is needed",
        "repair_action": "confirmation",
        "normalization_actions": [],
        "generation_mode": "deterministic",
    }


def build_deterministic_wait_time() -> dict[str, Any]:
    """Give processing time without adding a new proposition or question."""

    return {
        "utterance": "Take your time—there's no rush.",
        "strategy_used": "extra response time with minimal interruption",
        "repair_action": "wait_time",
        "normalization_actions": [],
        "generation_mode": "deterministic",
    }


def build_deterministic_open_follow_up(
    visible_patient_utterance: str,
    therapist_turn_index: int,
    scenario_variant: dict[str, Any] | None = None,
    scenario_anchor: str | None = None,
) -> dict[str, Any]:
    """Build a grounded follow-up from an anchor already visible to the user."""

    if not isinstance(visible_patient_utterance, str) or not visible_patient_utterance.strip():
        raise ValueError("Open follow-up needs a visible patient utterance.")
    scenario_variant = scenario_variant or {}
    grounded_anchor = (
        str(scenario_anchor).strip()
        if scenario_anchor
        and _contains_content_unit(visible_patient_utterance, str(scenario_anchor))
        else None
    )
    if grounded_anchor and therapist_turn_index == 2:
        phrase = (
            grounded_anchor
            if grounded_anchor.lower().endswith("ing")
            else f"the {grounded_anchor}"
        )
        variants = (f"Can you tell me more about {phrase}?",)
    else:
        variants = (
            (
                "Can you tell me a little more about that?",
                "What else would you like to say about that?",
                "Can you add one more detail about that?",
            )
            if therapist_turn_index == 2
            else {
                "past": ("How did that turn out?",),
                "routine": ("How does that usually help you?",),
                "future": ("What do you hope will happen?",),
            }.get(str(scenario_variant.get("temporal_mode")), (
                "Can you add one final detail about that?",
                "What else is important about that?",
                "Can you finish that thought?",
            ))
        )
    selector = sum(ord(character) for character in visible_patient_utterance)
    utterance = variants[selector % len(variants)]
    return {
        "utterance": utterance,
        "strategy_used": "open questions followed by one focused prompt",
        "repair_action": "none",
        "normalization_actions": [],
        "generation_mode": "deterministic",
    }


def validate_therapist_turn(
    parsed: dict[str, Any],
    *,
    assigned_strategy: str,
    cue_target: str | None,
    choice_options: list[str] | None = None,
    visible_patient_utterance: str | None = None,
    visible_patient_context: str | None = None,
) -> dict[str, Any]:
    utterance = parsed.get("utterance")
    if not isinstance(utterance, str) or not utterance.strip():
        raise ValueError("Therapist response has no utterance.")
    if "[" in utterance or "]" in utterance:
        raise ValueError("Therapist utterance contains bracketed action markup.")
    if parsed.get("strategy_used") != assigned_strategy:
        raise ValueError("Therapist did not report the assigned support strategy.")
    if len(WORD_RE.findall(utterance)) > 18:
        raise ValueError("Therapist utterance must contain at most 18 words.")
    # The prompt asks for one focused question. A two-question surface is kept
    # as a tolerance because the named open-question strategy can naturally be
    # realised as one broad invitation plus one brief focus. More than two is
    # treated as an interaction burden and rejected.
    if utterance.count("?") > 2:
        raise ValueError("Therapist utterance must ask at most two questions.")

    action = parsed.get("repair_action")
    expected_actions = {
        "semantic cueing": {"semantic_cue"},
        "phonological cueing": {"phonological_cue"},
        "choice between two options": {"forced_choice"},
        "extra response time with minimal interruption": {"wait_time"},
        "yes-no confirmation when support is needed": {
            "confirmation",
            "clarification",
        },
        "open questions followed by one focused prompt": {
            "none",
            "clarification",
        },
    }
    if action not in expected_actions[assigned_strategy]:
        raise ValueError(
            f"repair_action={action!r} is incompatible with {assigned_strategy!r}."
        )
    lowered = utterance.lower()
    if assigned_strategy == "phonological cueing" and not re.search(
        r"\b(sound|starts? with|first letter|first syllable)\b", lowered
    ):
        raise ValueError("Phonological cue lacks an explicit sound/letter cue.")
    if assigned_strategy == "semantic cueing":
        if cue_target and _contains_term(utterance, cue_target):
            raise ValueError("Semantic cue directly gives the target word.")
    if assigned_strategy == "choice between two options" and " or " not in lowered:
        raise ValueError("Forced-choice prompt does not present two options.")
    if assigned_strategy == "choice between two options":
        if not choice_options or len(choice_options) != 2:
            raise ValueError("Forced-choice prompt has no planned option pair.")
        if any(not _contains_term(utterance, option) for option in choice_options):
            raise ValueError("Forced-choice prompt does not contain both planned options.")
    if assigned_strategy == "extra response time with minimal interruption" and not re.search(
        r"\b(time|rush|wait|ready)\b", lowered
    ):
        raise ValueError("Wait-time strategy is not explicit in the utterance.")
    if assigned_strategy == "open questions followed by one focused prompt" and "?" not in utterance:
        raise ValueError("Open/focused prompt is not phrased as a question.")
    if assigned_strategy == "yes-no confirmation when support is needed" and "?" not in utterance:
        raise ValueError("Yes/no confirmation is not phrased as a question.")
    if (
        assigned_strategy == "yes-no confirmation when support is needed"
        and (visible_patient_context or visible_patient_utterance)
        and parsed.get("generation_mode") != "deterministic"
    ):
        context_stems = set(_content_stems(
            visible_patient_context or visible_patient_utterance or ""
        ))
        therapist_stems = set(_content_stems(utterance))
        confirmation_scaffolding = {
            "mean", "say", "right", "correct", "understand", "confirm",
        }
        unsupported = therapist_stems - context_stems - confirmation_scaffolding
        if unsupported:
            raise ValueError(
                "Yes/no confirmation introduces unsupported content words: "
                + ", ".join(sorted(unsupported))
            )
    if (
        assigned_strategy in {
            "open questions followed by one focused prompt",
            "yes-no confirmation when support is needed",
        }
        and visible_patient_utterance
    ):
        visible_words = _meaningful_words(visible_patient_utterance)
        therapist_words = _meaningful_words(utterance)
        generic_open_follow_up = (
            assigned_strategy == "open questions followed by one focused prompt"
            and any(
                marker in lowered
                for marker in (
                    "more about that",
                    "what else",
                    "one more detail",
                    "what happened next",
                    "what happened after that",
                    "how did that turn out",
                    "what was the result",
                    "what was the outcome",
                    "what usually happens after that",
                    "how does that usually help you",
                    "what do you usually do next",
                    "what will you do after that",
                    "what do you hope will happen",
                    "what is the next step in your plan",
                    "one final detail",
                    "what else is important",
                    "finish that thought",
                )
            )
        )
        if (
            visible_words
            and not visible_words.intersection(therapist_words)
            and not generic_open_follow_up
        ):
            raise ValueError(
                "Therapist follow-up does not reuse any meaningful word from "
                "the patient's visible response."
            )
    return parsed
