from __future__ import annotations

import copy
import random
from typing import Any

from .controlled_schema import EVENT_TYPES


PILOT_CONFIG_VERSION = "v2.7-pragmatic-dialogue-pilot"


TIME_FRAMES_BY_MODE = {
    "past": ("this morning", "yesterday", "last weekend", "recently"),
    "routine": ("usually",),
    "future": ("later today", "next weekend", "the next time"),
}
SOCIAL_FRAMES = (
    "alone",
    "with a family member",
    "with a friend",
    "with a neighbour",
    "in a community setting",
    "during an appointment",
)
DISCOURSE_GOALS_BY_MODE = {
    "past": (
        "describe one concrete event",
        "recall one specific detail",
        "explain one small problem",
    ),
    "routine": (
        "state a preference and one reason",
        "describe a short routine",
    ),
    "future": ("describe one future plan",),
}


def _compatible_temporal_modes(_topic: str) -> tuple[str, ...]:
    """Return the temporal modes used in the evaluated v2.7 pilot."""

    return ("past", "routine", "future")


def _compatible_social_frames(topic: str) -> tuple[str, ...]:
    """Avoid deterministic topic/social-frame contradictions."""

    value = topic.lower()
    if "family" in value:
        return ("with a family member",)
    if "school" in value or "memor" in value or "stor" in value:
        return ("with a family member", "with a friend")
    if "home" in value:
        return ("alone", "with a family member")
    if "daily routine" in value:
        return ("alone", "with a family member", "with a neighbour")
    if "friend" in value:
        return ("with a friend",)
    if "community" in value:
        return ("in a community setting",)
    if "appointment" in value or "health" in value:
        return ("during an appointment", "alone")
    if "helping" in value:
        return (
            "with a family member",
            "with a friend",
            "in a community setting",
        )
    return SOCIAL_FRAMES


def _make_scenario_variant(job: dict[str, Any], rng: random.Random) -> dict[str, str]:
    topic = str(job.get("session_topic") or "")
    temporal_mode = rng.choice(_compatible_temporal_modes(topic))
    discourse_goal = rng.choice(DISCOURSE_GOALS_BY_MODE[temporal_mode])
    return {
        "temporal_mode": temporal_mode,
        "time_frame": rng.choice(TIME_FRAMES_BY_MODE[temporal_mode]),
        "social_frame": rng.choice(
            _compatible_social_frames(str(job.get("session_topic") or ""))
        ),
        "discourse_goal": discourse_goal,
        "turn_progression": {
            "past": "main event -> compatible detail -> outcome",
            "routine": "main routine -> compatible detail -> usual benefit",
            "future": "main plan -> compatible detail -> expected outcome",
        }[temporal_mode],
    }


STYLE_SPECIFICATIONS: dict[str, dict[str, Any]] = {
    "anomic": {
        "content_plan_words_per_turn": {
            "minimum": 4,
            "typical": 6,
            "maximum": 8,
        },
        "content_plan_hard_maximum": 12,
        "target_words_per_turn": {"minimum": 3, "typical": 5, "maximum": 8},
        "surface_rules": [
            "Keep sentence structure mostly grammatical.",
            "Preserve a short subject-predicate grammar skeleton.",
            "Realise only the scheduled lexical-retrieval event.",
            "Tie every circumlocution or repair to the specified target word.",
            "Use a filled pause only when it is explicitly scheduled.",
        ],
        "avoid": [
            "random semantic errors",
            "telegraphic grammar",
            "a filler in every phrase",
        ],
    },
    "broca": {
        "content_plan_words_per_turn": {
            "minimum": 3,
            "typical": 5,
            "maximum": 7,
        },
        "content_plan_hard_maximum": 10,
        "target_words_per_turn": {"minimum": 2, "typical": 4, "maximum": 6},
        "surface_rules": [
            "Use effortful, content-rich output.",
            (
                "On a turn without agrammatic_omission, use a short but "
                "grammatical clause."
            ),
            (
                "When agrammatic_omission is scheduled, omit only one function "
                "word or inflection."
            ),
            "Preserve the main people, actions, objects, and time information.",
            "Use ordinary punctuation; do not represent every pause with ellipses.",
        ],
        "avoid": [
            "random word deletion",
            "word salad",
            "semantic drift not present in the event plan",
        ],
    },
    "wernicke": {
        "content_plan_words_per_turn": {
            "minimum": 4,
            "typical": 6,
            "maximum": 8,
        },
        "content_plan_hard_maximum": 12,
        "target_words_per_turn": {"minimum": 3, "typical": 5, "maximum": 7},
        "surface_rules": [
            "Keep a relatively fluent grammatical surface.",
            "Preserve ordinary function words and clause structure.",
            "Make only the scheduled semantic or comprehension error.",
            "Keep semantic substitutions traceable to a specified target.",
            "Maintain plausible conversational language outside the error.",
            "Use a filled pause only when it is explicitly scheduled.",
        ],
        "avoid": [
            "surreal or poetic nonsense",
            "unscheduled neologisms",
            "generic filler-based word searching",
        ],
    },
    "global": {
        "content_plan_words_per_turn": {
            "minimum": 3,
            "typical": 4,
            "maximum": 6,
        },
        "content_plan_hard_maximum": 10,
        "target_words_per_turn": {"minimum": 1, "typical": 3, "maximum": 6},
        "surface_rules": [
            "Express only one or two important information units.",
            "Keep every utterance at or below eight words.",
            "Keep short function words when they fit; limited information does not require random grammar deletion.",
            "Respond contingently to the visible therapist prompt.",
            "When a yes/no-led response is scheduled, begin with yes or no.",
            "Use text only; do not insert gesture or picture annotations.",
        ],
        "avoid": [
            "long complete explanations",
            "the same yes/no template in every turn",
            "bracketed non-verbal action markers",
        ],
    },
}


EVENT_GUIDANCE: dict[str, dict[str, str]] = {
    "word_finding_failure": {
        "good": (
            "Make the named target temporarily unavailable and use the planned "
            "circumlocution or incomplete self-repair."
        ),
        "bad": (
            "Do not add unrelated fillers unless a separate filled_pause event "
            "is scheduled, and do not lose several other words."
        ),
    },
    "cued_retrieval_attempt": {
        "good": "Produce the linked target after the partner cue.",
        "bad": "Do not introduce a different lexical problem in the same turn.",
    },
    "agrammatic_omission": {
        "good": (
            "Preserve the recognisable clause and omit exactly one function "
            "word or inflection."
        ),
        "bad": (
            "Do not remove every function word, shuffle content words, or make "
            "the meaning arbitrary."
        ),
    },
    "semantic_paraphasia": {
        "good": (
            "Replace the target with one plausible, semantically related but "
            "incorrect word and report that word as surface_form."
        ),
        "bad": "Do not use a bizarre unrelated word or invented word.",
    },
    "comprehension_mismatch": {
        "good": "Answer the planned misunderstood meaning rather than the intended one.",
        "bad": "Do not become globally incoherent or change multiple topics.",
    },
    "limited_information": {
        "good": "Retain one or two central content units in a very short response.",
        "bad": "Do not expand into a complete explanatory sentence.",
    },
    "supported_choice_response": {
        "good": (
            "Select or reject one visible option. When the scheduled mode says "
            "yes/no-led, begin with 'Yes' or 'No' and optionally add one short "
            "content word or phrase; keep the complete response within three "
            "words, or four when a filled pause is separately scheduled."
        ),
        "bad": "Do not mention options that the therapist did not provide.",
    },
    "filled_pause": {
        "good": (
            "Insert exactly one ordinary filled-pause token, either 'um' or "
            "'uh', at a plausible hesitation point."
        ),
        "bad": (
            "Do not repeat the filler, add ellipses as decoration, or turn the "
            "whole response into generic hesitation."
        ),
    },
}


def severity_band(value: Any) -> str:
    label = str(value or "moderate").strip().lower().replace("-", " ")
    if "severe" in label:
        return "severe"
    if "mild" in label and "moderate" not in label:
        return "mild"
    return "moderate"


def _event(
    event_type: str,
    *,
    realisation: str,
    repair_outcome: str,
    link_id: str | None = None,
) -> dict[str, Any]:
    return {
        "type": event_type,
        "realisation": realisation,
        "repair_outcome": repair_outcome,
        "link_id": link_id,
    }


FILLER_COUNT_WEIGHTS: dict[str, tuple[float, float, float]] = {
    # Hand-specified pilot mixtures for zero, one, or two filled pauses per
    # three-patient-turn dialogue. They are calibration controls, not clinical
    # prevalence estimates.
    "anomic": (0.10, 0.15, 0.75),
    "broca": (0.05, 0.05, 0.90),
    "wernicke": (0.20, 0.55, 0.25),
    "global": (0.05, 0.10, 0.85),
}


def _sample_filler_count(profile: str, rng: random.Random) -> int:
    zero_weight, one_weight, _two_weight = FILLER_COUNT_WEIGHTS[profile]
    roll = rng.random()
    if roll < zero_weight:
        return 0
    if roll < zero_weight + one_weight:
        return 1
    return 2


def _schedule_filled_pauses(
    *,
    turns: list[dict[str, Any]],
    profile: str,
    seed: int,
    dialogue_id: str,
) -> None:
    rng = random.Random(
        f"{PILOT_CONFIG_VERSION}:filled-pause:{seed}:{dialogue_id}"
    )
    count = _sample_filler_count(profile, rng)
    for index in rng.sample(range(3), count):
        turns[index]["events"].append(_event(
            "filled_pause",
            realisation="insert exactly one filled pause: um or uh",
            repair_outcome="none",
        ))


def make_behaviour_schedule(
    job: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Create a deterministic pilot schedule of observable turn events.

    The defaults make prompt behaviour testable. They are deliberately marked
    as pilot settings and must not be described as clinical distributions.
    """

    profile = str(job["profile"]).lower()
    severity = severity_band(job.get("severity"))
    rng = random.Random(f"{PILOT_CONFIG_VERSION}:{seed}:{job['dialogue_id']}")
    turns = [
        {
            "turn_index": index,
            "events": [],
            "support_strategy_after": (
                "open questions followed by one focused prompt"
            ),
        }
        for index in range(1, 4)
    ]

    if profile == "anomic":
        if severity == "mild":
            index = rng.randrange(3)
            turns[index]["events"] = [_event(
                "word_finding_failure",
                realisation="circumlocution followed by independent self-repair",
                repair_outcome="successful_independent",
            )]
        else:
            start = rng.choice((0, 1))
            link_id = "lexical-repair-1"
            turns[start]["events"] = [_event(
                "word_finding_failure",
                realisation="target-linked circumlocution without naming the target",
                repair_outcome="requires_partner_cue",
                link_id=link_id,
            )]
            turns[start + 1]["events"] = [_event(
                "cued_retrieval_attempt",
                realisation="produce the same target after the cue",
                repair_outcome="successful_after_cue",
                link_id=link_id,
            )]
            turns[start]["support_strategy_after"] = rng.choice((
                "semantic cueing",
                "phonological cueing",
            ))
    elif profile == "broca":
        omission_count = 2 if severity == "severe" else 1
        omission_indices = rng.sample(range(3), omission_count)
        for index in omission_indices:
            turns[index]["events"].append(_event(
                "agrammatic_omission",
                realisation="selective function-word or inflection omission",
                repair_outcome="none",
            ))
        for turn in turns:
            turn["support_strategy_after"] = rng.choice((
                "extra response time with minimal interruption",
                "open questions followed by one focused prompt",
            ))

    elif profile == "wernicke":
        # One focal disturbance is enough to make a short pilot dialogue
        # observable without turning the whole exchange into topic drift.  A
        # three-patient-turn exchange is too short to support a second focal
        # disturbance and a natural repair sequence, even for the severe pilot
        # band, so severity does not increase the event count here.
        primary_index = rng.randrange(3)
        primary_type = rng.choice((
            "semantic_paraphasia",
            "comprehension_mismatch",
        ))
        turns[primary_index]["events"] = [_event(
            primary_type,
            realisation=(
                "one semantically related substitution"
                if primary_type == "semantic_paraphasia"
                else "misunderstand exactly one detail while preserving the event"
            ),
            repair_outcome="unsuccessful",
        )]
        turns[primary_index]["support_strategy_after"] = (
            "yes-no confirmation when support is needed"
        )
    elif profile == "global":
        yes_no_rng = random.Random(
            f"{PILOT_CONFIG_VERSION}:global-yes-no:{seed}:{job['dialogue_id']}"
        )
        schedule_yes_no = yes_no_rng.random() < 0.75
        for index, turn in enumerate(turns):
            turn["events"] = [_event(
                "limited_information",
                realisation="retain only one or two central content units",
                repair_outcome="none",
            )]
            if index == 1:
                turn["events"].append(_event(
                    "supported_choice_response",
                    realisation="select one supplied text option",
                    repair_outcome="none",
                ))
            elif index == 2 and schedule_yes_no:
                turn["events"].append(_event(
                    "supported_choice_response",
                    realisation=(
                        "begin with yes or no; use at most three words, or four "
                        "when an explicitly scheduled filled pause is included"
                    ),
                    repair_outcome="none",
                ))
            turn["support_strategy_after"] = (
                "choice between two options"
                if index == 0
                else (
                    "yes-no confirmation when support is needed"
                    if index == 1 and schedule_yes_no
                    else "open questions followed by one focused prompt"
                )
            )
    else:
        raise ValueError(f"Unsupported v2 profile: {profile!r}")

    _schedule_filled_pauses(
        turns=turns,
        profile=profile,
        seed=seed,
        dialogue_id=str(job["dialogue_id"]),
    )

    scheduled_types = {
        event["type"] for turn in turns for event in turn["events"]
    }
    forbidden = [value for value in EVENT_TYPES if value not in scheduled_types]
    primary_strategy = next(
        (
            turn["support_strategy_after"]
            for turn in turns
            if turn["support_strategy_after"]
            != "open questions followed by one focused prompt"
        ),
        turns[0]["support_strategy_after"],
    )
    variant_rng = random.Random(
        f"{PILOT_CONFIG_VERSION}:scenario:{seed}:{job['dialogue_id']}"
    )
    return {
        "version": PILOT_CONFIG_VERSION,
        "calibration_status": "pilot defaults; not clinically calibrated",
        "profile": profile,
        "severity_band": severity,
        "style_specification": copy.deepcopy(STYLE_SPECIFICATIONS[profile]),
        "turns": turns,
        "forbidden_events": forbidden,
        "primary_strategy": primary_strategy,
        "scenario_variant": _make_scenario_variant(job, variant_rng),
    }
