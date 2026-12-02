from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


PROFILES = ("anomic", "broca", "wernicke", "global")

TOPICS = (
    "daily routine",
    "family memories",
    "favorite hobbies",
    "health and wellbeing",
    "previous work experience",
    "weekend activities",
    "food and cooking",
    "travel experiences",
    "community activities",
    "personal stories",
    "shopping and errands",
    "a recent appointment",
    "weather and seasonal activities",
    "home tasks",
    "friends and social events",
)

THERAPIST_STRATEGIES = (
    "open questions followed by one focused prompt",
    "yes-no confirmation when support is needed",
    "semantic cueing",
    "phonological cueing",
    "extra response time with minimal interruption",
    "choice between two options",
)


def load_personas(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate fictional JSONL personas."""

    personas: list[dict[str, Any]] = []
    seen: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at persona line {line_number}: {exc}"
                ) from exc
            if not isinstance(item, dict):
                raise ValueError(f"Persona line {line_number} is not an object.")

            persona_id = str(item.get("persona_id", "")).strip()
            profile = str(item.get("profile", "")).strip().lower()
            if not persona_id:
                raise ValueError(f"Persona line {line_number} has no persona_id.")
            if persona_id in seen:
                raise ValueError(f"Duplicate persona_id: {persona_id}")
            if profile not in PROFILES:
                raise ValueError(
                    f"Persona {persona_id} has unsupported profile {profile!r}."
                )

            item["persona_id"] = persona_id
            item["profile"] = profile
            personas.append(item)
            seen.add(persona_id)

    if not personas:
        raise ValueError("No personas were loaded.")
    return personas


def _job_from_persona(
    persona: dict[str, Any],
    session_index: int,
    seed: int,
    id_prefix: str,
) -> dict[str, Any]:
    job = dict(persona)
    job["session_index"] = session_index
    job["dialogue_id"] = (
        f"{id_prefix}{persona['persona_id']}_D{session_index}"
    )
    rng = random.Random(f"{seed}:{job['dialogue_id']}")
    persona_topics = [
        str(topic).strip()
        for topic in persona.get("topics", [])
        if str(topic).strip()
    ]
    job["session_topic"] = rng.choice(persona_topics or list(TOPICS))
    job["therapist_strategy"] = rng.choice(list(THERAPIST_STRATEGIES))
    return job


def plan_jobs(
    personas: list[dict[str, Any]],
    samples_per_persona: int,
    profile_counts: dict[str, int] | None,
    seed: int,
    id_prefix: str = "",
) -> list[dict[str, Any]]:
    """Create a deterministic, optionally balanced generation plan."""

    if samples_per_persona < 1:
        raise ValueError("samples_per_persona must be at least 1.")

    jobs: list[dict[str, Any]] = []
    if profile_counts is None:
        for persona in personas:
            for session_index in range(1, samples_per_persona + 1):
                jobs.append(
                    _job_from_persona(persona, session_index, seed, id_prefix)
                )
    else:
        by_profile: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for persona in personas:
            by_profile[persona["profile"]].append(persona)

        for profile in PROFILES:
            quota = profile_counts.get(profile, 0)
            candidates = list(by_profile.get(profile, []))
            if quota and not candidates:
                raise ValueError(f"No persona is available for profile {profile!r}.")
            random.Random(f"{seed}:{profile}").shuffle(candidates)
            session_counts: dict[str, int] = defaultdict(int)
            for index in range(quota):
                persona = candidates[index % len(candidates)]
                persona_id = persona["persona_id"]
                session_counts[persona_id] += 1
                jobs.append(
                    _job_from_persona(
                        persona,
                        session_counts[persona_id],
                        seed,
                        id_prefix,
                    )
                )

    random.Random(seed).shuffle(jobs)
    return jobs
