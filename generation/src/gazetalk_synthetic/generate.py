from __future__ import annotations

import argparse
import fcntl
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .clients import LLMClient, LLMResponse
from .constraints import ConstraintConfig, check_dialogue_constraints, check_persona_constraints, has_errors
from .planning import PROFILES, load_personas, plan_jobs
from .schema import validate_dialogue_text
from .behaviour import PILOT_CONFIG_VERSION, make_behaviour_schedule
from .prompts import (
    PROMPT_VERSION,
    build_content_plan_prompt,
    build_patient_prompt,
    build_therapist_prompt,
)
from .controlled_schema import (
    PATIENT_RESPONSE_FORMAT,
    PLAN_RESPONSE_FORMAT,
    THERAPIST_RESPONSE_FORMAT,
    build_deterministic_open_follow_up,
    build_deterministic_forced_choice,
    build_deterministic_wait_time,
    build_deterministic_yes_no_confirmation,
    normalise_content_plan,
    normalise_patient_turn,
    normalise_therapist_turn,
    parse_json_object,
    resolve_turn_events,
    validate_content_plan,
    validate_patient_turn,
    validate_therapist_turn,
)


@dataclass
class StageResult:
    parsed: dict[str, Any]
    response: LLMResponse
    attempt: int
    latency: float


def _write_jsonl(handle: Any, item: dict[str, Any]) -> None:
    handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    handle.flush()


def _call_stage(
    *,
    client: LLMClient,
    stage_name: str,
    system_prompt: str,
    user_prompt: str,
    response_format: dict[str, Any],
    schema_version: str,
    validator: Callable[[dict[str, Any]], dict[str, Any]],
    max_attempts: int,
    retry_wait: float,
    max_tokens: int,
    temperature: float,
) -> StageResult:
    last_error: Exception | None = None
    validation_feedback: list[str] = []
    for attempt in range(1, max_attempts + 1):
        started = time.time()
        try:
            attempt_user_prompt = user_prompt
            if last_error is not None:
                feedback_text = "\n".join(
                    f"- {message}" for message in validation_feedback[-3:]
                )
                attempt_user_prompt += (
                    "\n\nEarlier attempts were rejected by deterministic "
                    "validation for these reasons:\n"
                    f"{feedback_text}\n"
                    "Correct every listed inconsistency while preserving all "
                    "other requirements. Return a fresh JSON object only."
                )
                length_match = re.search(
                    r"patient turn has (\d+) words; hard pilot maximum is (\d+)",
                    str(last_error),
                )
                if length_match:
                    maximum = length_match.group(2)
                    attempt_user_prompt += (
                        "\n\nMandatory length correction: rewrite "
                        f"surface_utterance using no more than {maximum} ordinary "
                        "word tokens in total, including um or uh. Remove optional "
                        "setting, time, reason, and descriptive details first. Keep "
                        "the scheduled event, central meaning, and a recognisable "
                        "subject-predicate or predicate-object grammar skeleton; do "
                        "not strip function words merely to shorten the response. "
                        "Count the final words one by one before returning JSON."
                    )
                plan_length_match = re.search(
                    r"Content plan turn \d+ has \d+ words; .*range is \d+--(\d+)",
                    str(last_error),
                )
                if plan_length_match:
                    maximum = plan_length_match.group(1)
                    attempt_user_prompt += (
                        "\n\nMandatory intact-plan correction: rewrite all three "
                        "intended_message values as single simple clauses with no "
                        f"more than {maximum} ordinary word tokens each. Remove "
                        "optional descriptions and subordinate clauses, but keep "
                        "a concrete shared anchor in each adjacent message pair "
                        "and in their content_units lists."
                    )
                if (
                    "anchor content unit" in str(last_error)
                    or "scenario_anchor" in str(last_error)
                ):
                    attempt_user_prompt += (
                        "\n\nMandatory coherence correction: choose one concrete "
                        "single word as scenario_anchor. Copy that exact word "
                        "verbatim into all three visible planned messages and "
                        "their applicable content-unit lists. Also keep a "
                        "concrete shared word or short phrase in each adjacent "
                        "turn pair. On a comprehension mismatch, the "
                        "misunderstood message and units are the visible plan."
                    )
            response = client.generate(
                system_prompt,
                attempt_user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                bypass_cache=attempt > 1,
                response_format=response_format,
                schema_version=schema_version,
            )
            parsed = parse_json_object(response.text, stage_name)
            validator(parsed)
            return StageResult(
                parsed=parsed,
                response=response,
                attempt=attempt,
                latency=time.time() - started,
            )
        except Exception as exc:
            last_error = exc
            validation_feedback.append(f"{type(exc).__name__}: {exc}")
            print(
                f"[{stage_name}] attempt {attempt}/{max_attempts} failed: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            if attempt < max_attempts:
                time.sleep(retry_wait * (2 ** (attempt - 1)))
    assert last_error is not None
    raise last_error


def _response_usage(result: StageResult) -> dict[str, Any]:
    return {
        "attempt": result.attempt,
        "cached": result.response.cached,
        "input_tokens": result.response.input_tokens,
        "output_tokens": result.response.output_tokens,
        "latency_local": result.latency,
    }


def _known_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            dialogue_id = str(item.get("dialogue_id") or "")
            if not dialogue_id:
                continue
            if dialogue_id in seen:
                raise ValueError(
                    f"Duplicate dialogue_id in {path} at line {line_number}: "
                    f"{dialogue_id}. Deduplicate before resuming."
                )
            seen.add(dialogue_id)
    return seen


def _is_inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _balanced_quotas(pilot_size: int) -> dict[str, int]:
    if pilot_size < 4 or pilot_size > 100:
        raise ValueError("pilot_size must be between 4 and 100.")
    per_profile, remainder = divmod(pilot_size, len(PROFILES))
    return {
        profile: per_profile + int(index < remainder)
        for index, profile in enumerate(PROFILES)
    }


def _generate_one_dialogue(
    *,
    client: LLMClient,
    job: dict[str, Any],
    seed: int,
    max_attempts: int,
    retry_wait: float,
    request_pause: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    started = time.time()
    schedule = make_behaviour_schedule(job, seed)
    stage_results: list[StageResult] = []

    plan_system, plan_user = build_content_plan_prompt(job, schedule)
    plan_result = _call_stage(
        client=client,
        stage_name=f"{job['dialogue_id']}:content-plan",
        system_prompt=plan_system,
        user_prompt=plan_user,
        response_format=PLAN_RESPONSE_FORMAT,
        schema_version=f"{PROMPT_VERSION}:content-plan",
        validator=lambda value: validate_content_plan(
            normalise_content_plan(value, schedule), schedule
        ),
        max_attempts=max_attempts,
        retry_wait=retry_wait,
        max_tokens=900,
        temperature=0.3,
    )
    stage_results.append(plan_result)
    if request_pause > 0:
        time.sleep(request_pause)

    content_plan = plan_result.parsed
    dialogue: list[dict[str, str]] = [{
        "speaker": "therapist",
        "utterance": content_plan["opening_therapist_utterance"].strip(),
    }]
    turn_traces: list[dict[str, Any]] = []

    for patient_index in range(3):
        scheduled_turn = schedule["turns"][patient_index]
        content_turn = content_plan["turns"][patient_index]
        preceding_strategy = (
            schedule["turns"][patient_index - 1]["support_strategy_after"]
            if patient_index > 0
            else None
        )
        planned_events = resolve_turn_events(scheduled_turn, content_turn)
        current_therapist = dialogue[-1]["utterance"]
        prior_history = dialogue[:-1]
        patient_system, patient_user = build_patient_prompt(
            job=job,
            schedule=schedule,
            content_turn=content_turn,
            planned_events=planned_events,
            therapist_utterance=current_therapist,
            visible_history=prior_history,
            patient_turn_index=patient_index + 1,
            preceding_strategy=preceding_strategy,
        )
        patient_result = _call_stage(
            client=client,
            stage_name=f"{job['dialogue_id']}:patient-{patient_index + 1}",
            system_prompt=patient_system,
            user_prompt=patient_user,
            response_format=PATIENT_RESPONSE_FORMAT,
            schema_version=f"{PROMPT_VERSION}:patient-turn",
            validator=lambda value, events=planned_events, turn=content_turn,
            previous_strategy=preceding_strategy,
            prior_patient_context=" ".join(
                item["utterance"]
                for item in dialogue[:-1]
                if item["speaker"] == "patient"
            ): (
                validate_patient_turn(
                    normalise_patient_turn(value, turn),
                    planned_events=events,
                    content_turn=turn,
                    profile=job["profile"],
                    preceding_strategy=previous_strategy,
                    visible_patient_context=prior_patient_context,
                )
            ),
            max_attempts=max_attempts,
            retry_wait=retry_wait,
            max_tokens=600,
            temperature=0.35,
        )
        stage_results.append(patient_result)
        patient_output = normalise_patient_turn(
            patient_result.parsed, content_turn
        )
        dialogue.append({
            "speaker": "patient",
            "utterance": patient_output["surface_utterance"].strip(),
        })
        turn_trace: dict[str, Any] = {
            "patient_turn_index": patient_index + 1,
            "content_plan": content_turn,
            "planned_events": planned_events,
            "patient_output": patient_output,
            "patient_stage": _response_usage(patient_result),
        }
        if request_pause > 0:
            time.sleep(request_pause)

        if patient_index < 2:
            assigned_strategy = scheduled_turn["support_strategy_after"]
            cue_target = (
                content_turn.get("lexical_target")
                if assigned_strategy in {"semantic cueing", "phonological cueing"}
                else None
            )
            next_goal = content_plan["turns"][patient_index + 1]["therapist_goal"]
            choice_options = content_plan["turns"][patient_index + 1].get(
                "support_options"
            ) or []
            if assigned_strategy in {
                "choice between two options",
                "open questions followed by one focused prompt",
                "yes-no confirmation when support is needed",
                "extra response time with minimal interruption",
            }:
                if assigned_strategy == "choice between two options":
                    therapist_output = build_deterministic_forced_choice(
                        choice_options
                    )
                elif assigned_strategy == "yes-no confirmation when support is needed":
                    therapist_output = build_deterministic_yes_no_confirmation(
                        dialogue[-1]["utterance"]
                    )
                elif assigned_strategy == "extra response time with minimal interruption":
                    therapist_output = build_deterministic_wait_time()
                else:
                    therapist_output = build_deterministic_open_follow_up(
                        dialogue[-1]["utterance"],
                        patient_index + 2,
                        schedule.get("scenario_variant"),
                        content_plan.get("scenario_anchor"),
                    )
                validate_therapist_turn(
                    therapist_output,
                    assigned_strategy=assigned_strategy,
                    cue_target=None,
                    choice_options=choice_options,
                    visible_patient_utterance=dialogue[-1]["utterance"],
                )
                therapist_stage = {
                    "attempt": 0,
                    "cached": False,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "latency_local": 0.0,
                    "deterministic": True,
                }
            else:
                therapist_system, therapist_user = build_therapist_prompt(
                    job=job,
                    visible_history=dialogue,
                    assigned_strategy=assigned_strategy,
                    next_therapist_goal=next_goal,
                    cue_target=cue_target,
                    choice_options=choice_options,
                    therapist_turn_index=patient_index + 2,
                )
                therapist_result = _call_stage(
                    client=client,
                    stage_name=(
                        f"{job['dialogue_id']}:therapist-{patient_index + 2}"
                    ),
                    system_prompt=therapist_system,
                    user_prompt=therapist_user,
                    response_format=THERAPIST_RESPONSE_FORMAT,
                    schema_version=f"{PROMPT_VERSION}:therapist-turn",
                    validator=lambda value, strategy=assigned_strategy, target=cue_target, options=choice_options: (
                        validate_therapist_turn(
                            normalise_therapist_turn(
                                value,
                                assigned_strategy=strategy,
                                choice_options=options,
                            ),
                            assigned_strategy=strategy,
                            cue_target=target,
                            choice_options=options,
                            visible_patient_utterance=dialogue[-1]["utterance"],
                            visible_patient_context=" ".join(
                                turn["utterance"]
                                for turn in dialogue
                                if turn["speaker"] == "patient"
                            ),
                        )
                    ),
                    max_attempts=max_attempts,
                    retry_wait=retry_wait,
                    max_tokens=350,
                    temperature=0.3,
                )
                stage_results.append(therapist_result)
                therapist_output = normalise_therapist_turn(
                    therapist_result.parsed,
                    assigned_strategy=assigned_strategy,
                    choice_options=choice_options,
                )
                therapist_stage = _response_usage(therapist_result)
            dialogue.append({
                "speaker": "therapist",
                "utterance": therapist_output["utterance"].strip(),
            })
            turn_trace["therapist_follow_up"] = therapist_output
            turn_trace["therapist_stage"] = therapist_stage
            if request_pause > 0:
                time.sleep(request_pause)

        turn_traces.append(turn_trace)

    parsed_dialogue = validate_dialogue_text(json.dumps({"dialogue": dialogue}))
    constraint_issues = check_dialogue_constraints(
        job["profile"],
        parsed_dialogue,
        persona_id=job["persona_id"],
        dialogue_id=job["dialogue_id"],
        config=ConstraintConfig(),
    )
    if has_errors(constraint_issues):
        codes = ", ".join(
            issue.code for issue in constraint_issues if issue.severity == "error"
        )
        raise ValueError(f"Final dialogue failed constraints: {codes}")

    total_input = sum(
        result.response.input_tokens or 0 for result in stage_results
    )
    total_output = sum(
        result.response.output_tokens or 0 for result in stage_results
    )
    record = {
        "persona_id": job["persona_id"],
        "dialogue_id": job["dialogue_id"],
        "profile": job["profile"],
        "session_index": job["session_index"],
        "session_topic": job["session_topic"],
        "therapist_strategy": schedule["primary_strategy"],
        "backend": client.backend,
        "model": client.model,
        "cached": all(result.response.cached for result in stage_results),
        "input_tokens": total_input,
        "output_tokens": total_output,
        "attempt": max(result.attempt for result in stage_results),
        "latency_local": time.time() - started,
        "text": json.dumps(parsed_dialogue, ensure_ascii=False),
    }
    trace = {
        "persona_id": job["persona_id"],
        "dialogue_id": job["dialogue_id"],
        "profile": job["profile"],
        "prompt_version": PROMPT_VERSION,
        "behaviour_config_version": PILOT_CONFIG_VERSION,
        "behaviour_schedule": schedule,
        "content_plan": content_plan,
        "content_plan_stage": _response_usage(plan_result),
        "turn_traces": turn_traces,
        "final_constraint_issues": [
            issue.to_dict() for issue in constraint_issues
        ],
        "validation_status": "pass",
    }
    return record, trace


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a balanced controlled v2.7 validation pilot of at most "
            "100 synthetic dialogues."
        )
    )
    parser.add_argument("--personas", required=True)
    parser.add_argument("--pilot-size", type=int, default=100)
    parser.add_argument("--output", default="outputs/dialogues_v2_7_pilot_100.jsonl")
    parser.add_argument("--trace-output")
    parser.add_argument("--id-prefix", default="V27_")
    parser.add_argument("--backend", choices=("openai", "anthropic"), default="openai")
    parser.add_argument("--model")
    parser.add_argument("--cache", default="outputs/llm_cache_v2_7.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-attempts", type=int, default=4)
    parser.add_argument("--retry-wait", type=float, default=2.0)
    parser.add_argument("--request-pause", type=float, default=0.1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    try:
        quotas = _balanced_quotas(args.pilot_size)
    except ValueError as exc:
        parser.error(str(exc))
    if args.max_attempts < 1:
        parser.error("--max-attempts must be at least 1.")
    if not args.model and not args.dry_run:
        parser.error("--model is required unless --dry-run is used.")
    if args.resume and args.overwrite:
        parser.error("Choose either --resume or --overwrite, not both.")

    personas = load_personas(args.personas)
    persona_profile_counts = {
        profile: sum(persona["profile"] == profile for persona in personas)
        for profile in PROFILES
    }
    low_diversity_profiles = [
        profile for profile, count in persona_profile_counts.items() if count < 5
    ]
    if low_diversity_profiles:
        print(
            "Warning: fewer than five personas are available for: "
            + ", ".join(low_diversity_profiles)
            + ". The pilot can test prompt mechanics but not persona diversity.",
            file=sys.stderr,
        )
    persona_issues = [
        issue
        for persona in personas
        for issue in check_persona_constraints(persona, ConstraintConfig())
    ]
    if has_errors(persona_issues):
        parser.error(
            "Persona compatibility errors must be fixed before v2.7 generation: "
            + ", ".join(
                f"{issue.persona_id}:{issue.code}"
                for issue in persona_issues
                if issue.severity == "error"
            )
        )

    jobs = plan_jobs(
        personas,
        samples_per_persona=1,
        profile_counts=quotas,
        seed=args.seed,
        id_prefix=args.id_prefix,
    )
    if args.dry_run:
        preview = [
            {
                "dialogue_id": job["dialogue_id"],
                "profile": job["profile"],
                "topic": job["session_topic"],
                "behaviour_schedule": make_behaviour_schedule(job, args.seed),
            }
            for job in jobs[:4]
        ]
        print(json.dumps({
            "prompt_version": PROMPT_VERSION,
            "pilot_size": len(jobs),
            "profile_counts": quotas,
            "persona_profile_counts": persona_profile_counts,
            "persona_diversity_warning": low_diversity_profiles,
            "persona_warnings": [
                issue.to_dict()
                for issue in persona_issues
                if issue.severity == "warning"
            ],
            "first_jobs": preview,
        }, ensure_ascii=False, indent=2))
        return

    output_path = Path(args.output)
    trace_path = (
        Path(args.trace_output)
        if args.trace_output
        else output_path.with_suffix(output_path.suffix + ".generation_trace.jsonl")
    )
    error_path = output_path.with_suffix(output_path.suffix + ".errors.jsonl")
    repository_root = Path(__file__).resolve().parents[2]
    frozen_data_root = repository_root / "datasets"
    for path in (output_path, trace_path, error_path):
        if _is_inside(path, frozen_data_root):
            parser.error(
                f"Refusing to write inside the frozen dataset directory: {path}"
            )
    if len({path.resolve() for path in (output_path, trace_path, error_path)}) != 3:
        parser.error("Output, trace, and error paths must be different.")
    if output_path.exists() and not (args.resume or args.overwrite):
        parser.error(
            f"Output already exists: {output_path}. Use --resume or --overwrite."
        )

    for path in (output_path, trace_path, error_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output_path.with_suffix(output_path.suffix + ".lock")
    lock_handle = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error(
            f"Another generation process is already writing {output_path}."
        )
    completed = _known_ids(output_path) if args.resume else set()
    trace_ids = _known_ids(trace_path) if args.resume else set()
    pending = [job for job in jobs if job["dialogue_id"] not in completed]
    print(
        f"V2.7 pilot planned={len(jobs)}, completed={len(completed)}, "
        f"pending={len(pending)}"
    )

    client = LLMClient(
        backend=args.backend,
        model=args.model,
        cache_path=args.cache,
    )
    mode = "a" if args.resume else "w"
    successes = len(completed)
    failures = 0
    with output_path.open(mode, encoding="utf-8") as output_handle, \
            trace_path.open(mode, encoding="utf-8") as trace_handle, \
            error_path.open(mode, encoding="utf-8") as error_handle:
        for job in pending:
            try:
                record, trace = _generate_one_dialogue(
                    client=client,
                    job=job,
                    seed=args.seed,
                    max_attempts=args.max_attempts,
                    retry_wait=args.retry_wait,
                    request_pause=args.request_pause,
                )
                if job["dialogue_id"] not in trace_ids:
                    _write_jsonl(trace_handle, trace)
                    trace_ids.add(job["dialogue_id"])
                _write_jsonl(output_handle, record)
                successes += 1
            except Exception as exc:
                failures += 1
                _write_jsonl(error_handle, {
                    "persona_id": job["persona_id"],
                    "dialogue_id": job["dialogue_id"],
                    "profile": job["profile"],
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "time": time.time(),
                })
                print(
                    f"[{job['dialogue_id']}] failed: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )

            processed = successes + failures
            if processed % 10 == 0 or processed == len(jobs):
                print(
                    f"Processed {processed}/{len(jobs)}; "
                    f"success={successes}; failed={failures}"
                )

    print(f"Finished v2.7 pilot. Successful={successes}; failed={failures}.")
    print(f"Dialogue output: {output_path}")
    print(f"Generation trace: {trace_path}")
    print(f"Errors: {error_path}")


if __name__ == "__main__":
    main()
