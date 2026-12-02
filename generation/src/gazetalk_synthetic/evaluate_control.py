from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

from .schema import validate_dialogue_text


def _load_by_id(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: {exc}"
                ) from exc
            dialogue_id = str(item.get("dialogue_id", "")).strip()
            if not dialogue_id:
                raise ValueError(f"Missing dialogue_id in {path} line {line_number}.")
            if dialogue_id in records:
                raise ValueError(f"Duplicate dialogue_id in {path}: {dialogue_id}")
            records[dialogue_id] = item
    return records


def evaluate_v2_records(
    dialogues: dict[str, dict[str, Any]],
    traces: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    profile_counts: Counter[str] = Counter()
    event_counts: Counter[str] = Counter()
    profile_retention: dict[str, list[float]] = defaultdict(list)
    rows: list[dict[str, Any]] = []
    structural_failures = 0
    surface_trace_mismatches = 0
    event_checks = 0
    event_matches = 0
    therapist_checks = 0
    therapist_matches = 0
    retry_stages = 0
    total_stages = 0
    bracketed_surface_turns = 0
    normalization_actions = 0
    normalization_action_types: Counter[str] = Counter()
    deterministic_therapist_turns = 0
    content_plan_coherence_warnings = 0

    for dialogue_id, record in dialogues.items():
        profile = str(record.get("profile", "unknown")).lower()
        profile_counts[profile] += 1
        try:
            parsed_dialogue = validate_dialogue_text(str(record.get("text", "")))
        except ValueError:
            structural_failures += 1
            continue
        trace = traces.get(dialogue_id)
        if trace is None:
            continue
        schedule = trace.get("behaviour_schedule", {})
        content_plan_coherence_warnings += len(
            (trace.get("content_plan") or {}).get("coherence_warnings") or []
        )
        turn_traces = trace.get("turn_traces", [])
        patient_surface = [
            turn["utterance"]
            for turn in parsed_dialogue["dialogue"]
            if turn["speaker"] == "patient"
        ]
        retention_values: list[float] = []

        for index, turn_trace in enumerate(turn_traces):
            planned = turn_trace.get("planned_events", [])
            realised = turn_trace.get("patient_output", {}).get(
                "realised_events", []
            )
            event_checks += max(len(planned), len(realised), 1)
            if [
                (event.get("type"), event.get("target"), event.get("repair_outcome"))
                for event in planned
            ] == [
                (event.get("type"), event.get("target"), event.get("repair_outcome"))
                for event in realised
            ]:
                event_matches += max(len(planned), 1)
            for event in planned:
                event_counts[str(event.get("type", "unknown"))] += 1

            patient_output = turn_trace.get("patient_output", {})
            patient_actions = patient_output.get("normalization_actions") or []
            normalization_actions += len(patient_actions)
            normalization_action_types.update(
                str(action.get("type", "unknown"))
                for action in patient_actions
                if isinstance(action, dict)
            )
            surface = str(patient_output.get("surface_utterance", ""))
            if index >= len(patient_surface) or surface != patient_surface[index]:
                surface_trace_mismatches += 1
            if "[" in surface or "]" in surface:
                bracketed_surface_turns += 1

            content_plan = turn_trace.get("content_plan", {})
            uses_misunderstood = any(
                event.get("type") == "comprehension_mismatch"
                for event in planned
            )
            available = (
                content_plan.get("misunderstood_content_units", [])
                if uses_misunderstood
                else content_plan.get("content_units", [])
            )
            retained = patient_output.get("retained_content_units", [])
            retention = len(retained) / len(available) if available else 0.0
            retention_values.append(retention)
            profile_retention[profile].append(retention)

            patient_stage = turn_trace.get("patient_stage", {})
            total_stages += 1
            retry_stages += int(patient_stage.get("attempt", 1) > 1)
            therapist_stage = turn_trace.get("therapist_stage")
            if therapist_stage:
                if therapist_stage.get("deterministic"):
                    deterministic_therapist_turns += 1
                else:
                    total_stages += 1
                    retry_stages += int(therapist_stage.get("attempt", 1) > 1)

            follow_up = turn_trace.get("therapist_follow_up")
            if follow_up is not None and index < len(schedule.get("turns", [])):
                follow_up_actions = follow_up.get("normalization_actions") or []
                normalization_actions += len(follow_up_actions)
                normalization_action_types.update(
                    str(action.get("type", "unknown"))
                    for action in follow_up_actions
                    if isinstance(action, dict)
                )
                therapist_checks += 1
                expected = schedule["turns"][index].get("support_strategy_after")
                if follow_up.get("strategy_used") == expected:
                    therapist_matches += 1

        total_stages += 1
        plan_attempt = trace.get("content_plan_stage", {}).get("attempt", 1)
        retry_stages += int(plan_attempt > 1)
        rows.append({
            "dialogue_id": dialogue_id,
            "profile": profile,
            "trace_present": 1,
            "validation_status": trace.get("validation_status"),
            "planned_event_count": sum(
                len(turn.get("planned_events", [])) for turn in turn_traces
            ),
            "mean_content_unit_retention": (
                fmean(retention_values) if retention_values else 0.0
            ),
        })

    trace_coverage = (
        len(set(dialogues) & set(traces)) / len(dialogues) if dialogues else 0.0
    )
    profile_summary = [
        {
            "profile": profile,
            "dialogues": profile_counts[profile],
            "mean_content_unit_retention": (
                fmean(profile_retention[profile])
                if profile_retention[profile]
                else 0.0
            ),
        }
        for profile in sorted(profile_counts)
    ]
    summary = {
        "dialogue_records": len(dialogues),
        "trace_records": len(traces),
        "trace_coverage": trace_coverage,
        "profile_counts": dict(sorted(profile_counts.items())),
        "structural_failures": structural_failures,
        "surface_trace_mismatches": surface_trace_mismatches,
        "planned_event_counts": dict(sorted(event_counts.items())),
        "planned_vs_realised_event_fidelity": (
            event_matches / event_checks if event_checks else 0.0
        ),
        "therapist_strategy_fidelity": (
            therapist_matches / therapist_checks if therapist_checks else 0.0
        ),
        "stages_requiring_retry": retry_stages,
        "stage_retry_rate": retry_stages / total_stages if total_stages else 0.0,
        "bracketed_surface_turns": bracketed_surface_turns,
        "deterministic_surface_normalization_actions": normalization_actions,
        "deterministic_surface_normalization_action_types": dict(
            sorted(normalization_action_types.items())
        ),
        "deterministic_therapist_turns": deterministic_therapist_turns,
        "content_plan_coherence_warnings": content_plan_coherence_warnings,
        "profile_content_unit_retention": profile_summary,
        "notes": {
            "event_fidelity": (
                "Checks planned annotations against generated annotations and "
                "deterministic validators; it is not independent clinical coding."
            ),
            "content_units": (
                "Content-unit retention uses model-produced plans and should be "
                "supplemented by blinded human review."
            ),
            "surface_normalization": (
                "Counts transparent deterministic transformations by type. Some "
                "are intentional compiler operations, such as supported-choice "
                "compaction; inspect the type breakdown before treating a high "
                "total as a prompt-level weakness."
            ),
            "deterministic_therapist_turns": (
                "Counts forced-choice turns compiled directly from the two "
                "validated options; these are not model-generation stages."
            ),
            "content_plan_coherence_warnings": (
                "Lexical-overlap warnings are diagnostic only because a coherent "
                "event can progress without repeating the same content word."
            ),
            "comparison": (
                "Run the standard evaluator separately for surface metrics and "
                "compare the 100-record pilot with a task/profile-matched real subset."
            ),
        },
    }
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate v2.7 control traces and dialogue output."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--output-dir", default="outputs/evaluation_v2_7")
    args = parser.parse_args()

    dialogues = _load_by_id(Path(args.input))
    traces = _load_by_id(Path(args.trace))
    summary, rows = evaluate_v2_records(dialogues, traces)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation_v2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "evaluation_v2_records.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fields = list(rows[0]) if rows else ["dialogue_id"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Results written to: {output_dir}")


if __name__ == "__main__":
    main()
