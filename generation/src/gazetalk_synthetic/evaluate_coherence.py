from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .schema import validate_dialogue_text


WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SOCIAL_WITH_RE = re.compile(
    r"\bwith (?:a |your )?(?:friend|neighbou?r|family|sister|brother|"
    r"daughter|son|wife|husband)\b",
    re.IGNORECASE,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _issue(code: str, severity: str, detail: str) -> dict[str, str]:
    return {"code": code, "severity": severity, "detail": detail}


def audit_dialogue(
    record: dict[str, Any],
    trace: dict[str, Any] | None,
) -> dict[str, Any]:
    dialogue = validate_dialogue_text(str(record.get("text") or ""))["dialogue"]
    therapist = [turn["utterance"] for turn in dialogue if turn["speaker"] == "therapist"]
    patient = [turn["utterance"] for turn in dialogue if turn["speaker"] == "patient"]
    issues: list[dict[str, str]] = []

    def meaningful(text: str) -> set[str]:
        stopwords = {
            "a", "an", "and", "are", "at", "did", "do", "for", "i",
            "in", "is", "it", "me", "my", "no", "of", "on", "or",
            "say", "said", "that", "the", "to", "um", "uh", "was",
            "we", "were", "what", "with", "you", "your", "yes",
        }
        return {
            word for word in WORD_RE.findall(text.lower())
            if word not in stopwords and len(word) > 1
        }

    if len(set(" ".join(WORD_RE.findall(value.lower())) for value in patient)) < len(patient):
        issues.append(_issue(
            "repeated_patient_turn",
            "error",
            "Two patient turns repeat the same normalized surface message.",
        ))

    for index in (1, 2):
        therapist_turn = therapist[index]
        preceding_patient = patient[index - 1]
        if therapist_turn.lower().startswith("did you say"):
            if not meaningful(therapist_turn).intersection(
                meaningful(preceding_patient)
            ):
                issues.append(_issue(
                    "ungrounded_confirmation",
                    "error",
                    "A confirmation does not repeat meaningful content from "
                    "the preceding patient turn.",
                ))
            reply_words = WORD_RE.findall(patient[index].lower())
            if not reply_words or reply_words[0] not in {"yes", "no", "actually"}:
                issues.append(_issue(
                    "confirmation_not_answered",
                    "error",
                    "The next patient turn does not explicitly answer the "
                    "yes/no confirmation.",
                ))
            earlier_patient_context = " ".join(patient[:index])
            if not meaningful(patient[index]).intersection(
                meaningful(earlier_patient_context)
            ):
                issues.append(_issue(
                    "confirmation_reply_drift",
                    "error",
                    "The confirmation reply does not restate or correct a "
                    "previously visible patient detail.",
                ))

    scenario = (
        ((trace or {}).get("behaviour_schedule") or {}).get("scenario_variant")
        or {}
    )
    mode = str(scenario.get("temporal_mode") or "")
    social_frame = str(scenario.get("social_frame") or "")
    opening = therapist[0].lower()
    final_follow_up = therapist[2].lower()

    if social_frame == "alone" and SOCIAL_WITH_RE.search(opening):
        issues.append(_issue(
            "alone_social_conflict",
            "error",
            "The opening combines an alone frame with a social partner.",
        ))
    if social_frame != "alone" and "when you were alone" in opening:
        issues.append(_issue(
            "social_alone_conflict",
            "error",
            "The opening combines a social frame with an alone frame.",
        ))

    past_result_markers = (
        "what was the result",
        "what was the outcome",
        "how did that turn out",
        "what happened after",
        "what happened next",
    )
    future_markers = (
        "what will you",
        "what do you hope",
        "next step in your plan",
    )
    if mode == "future" and any(marker in final_follow_up for marker in past_result_markers):
        issues.append(_issue(
            "future_past_follow_up",
            "error",
            "A future scenario is followed by a past-result question.",
        ))
    if mode == "routine" and any(marker in final_follow_up for marker in past_result_markers):
        issues.append(_issue(
            "routine_one_off_follow_up",
            "error",
            "A routine scenario is followed by a one-off past-result question.",
        ))
    if mode == "past" and any(marker in final_follow_up for marker in future_markers):
        issues.append(_issue(
            "past_future_follow_up",
            "error",
            "A past scenario is followed by a future-plan question.",
        ))

    if trace:
        schedule_turns = (trace.get("behaviour_schedule") or {}).get("turns") or []
        wernicke_disturbances = sum(
            event.get("type") in {"semantic_paraphasia", "comprehension_mismatch"}
            for turn in schedule_turns
            for event in turn.get("events") or []
        )
        if str(record.get("profile")) == "wernicke" and wernicke_disturbances > 1:
            issues.append(_issue(
                "excessive_wernicke_disturbances",
                "error",
                "More than one focal semantic/comprehension disturbance is "
                "scheduled in a three-patient-turn exchange.",
            ))

        warnings = (trace.get("content_plan") or {}).get("coherence_warnings") or []
        if warnings:
            issues.append(_issue(
                "plan_anchor_warning",
                "warning",
                f"The content planner recorded {len(warnings)} adjacent-turn anchor warning(s).",
            ))

    errors = sum(item["severity"] == "error" for item in issues)
    warnings = sum(item["severity"] == "warning" for item in issues)
    return {
        "dialogue_id": record.get("dialogue_id"),
        "profile": record.get("profile"),
        "temporal_mode": mode,
        "social_frame": social_frame,
        "passed": errors == 0,
        "error_count": errors,
        "warning_count": warnings,
        "issue_codes": [item["code"] for item in issues],
        "issues": issues,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a conservative local coherence audit without an external model."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--trace")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    records = _read_jsonl(Path(args.input))
    traces = {
        str(item.get("dialogue_id")): item
        for item in (_read_jsonl(Path(args.trace)) if args.trace else [])
    }
    rows = [
        audit_dialogue(record, traces.get(str(record.get("dialogue_id"))))
        for record in records
    ]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "local_coherence_records.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "input_file": args.input,
        "records": len(rows),
        "trace_coverage": sum(bool(traces.get(str(record.get("dialogue_id")))) for record in records) / len(records) if records else 0.0,
        "passed": sum(row["passed"] for row in rows),
        "failed": sum(not row["passed"] for row in rows),
        "pass_rate": sum(row["passed"] for row in rows) / len(rows) if rows else 0.0,
        "issue_counts": dict(Counter(code for row in rows for code in row["issue_codes"])),
        "interpretation": (
            "Deterministic screen for known temporal, social-frame, repetition, "
            "and plan-anchor failure modes. Passing is not proof of pragmatic or clinical validity."
        ),
    }
    (output_dir / "local_coherence_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "local_coherence_records.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fieldnames = [
            "dialogue_id", "profile", "temporal_mode", "social_frame",
            "passed", "error_count", "warning_count", "issue_codes",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            flat = {key: row[key] for key in fieldnames}
            flat["issue_codes"] = ";".join(row["issue_codes"])
            writer.writerow(flat)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
