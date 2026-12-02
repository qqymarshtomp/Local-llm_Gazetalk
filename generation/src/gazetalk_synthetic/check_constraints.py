from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .constraints import (
    ConstraintConfig,
    ConstraintIssue,
    check_dialogue_constraints,
    check_persona_constraints,
)
from .schema import validate_dialogue_text


PROFILES = {"anomic", "broca", "wernicke", "global"}


def _read_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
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
            if not isinstance(item, dict):
                raise ValueError(
                    f"Expected a JSON object in {path} at line {line_number}."
                )
            yield line_number, item


def audit_persona_file(
    path: Path,
    config: ConstraintConfig,
) -> tuple[int, list[ConstraintIssue]]:
    count = 0
    issues: list[ConstraintIssue] = []
    seen: set[str] = set()
    for line_number, persona in _read_jsonl(path):
        count += 1
        persona_id = str(persona.get("persona_id", "")).strip()
        profile = str(persona.get("profile", "")).strip().lower()
        if not persona_id:
            issues.append(ConstraintIssue(
                severity="error",
                code="persona_id_missing",
                scope="persona",
                message=f"Persona line {line_number} has no persona_id.",
                profile=profile or None,
            ))
        elif persona_id in seen:
            issues.append(ConstraintIssue(
                severity="error",
                code="persona_id_duplicate",
                scope="persona",
                message=f"persona_id {persona_id!r} occurs more than once.",
                persona_id=persona_id,
                profile=profile or None,
            ))
        else:
            seen.add(persona_id)

        if profile not in PROFILES:
            issues.append(ConstraintIssue(
                severity="error",
                code="profile_unsupported",
                scope="persona",
                message=f"Unsupported profile {profile!r}.",
                persona_id=persona_id or None,
                profile=profile or None,
                expected=sorted(PROFILES),
            ))

        normalised = dict(persona)
        normalised["persona_id"] = persona_id
        normalised["profile"] = profile
        issues.extend(check_persona_constraints(normalised, config))
    return count, issues


def _dialogue_payload(record: dict[str, Any]) -> str:
    if "text" in record:
        payload = record["text"]
        if isinstance(payload, str):
            return payload
        return json.dumps(payload, ensure_ascii=False)
    if "dialogue" in record:
        return json.dumps({"dialogue": record["dialogue"]}, ensure_ascii=False)
    raise ValueError("Record contains neither text nor dialogue.")


def audit_dialogue_file(
    path: Path,
    config: ConstraintConfig,
) -> tuple[int, list[ConstraintIssue]]:
    count = 0
    issues: list[ConstraintIssue] = []
    for line_number, record in _read_jsonl(path):
        count += 1
        profile = str(record.get("profile", "")).strip().lower()
        persona_id = str(record.get("persona_id", "")).strip() or None
        dialogue_id = str(record.get("dialogue_id", "")).strip() or None
        if profile not in PROFILES:
            issues.append(ConstraintIssue(
                severity="error",
                code="profile_unsupported",
                scope="dialogue",
                message=f"Unsupported or missing profile at line {line_number}.",
                persona_id=persona_id,
                dialogue_id=dialogue_id,
                profile=profile or None,
                expected=sorted(PROFILES),
            ))
            continue

        try:
            parsed = validate_dialogue_text(_dialogue_payload(record))
        except (TypeError, ValueError) as exc:
            issues.append(ConstraintIssue(
                severity="error",
                code="dialogue_schema_invalid",
                scope="dialogue",
                message=f"Line {line_number}: {exc}",
                persona_id=persona_id,
                dialogue_id=dialogue_id,
                profile=profile,
            ))
            continue

        issues.extend(check_dialogue_constraints(
            profile,
            parsed,
            persona_id=persona_id,
            dialogue_id=dialogue_id,
            config=config,
        ))
    return count, issues


def build_summary(
    *,
    persona_count: int,
    dialogue_count: int,
    issues: list[ConstraintIssue],
    config: ConstraintConfig,
) -> dict[str, Any]:
    by_severity = Counter(issue.severity for issue in issues)
    by_code = Counter(issue.code for issue in issues)
    by_profile = Counter(issue.profile or "unknown" for issue in issues)
    affected_personas = {
        issue.persona_id for issue in issues if issue.persona_id
    }
    affected_dialogues = {
        issue.dialogue_id for issue in issues if issue.dialogue_id
    }
    return {
        "persona_records_checked": persona_count,
        "dialogue_records_checked": dialogue_count,
        "total_issues": len(issues),
        "affected_personas": len(affected_personas),
        "affected_dialogues": len(affected_dialogues),
        "by_severity": {
            name: by_severity.get(name, 0) for name in ("error", "warning")
        },
        "by_code": dict(sorted(by_code.items())),
        "by_profile": dict(sorted(by_profile.items())),
        "configuration": {
            "minimum_occupation_start_age": config.minimum_occupation_start_age,
            "global_turn_warning_words": config.global_turn_warning_words,
            "global_turn_error_words": config.global_turn_error_words,
        },
        "interpretation": (
            "These are project-level compatibility checks, not clinical "
            "diagnostic validation."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit persona and dialogue compatibility constraints."
    )
    parser.add_argument("--personas", help="Optional persona JSONL file.")
    parser.add_argument(
        "--dialogues",
        nargs="*",
        default=[],
        help="One or more generated dialogue JSONL files.",
    )
    parser.add_argument("--output-dir", default="outputs/constraint_audit")
    parser.add_argument("--minimum-occupation-start-age", type=int, default=14)
    parser.add_argument("--global-turn-warning-words", type=int, default=8)
    parser.add_argument("--global-turn-error-words", type=int, default=12)
    parser.add_argument(
        "--fail-on",
        choices=("never", "error", "warning"),
        default="error",
        help="Set the process exit threshold for automated checks.",
    )
    args = parser.parse_args()

    if not args.personas and not args.dialogues:
        parser.error("Provide --personas, --dialogues, or both.")

    try:
        config = ConstraintConfig(
            minimum_occupation_start_age=args.minimum_occupation_start_age,
            global_turn_warning_words=args.global_turn_warning_words,
            global_turn_error_words=args.global_turn_error_words,
        )
    except ValueError as exc:
        parser.error(str(exc))

    persona_count = 0
    dialogue_count = 0
    issues: list[ConstraintIssue] = []
    if args.personas:
        checked, found = audit_persona_file(Path(args.personas), config)
        persona_count += checked
        issues.extend(found)
    for dialogue_path in args.dialogues:
        checked, found = audit_dialogue_file(Path(dialogue_path), config)
        dialogue_count += checked
        issues.extend(found)

    summary = build_summary(
        persona_count=persona_count,
        dialogue_count=dialogue_count,
        issues=issues,
        config=config,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "constraint_summary.json"
    issue_path = output_dir / "constraint_issues.jsonl"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with issue_path.open("w", encoding="utf-8") as handle:
        for issue in issues:
            handle.write(json.dumps(issue.to_dict(), ensure_ascii=False) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Summary: {summary_path}")
    print(f"Issues: {issue_path}")

    errors = summary["by_severity"]["error"]
    warnings = summary["by_severity"]["warning"]
    if args.fail_on == "error" and errors:
        raise SystemExit(1)
    if args.fail_on == "warning" and (errors or warnings):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
