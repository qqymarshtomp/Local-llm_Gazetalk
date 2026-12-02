from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Iterable


WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


@dataclass(frozen=True)
class ConstraintConfig:
    """Project-level compatibility rules for fictional personas and outputs.

    These settings enforce internal simulation consistency. They are not
    clinical diagnostic criteria.
    """

    minimum_occupation_start_age: int = 14
    global_turn_warning_words: int = 8
    global_turn_error_words: int = 12

    def __post_init__(self) -> None:
        if self.minimum_occupation_start_age < 0:
            raise ValueError("minimum_occupation_start_age cannot be negative.")
        if self.global_turn_warning_words < 1:
            raise ValueError("global_turn_warning_words must be at least 1.")
        if self.global_turn_error_words <= self.global_turn_warning_words:
            raise ValueError(
                "global_turn_error_words must be greater than "
                "global_turn_warning_words."
            )


@dataclass(frozen=True)
class ConstraintIssue:
    severity: str
    code: str
    scope: str
    message: str
    persona_id: str | None = None
    dialogue_id: str | None = None
    profile: str | None = None
    turn_index: int | None = None
    observed: Any = None
    expected: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in asdict(self).items()
            if value is not None
        }


AGE_BANDS: dict[str, tuple[int, int | None]] = {
    "younger adult": (18, 39),
    "young adult": (18, 39),
    "middle aged adult": (40, 64),
    "older adult": (65, None),
}


def _normalise_label(value: Any) -> str:
    return " ".join(
        str(value or "")
        .strip()
        .lower()
        .replace("_", " ")
        .replace("-", " ")
        .split()
    )


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _severity_band(value: Any) -> str | None:
    label = _normalise_label(value)
    if not label:
        return None
    if label in {"unknown", "not known", "not available", "na", "n a"}:
        return None
    if "severe" in label:
        return "severe"
    if "moderate" in label:
        return "moderate"
    if "mild" in label:
        return "mild"
    return "unknown"


def _issue(
    *,
    severity: str,
    code: str,
    scope: str,
    message: str,
    persona: dict[str, Any] | None = None,
    dialogue_id: str | None = None,
    turn_index: int | None = None,
    observed: Any = None,
    expected: Any = None,
) -> ConstraintIssue:
    persona = persona or {}
    return ConstraintIssue(
        severity=severity,
        code=code,
        scope=scope,
        message=message,
        persona_id=(str(persona.get("persona_id")) if persona.get("persona_id") else None),
        dialogue_id=dialogue_id,
        profile=(str(persona.get("profile")) if persona.get("profile") else None),
        turn_index=turn_index,
        observed=observed,
        expected=expected,
    )


def check_persona_constraints(
    persona: dict[str, Any],
    config: ConstraintConfig | None = None,
) -> list[ConstraintIssue]:
    """Check age/history arithmetic and profile/severity consistency."""

    config = config or ConstraintConfig()
    issues: list[ConstraintIssue] = []
    age = _number(persona.get("age"))
    age_band = _normalise_label(persona.get("age_band"))

    if persona.get("age") is not None and age is None:
        issues.append(_issue(
            severity="error",
            code="age_not_numeric",
            scope="persona",
            message="The optional age field must be numeric.",
            persona=persona,
            observed=persona.get("age"),
            expected="numeric age",
        ))
    elif age is not None:
        if age < 18:
            issues.append(_issue(
                severity="error",
                code="age_below_adult_range",
                scope="persona",
                message="This adult aphasia persona has an age below 18.",
                persona=persona,
                observed=age,
                expected=">= 18",
            ))
        if age_band in AGE_BANDS:
            minimum, maximum = AGE_BANDS[age_band]
            if age < minimum or (maximum is not None and age > maximum):
                expected = f"{minimum}+" if maximum is None else f"{minimum}-{maximum}"
                issues.append(_issue(
                    severity="error",
                    code="age_band_mismatch",
                    scope="persona",
                    message="Numeric age is inconsistent with age_band.",
                    persona=persona,
                    observed={"age": age, "age_band": persona.get("age_band")},
                    expected=expected,
                ))

    history = persona.get("occupation_history")
    if history is None or (age is None and persona.get("age") is None):
        missing = []
        if persona.get("age") is None:
            missing.append("age")
        if history is None:
            missing.append("occupation_history")
        issues.append(_issue(
            severity="warning",
            code="occupation_timeline_not_checkable",
            scope="persona",
            message=(
                "A complete age/occupation timeline check requires exact age "
                "and structured occupation_history."
            ),
            persona=persona,
            observed={"missing_fields": missing},
            expected=["age", "occupation_history"],
        ))
    if history is not None:
        if not isinstance(history, list):
            issues.append(_issue(
                severity="error",
                code="occupation_history_not_list",
                scope="persona",
                message="occupation_history must be a list of role intervals.",
                persona=persona,
                observed=type(history).__name__,
                expected="list",
            ))
        else:
            for index, interval in enumerate(history, start=1):
                if not isinstance(interval, dict):
                    issues.append(_issue(
                        severity="error",
                        code="occupation_interval_not_object",
                        scope="persona",
                        message=f"Occupation interval {index} must be an object.",
                        persona=persona,
                        observed=type(interval).__name__,
                        expected="object",
                    ))
                    continue

                start_age = _number(interval.get("start_age"))
                end_age = _number(interval.get("end_age"))
                is_current = interval.get("current") is True

                if start_age is None:
                    issues.append(_issue(
                        severity="error",
                        code="occupation_start_age_missing",
                        scope="persona",
                        message=f"Occupation interval {index} needs a numeric start_age.",
                        persona=persona,
                        observed=interval,
                        expected="numeric start_age",
                    ))
                    continue

                if start_age < config.minimum_occupation_start_age:
                    issues.append(_issue(
                        severity="error",
                        code="occupation_starts_too_early",
                        scope="persona",
                        message=f"Occupation interval {index} starts before the configured minimum age.",
                        persona=persona,
                        observed=start_age,
                        expected=f">= {config.minimum_occupation_start_age}",
                    ))

                if interval.get("end_age") is not None and end_age is None:
                    issues.append(_issue(
                        severity="error",
                        code="occupation_end_age_not_numeric",
                        scope="persona",
                        message=f"Occupation interval {index} has a non-numeric end_age.",
                        persona=persona,
                        observed=interval.get("end_age"),
                        expected="numeric end_age, null, or omitted",
                    ))
                elif end_age is not None and end_age < start_age:
                    issues.append(_issue(
                        severity="error",
                        code="occupation_timeline_reversed",
                        scope="persona",
                        message=f"Occupation interval {index} ends before it begins.",
                        persona=persona,
                        observed={"start_age": start_age, "end_age": end_age},
                        expected="end_age >= start_age",
                    ))

                if is_current and end_age is not None:
                    issues.append(_issue(
                        severity="warning",
                        code="current_occupation_has_end_age",
                        scope="persona",
                        message=f"Occupation interval {index} is current but also has an end_age.",
                        persona=persona,
                        observed=interval,
                        expected="omit end_age when current=true",
                    ))

                if age is not None:
                    if start_age > age:
                        issues.append(_issue(
                            severity="error",
                            code="occupation_starts_after_current_age",
                            scope="persona",
                            message=f"Occupation interval {index} begins after the persona's current age.",
                            persona=persona,
                            observed={"start_age": start_age, "age": age},
                            expected="start_age <= age",
                        ))
                    if end_age is not None and end_age > age:
                        issues.append(_issue(
                            severity="error",
                            code="occupation_ends_after_current_age",
                            scope="persona",
                            message=f"Occupation interval {index} ends after the persona's current age.",
                            persona=persona,
                            observed={"end_age": end_age, "age": age},
                            expected="end_age <= age",
                        ))

    profile = _normalise_label(persona.get("profile"))
    severity = _severity_band(persona.get("severity"))
    if severity is None:
        issues.append(_issue(
            severity="warning",
            code="severity_missing",
            scope="persona",
            message="No severity is available for profile compatibility checking.",
            persona=persona,
            expected="mild, moderate, or severe",
        ))
    elif severity == "unknown":
        issues.append(_issue(
            severity="error",
            code="severity_unrecognised",
            scope="persona",
            message="Severity cannot be mapped to mild, moderate, or severe.",
            persona=persona,
            observed=persona.get("severity"),
            expected="mild, moderate, or severe",
        ))
    elif profile == "global" and severity == "mild":
        issues.append(_issue(
            severity="error",
            code="global_mild_incompatible",
            scope="persona",
            message=(
                "The repository defines global as a Severe/Global-like simulation "
                "profile, so mild is internally incompatible with this label."
            ),
            persona=persona,
            observed=severity,
            expected="severe (moderate is allowed with a warning)",
        ))
    elif profile == "global" and severity == "moderate":
        issues.append(_issue(
            severity="warning",
            code="global_moderate_review",
            scope="persona",
            message="A moderate Global-like persona should be reviewed before generation.",
            persona=persona,
            observed=severity,
            expected="severe is the default for this simulation profile",
        ))
    elif profile == "anomic" and severity == "severe":
        issues.append(_issue(
            severity="warning",
            code="anomic_severe_review",
            scope="persona",
            message="A severe Anomic/word-finding persona should be manually reviewed.",
            persona=persona,
            observed=severity,
            expected="mild or moderate is the usual project configuration",
        ))

    return issues


def check_dialogue_constraints(
    profile: str,
    parsed: dict[str, Any],
    *,
    persona_id: str | None = None,
    dialogue_id: str | None = None,
    config: ConstraintConfig | None = None,
) -> list[ConstraintIssue]:
    """Flag output that conflicts with the configured profile behaviour."""

    config = config or ConstraintConfig()
    if _normalise_label(profile) != "global":
        return []

    persona = {"persona_id": persona_id, "profile": profile}
    issues: list[ConstraintIssue] = []
    for turn_index, turn in enumerate(parsed.get("dialogue", []), start=1):
        if not isinstance(turn, dict) or turn.get("speaker") != "patient":
            continue
        word_count = len(WORD_RE.findall(str(turn.get("utterance", ""))))
        if word_count > config.global_turn_error_words:
            issues.append(_issue(
                severity="error",
                code="global_turn_excessively_long",
                scope="dialogue",
                message="Global-like patient turn exceeds the configured hard limit.",
                persona=persona,
                dialogue_id=dialogue_id,
                turn_index=turn_index,
                observed=word_count,
                expected=f"<= {config.global_turn_error_words} words",
            ))
        elif word_count > config.global_turn_warning_words:
            issues.append(_issue(
                severity="warning",
                code="global_turn_unusually_long",
                scope="dialogue",
                message="Global-like patient turn is unusually long and should be reviewed.",
                persona=persona,
                dialogue_id=dialogue_id,
                turn_index=turn_index,
                observed=word_count,
                expected=f"<= {config.global_turn_warning_words} words preferred",
            ))
    return issues


def has_errors(issues: Iterable[ConstraintIssue]) -> bool:
    return any(issue.severity == "error" for issue in issues)


def summarise_issues(issues: Iterable[ConstraintIssue]) -> dict[str, Any]:
    issue_list = list(issues)
    severities = {name: 0 for name in ("error", "warning")}
    codes: dict[str, int] = {}
    for issue in issue_list:
        severities[issue.severity] = severities.get(issue.severity, 0) + 1
        codes[issue.code] = codes.get(issue.code, 0) + 1
    return {
        "total": len(issue_list),
        "by_severity": severities,
        "by_code": dict(sorted(codes.items())),
    }


def prompt_constraint(profile: str, config: ConstraintConfig) -> str | None:
    if _normalise_label(profile) == "global":
        return (
            "Keep every patient utterance to at most "
            f"{config.global_turn_warning_words} words."
        )
    return None
