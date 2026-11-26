"""Deterministic natural-language objective interpreter (proposal-only, requires confirmation)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Final, Literal

from neuroforge.domain.agent import ObjectiveDraftProposal
from neuroforge.domain.config import (
    SUPPORTED_OPERATIONAL_METRICS,
    SUPPORTED_PREDICTIVE_METRICS,
    ConstraintOperator,
    ConstraintSpec,
)
from neuroforge.domain.errors import ConfigValidationError

_METRIC_ALIASES: Final[tuple[tuple[str, str], ...]] = (
    ("p95_inference_latency_ms", "p95_inference_latency_ms"),
    ("p95 inference latency", "p95_inference_latency_ms"),
    ("p95 latency", "p95_inference_latency_ms"),
    ("inference latency", "p95_inference_latency_ms"),
    ("latency", "p95_inference_latency_ms"),
    ("serialized_model_size_mb", "serialized_model_size_mb"),
    ("serialized model size", "serialized_model_size_mb"),
    ("model size", "serialized_model_size_mb"),
    ("artifact size", "serialized_model_size_mb"),
    ("peak_memory_mb", "peak_memory_mb"),
    ("peak memory", "peak_memory_mb"),
    ("memory usage", "peak_memory_mb"),
    ("memory", "peak_memory_mb"),
    ("cold_start_ms", "cold_start_ms"),
    ("cold start latency", "cold_start_ms"),
    ("cold start", "cold_start_ms"),
    ("average precision", "pr_auc"),
    ("pr_auc", "pr_auc"),
    ("pr-auc", "pr_auc"),
    ("pr auc", "pr_auc"),
    ("auprc", "pr_auc"),
    ("roc_auc", "roc_auc"),
    ("roc-auc", "roc_auc"),
    ("roc auc", "roc_auc"),
    ("auroc", "roc_auc"),
    ("auc", "roc_auc"),
    ("f1_score", "f1"),
    ("f1-score", "f1"),
    ("f1 score", "f1"),
    ("f1", "f1"),
    ("true positive rate", "recall"),
    ("sensitivity", "recall"),
    ("recall", "recall"),
    ("tpr", "recall"),
    ("precision", "precision"),
    ("ppv", "precision"),
    ("accuracy", "accuracy"),
)

_METRIC_PATTERN_PART: Final[str] = "|".join(
    re.escape(alias) for alias, _ in sorted(_METRIC_ALIASES, key=lambda x: len(x[0]), reverse=True)
)
_ALIAS_MAP: Final[dict[str, str]] = dict(_METRIC_ALIASES)

_OP_ALIASES: Final[dict[str, ConstraintOperator]] = {
    ">=": ">=",
    "<=": "<=",
    ">": ">",
    "<": "<",
    "at least": ">=",
    "no less than": ">=",
    "greater than or equal to": ">=",
    "minimum": ">=",
    "min": ">=",
    "at most": "<=",
    "no more than": "<=",
    "less than or equal to": "<=",
    "maximum": "<=",
    "max": "<=",
    "under": "<",
    "below": "<",
    "less than": "<",
    "above": ">",
    "exceeds": ">",
    "greater than": ">",
}

_OP_PATTERN_PART: Final[str] = "|".join(
    re.escape(op) for op in sorted(_OP_ALIASES, key=len, reverse=True)
)

_CONSTRAINT_FORWARD_RE = re.compile(
    rf"(?P<metric>{_METRIC_PATTERN_PART})\s*(?:is|of|must be|should be)?\s*"
    rf"(?P<op>{_OP_PATTERN_PART})\s*"
    rf"(?P<value>-?\d+(?:\.\d+)?)\s*"
    rf"(?P<unit>%|percent|ms|msec|milliseconds?|s|sec|seconds?|kb|mb|gb)?\b"
    rf"(?P<pct_symbol>%)?",
    re.IGNORECASE,
)

_CONSTRAINT_PREFIX_RE = re.compile(
    rf"(?P<op>{_OP_PATTERN_PART})\s*"
    rf"(?P<value>-?\d+(?:\.\d+)?)\s*"
    rf"(?P<unit>%|percent|ms|msec|milliseconds?|s|sec|seconds?|kb|mb|gb)?\s*"
    rf"(?P<pct_symbol>%)?\s*(?:of\s+)?"
    rf"(?P<metric>{_METRIC_PATTERN_PART})\b",
    re.IGNORECASE,
)

_MAX_VERBS = r"maximize|maximise|max|optimize(?:\s+for)?|optimise(?:\s+for)?|improve|boost|higher"
_MIN_VERBS = r"minimize|minimise|min|reduce|lower|decrease"

_OBJECTIVE_WITH_DIR_RE = re.compile(
    rf"\b(?P<verb>{_MAX_VERBS}|{_MIN_VERBS})\s+(?:the\s+|validation\s+)?"
    rf"(?P<metric>{_METRIC_PATTERN_PART})\b",
    re.IGNORECASE,
)
_ANY_METRIC_RE = re.compile(rf"\b(?P<metric>{_METRIC_PATTERN_PART})\b", re.IGNORECASE)

_EXPLICIT_TARGET_RE = re.compile(
    r"\btarget(?:\s+column)?\s*(?:is|=|:)\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?",
    re.IGNORECASE,
)
_CLASSIFIER_TARGET_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s+(?:classifier|predictor|detection|model)\b",
    re.IGNORECASE,
)
_PREDICT_TARGET_RE = re.compile(
    r"\bpredict(?:ing)?\s+(?:customer\s+|user\s+|the\s+)?([A-Za-z_][A-Za-z0-9_]*)\b",
    re.IGNORECASE,
)
_POSITIVE_CLASS_RE = re.compile(
    r"\bpositive(?:\s+class|\s+label)?\s*(?:is|=|:)\s*['\"]?([A-Za-z0-9_.-]+)['\"]?",
    re.IGNORECASE,
)

_STOP_TARGET_WORDS: Final[frozenset[str]] = frozenset(
    {
        "a",
        "an",
        "the",
        "binary",
        "tabular",
        "ml",
        "machine",
        "learning",
        "classification",
        "classifier",
        "model",
        "customer",
        "user",
        "client",
        "target",
        "label",
        "outcome",
        "probabilities",
        "probability",
    }
)


def _spans_overlap(span: tuple[int, int], existing: Sequence[tuple[int, int]]) -> bool:
    return any(span[0] < end and start < span[1] for start, end in existing)


def _normalize_threshold(
    *,
    metric: str,
    raw_value: float,
    unit: str | None,
    assumptions: list[str],
    ambiguities: list[str],
) -> float:
    unit_lower = (unit or "").strip().lower()
    if metric in SUPPORTED_PREDICTIVE_METRICS:
        if unit_lower in {"%", "percent"}:
            threshold = raw_value / 100.0
            assumptions.append(
                f"Converted percentage constraint on '{metric}' ({raw_value}%) to {threshold:.4g}."
            )
        elif raw_value > 1.0 and raw_value <= 100.0 and not unit_lower:
            threshold = raw_value / 100.0
            ambiguities.append(
                f"Interpreted '{metric}' constraint value {raw_value} without '%' as "
                f"{threshold:.4g}."
            )
        else:
            threshold = raw_value

        if not (0.0 <= threshold <= 1.0):
            raise ConfigValidationError(
                f"Predictive metric constraint '{metric}' threshold {threshold} is outside [0, 1]."
            )
        return float(threshold)

    if metric in {"p95_inference_latency_ms", "cold_start_ms"}:
        if unit_lower in {"s", "sec", "second", "seconds"}:
            threshold = raw_value * 1000.0
            assumptions.append(
                f"Converted '{metric}' constraint from {raw_value}s to {threshold:.4g} ms."
            )
        elif unit_lower in {"ms", "msec", "millisecond", "milliseconds"}:
            threshold = raw_value
        elif not unit_lower:
            threshold = raw_value
            assumptions.append(
                f"Assumed milliseconds unit for '{metric}' constraint ({raw_value})."
            )
        else:
            raise ConfigValidationError(
                f"Incompatible unit '{unit}' for latency metric '{metric}'."
            )
        if threshold < 0.0:
            raise ConfigValidationError(
                f"Operational constraint '{metric}' threshold must be >= 0; got {threshold}."
            )
        return float(threshold)

    # Size / memory metrics in MB
    if unit_lower == "kb":
        threshold = raw_value / 1024.0
        assumptions.append(
            f"Converted '{metric}' constraint from {raw_value} KB to {threshold:.4g} MB."
        )
    elif unit_lower == "gb":
        threshold = raw_value * 1024.0
        assumptions.append(
            f"Converted '{metric}' constraint from {raw_value} GB to {threshold:.4g} MB."
        )
    elif unit_lower == "mb":
        threshold = raw_value
    elif not unit_lower:
        threshold = raw_value
        assumptions.append(f"Assumed megabytes (MB) unit for '{metric}' constraint ({raw_value}).")
    else:
        raise ConfigValidationError(
            f"Incompatible unit '{unit}' for size/memory metric '{metric}'."
        )

    if threshold < 0.0:
        raise ConfigValidationError(
            f"Operational constraint '{metric}' threshold must be >= 0; got {threshold}."
        )
    return float(threshold)


def _guess_target_and_positive_class(
    text: str,
    available_columns: Sequence[str] | None,
    assumptions: list[str],
    ambiguities: list[str],
) -> tuple[str | None, str | None]:
    target_guess: str | None = None
    explicit_target = _EXPLICIT_TARGET_RE.search(text)
    if explicit_target is not None:
        candidate = explicit_target.group(1)
        if available_columns:
            lookup = {col.lower(): col for col in available_columns}
            if candidate.lower() in lookup:
                target_guess = lookup[candidate.lower()]
                assumptions.append(
                    f"Matched explicit target '{target_guess}' against available_columns."
                )
            else:
                target_guess = candidate
                ambiguities.append(
                    f"Explicit target '{candidate}' was not found in available_columns."
                )
        else:
            target_guess = candidate
            ambiguities.append(
                f"Target '{candidate}' was parsed from text without verifying dataset columns."
            )
    elif available_columns:
        matched_cols = [
            col
            for col in available_columns
            if re.search(rf"\b{re.escape(col)}\b", text, re.IGNORECASE) is not None
        ]
        if len(matched_cols) == 1:
            target_guess = matched_cols[0]
            assumptions.append(
                f"Matched target column '{target_guess}' from objective text and available_columns."
            )
        elif len(matched_cols) > 1:
            target_guess = matched_cols[-1]
            ambiguities.append(
                f"Multiple available columns matched objective text ({matched_cols}); "
                f"tentatively guessed '{target_guess}'."
            )

    if target_guess is None:
        for pattern in (_CLASSIFIER_TARGET_RE, _PREDICT_TARGET_RE):
            m = pattern.search(text)
            if m is not None:
                word = m.group(1)
                if word.lower() not in _STOP_TARGET_WORDS:
                    target_guess = word
                    ambiguities.append(
                        f"Target column '{target_guess}' is a heuristic guess from objective text "
                        "and requires owner verification."
                    )
                    break

    if target_guess is None:
        ambiguities.append("Target column could not be inferred and must be specified by owner.")

    pos_match = _POSITIVE_CLASS_RE.search(text)
    if pos_match is not None:
        positive_class_guess: str | None = pos_match.group(1)
        assumptions.append(
            f"Extracted positive class '{positive_class_guess}' from objective text."
        )
    else:
        positive_class_guess = None
        ambiguities.append(
            "Positive class label was not specified in objective text and must be confirmed."
        )

    return target_guess, positive_class_guess


def interpret_objective_text(
    raw_text: str,
    *,
    available_columns: Sequence[str] | None = None,
) -> ObjectiveDraftProposal:
    """Parse a natural-language ML engineering goal into a proposal requiring confirmation."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ConfigValidationError("Objective text must be a non-empty string.")

    cleaned = " ".join(raw_text.strip().split())
    assumptions: list[str] = []
    ambiguities: list[str] = []
    matched_spans: list[tuple[int, int]] = []
    constraints: list[dict[str, Any]] = []

    def _collect_constraint(match: re.Match[str]) -> None:
        span = match.span()
        if _spans_overlap(span, matched_spans):
            return
        metric_alias = match.group("metric").lower()
        metric = _ALIAS_MAP[metric_alias]
        op_raw = " ".join(match.group("op").lower().split())
        operator = _OP_ALIASES[op_raw]
        raw_val = float(match.group("value"))
        unit = match.group("unit") or match.group("pct_symbol")
        threshold = _normalize_threshold(
            metric=metric,
            raw_value=raw_val,
            unit=unit,
            assumptions=assumptions,
            ambiguities=ambiguities,
        )
        eval_split = "benchmark" if metric in SUPPORTED_OPERATIONAL_METRICS else "validation"
        spec = ConstraintSpec(
            metric=metric,
            operator=operator,
            threshold=threshold,
            evaluation_split=eval_split,
        )
        constraints.append(spec.model_dump(mode="json"))
        matched_spans.append(span)

    for m in _CONSTRAINT_FORWARD_RE.finditer(cleaned):
        _collect_constraint(m)
    for m in _CONSTRAINT_PREFIX_RE.finditer(cleaned):
        _collect_constraint(m)

    objective_metric: str | None = None
    direction: Literal["maximize", "minimize"] | None = None

    for m in _OBJECTIVE_WITH_DIR_RE.finditer(cleaned):
        if _spans_overlap(m.span(), matched_spans):
            continue
        verb = m.group("verb").lower()
        metric = _ALIAS_MAP[m.group("metric").lower()]
        objective_metric = metric
        if re.fullmatch(_MIN_VERBS, verb, re.IGNORECASE):
            direction = "minimize"
        elif verb.startswith(("optim", "improve", "boost")):
            direction = "minimize" if metric in SUPPORTED_OPERATIONAL_METRICS else "maximize"
            assumptions.append(
                f"Inferred direction '{direction}' for '{metric}' from generic verb '{verb}'."
            )
        else:
            direction = "maximize"
        break

    if objective_metric is None:
        for m in _ANY_METRIC_RE.finditer(cleaned):
            if _spans_overlap(m.span(), matched_spans):
                continue
            objective_metric = _ALIAS_MAP[m.group("metric").lower()]
            direction = (
                "minimize" if objective_metric in SUPPORTED_OPERATIONAL_METRICS else "maximize"
            )
            ambiguities.append(
                f"Optimization direction for '{objective_metric}' was not explicitly stated; "
                f"assumed '{direction}'."
            )
            break

    if objective_metric is None or direction is None:
        raise ConfigValidationError(
            "Could not parse a recognizable primary objective metric from objective text."
        )

    target_guess, positive_class_guess = _guess_target_and_positive_class(
        cleaned,
        available_columns=available_columns,
        assumptions=assumptions,
        ambiguities=ambiguities,
    )

    assumptions.append(
        "Default decision threshold 0.50 assumed unless threshold tuning is enabled."
    )
    ambiguities.append(
        "Split strategy (e.g., stratified_random vs temporal/group) must be explicitly confirmed "
        "by the owner (D-019)."
    )

    rationale = (
        f"Parsed primary objective '{direction} {objective_metric}' with "
        f"{len(constraints)} structured constraint(s)."
    )
    return ObjectiveDraftProposal(
        raw_objective_text=cleaned,
        target_guess=target_guess,
        positive_class_guess=positive_class_guess,
        objective_metric=objective_metric,
        direction=direction,
        constraints=constraints,
        rationale=rationale,
        assumptions=assumptions,
        ambiguities=ambiguities,
        requires_owner_confirmation=True,
    )
