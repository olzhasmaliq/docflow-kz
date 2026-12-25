"""Leak-free post-hoc 1-parameter temperature scaling for confidence calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

_EPS = 1e-4
_MIN_TEMP = 0.25
_MAX_TEMP = 10.0


@dataclass(frozen=True)
class CalibrationFit:
    temperature: float
    objective: Literal["nll", "brier"]
    train_n: int
    raw_brier: float
    fitted_brier: float
    raw_nll: float
    fitted_nll: float


def _clip_prob(p: float) -> float:
    return min(1.0 - _EPS, max(_EPS, float(p)))


def _logit(p: float) -> float:
    cp = _clip_prob(p)
    return math.log(cp / (1.0 - cp))


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def scale_confidence(p: float, temperature: float) -> float:
    """Apply 1-parameter temperature scaling on log-odds: sigmoid(logit(p) / T)."""
    t = max(temperature, _EPS)
    return round(_sigmoid(_logit(p) / t), 6)


def apply_temperature(confidences: list[float], temperature: float) -> list[float]:
    """Apply fitted temperature T to a sequence of raw probabilities."""
    return [scale_confidence(p, temperature) for p in confidences]


def _brier(probs: list[float], outcomes: list[int]) -> float:
    if not probs:
        return 0.0
    return sum((p - y) ** 2 for p, y in zip(probs, outcomes, strict=True)) / len(probs)


def _nll(probs: list[float], outcomes: list[int]) -> float:
    if not probs:
        return 0.0
    total = 0.0
    for p, y in zip(probs, outcomes, strict=True):
        cp = _clip_prob(p)
        total += -(math.log(cp) if y == 1 else math.log(1.0 - cp))
    return total / len(probs)


def fit_temperature(
    confidences: list[float],
    outcomes: list[int],
    *,
    objective: Literal["nll", "brier"] = "nll",
) -> CalibrationFit:
    """Fit 1-parameter temperature T via deterministic grid + golden-section search.

    MUST be called strictly on the calibration split — never on holdout data.
    """
    if len(confidences) != len(outcomes):
        raise ValueError("confidences and outcomes must have identical lengths.")
    if not confidences:
        return CalibrationFit(
            temperature=1.0,
            objective=objective,
            train_n=0,
            raw_brier=0.0,
            fitted_brier=0.0,
            raw_nll=0.0,
            fitted_nll=0.0,
        )

    loss_fn = _nll if objective == "nll" else _brier

    def _eval(t: float) -> float:
        scaled = [_sigmoid(_logit(p) / t) for p in confidences]
        return loss_fn(scaled, outcomes)

    # 1. Coarse log-spaced grid search across [_MIN_TEMP, _MAX_TEMP]
    steps = 120
    best_t = 1.0
    best_loss = _eval(1.0)
    log_lo = math.log(_MIN_TEMP)
    log_hi = math.log(_MAX_TEMP)
    grid = [math.exp(log_lo + (log_hi - log_lo) * i / steps) for i in range(steps + 1)]
    best_idx = 0
    for idx, cand_t in enumerate(grid):
        val = _eval(cand_t)
        if val < best_loss:
            best_loss = val
            best_t = cand_t
            best_idx = idx

    # 2. Golden-section refinement around best grid bracket
    a = grid[max(0, best_idx - 1)]
    b = grid[min(len(grid) - 1, best_idx + 1)]
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(32):
        c = b - (b - a) * inv_phi
        d = a + (b - a) * inv_phi
        if _eval(c) < _eval(d):
            b = d
        else:
            a = c
    refined_t = round((a + b) / 2.0, 4)
    if _eval(refined_t) < best_loss:
        best_t = refined_t

    raw_probs = [_clip_prob(p) for p in confidences]
    fitted_probs = apply_temperature(confidences, best_t)
    return CalibrationFit(
        temperature=round(best_t, 4),
        objective=objective,
        train_n=len(confidences),
        raw_brier=round(_brier(raw_probs, outcomes), 4),
        fitted_brier=round(_brier(fitted_probs, outcomes), 4),
        raw_nll=round(_nll(raw_probs, outcomes), 4),
        fitted_nll=round(_nll(fitted_probs, outcomes), 4),
    )
