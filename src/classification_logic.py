"""ABO/Rh decision table and uncertainty rule."""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import REAGENTS

ABO = {(1, 0): "A", (0, 1): "B", (1, 1): "AB", (0, 0): "O"}
MIN_WELL_CONFIDENCE = 0.80


def states_to_group(anti_a: int, anti_b: int, anti_d: int) -> str:
    """(1 = clumped, 0 = smooth) per well -> class name such as 'AB_Negative'."""
    return ABO[(int(anti_a), int(anti_b))] + ("_Positive" if anti_d else "_Negative")


@dataclass
class Decision:
    group: str
    states: list[int]
    well_confidence: list[float]
    confidence: float  # product of the three well confidences
    uncertain: bool
    reasons: list[str] = field(default_factory=list)  # why the result is uncertain


def second_opinion(p_main, p_check, name: str, min_confidence: float = MIN_WELL_CONFIDENCE) -> list[str]:
    """Warnings where an independent model reads a well differently or is not sure about it.

    Every single model has photos on which it is confidently wrong. A model of another family
    (hand-made features against a neural network) rarely makes the same mistake.
    """
    out = []
    for reagent, p, q in zip(REAGENTS, map(float, p_main), map(float, p_check)):
        if (p >= 0.5) != (q >= 0.5):
            out.append(f"{name} reads {reagent} as {'clumped' if q >= 0.5 else 'smooth'}.")
        elif max(q, 1 - q) < min_confidence:
            out.append(f"{name} is only {max(q, 1 - q):.0%} certain about {reagent}.")
    return out


def decide(p_clumped, min_confidence: float = MIN_WELL_CONFIDENCE, warnings=()) -> Decision:
    """Combine three clumping probabilities into one blood group.

    The result is uncertain when a well is below `min_confidence`, or when the image check
    passed `warnings` (for example a yellow reagent where Anti-D is expected).
    """
    p = [float(v) for v in p_clumped]
    if len(p) != 3 or any(not 0.0 <= v <= 1.0 for v in p):
        raise ValueError("Expected three probabilities in [0, 1].")
    states = [int(v >= 0.5) for v in p]
    conf = [max(v, 1 - v) for v in p]
    reasons = [f"{r} is only {c:.0%} certain, below {min_confidence:.0%}." for r, c in zip(REAGENTS, conf) if c < min_confidence]
    reasons += list(warnings)
    return Decision(states_to_group(*states), states, conf, conf[0] * conf[1] * conf[2], bool(reasons), reasons)
