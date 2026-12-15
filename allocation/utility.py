from dataclasses import dataclass
from math import isclose, isfinite
from .clarification import expected_value
from .optimizer import ordered_units
from .planner import strategies
from .signposting import skip_cost


@dataclass(frozen=True)
class Plan:
    mode: str
    segments: tuple
    utility: float


@dataclass(frozen=True)
class ReadingModel:
    alpha: float = .55
    gamma: float = .90
    cost: float = .15
    prose_skip: float = .13
    structured_skip: float = .04
    signpost_gain: float = .07
    tau: float = .20
    rho: float = .25
    turn_discount: float = .85
    capacity: int = 6

    def __post_init__(self):
        if not (0 < self.alpha < 1 and 0 < self.gamma <= 1
                and 0 <= self.prose_skip <= self.cost
                and 0 <= self.structured_skip <= self.cost
                and 0 <= self.rho <= 1 and 0 <= self.turn_discount <= 1
                and self.tau >= 0 and self.capacity > 0):
            raise ValueError("Invalid reading parameters")

    def marginal(self, probability, depth, mode):
        skip = skip_cost(self, mode)
        gain = (1 - self.alpha) ** depth if depth < self.capacity else 0
        return probability * (gain - self.cost) - (1 - probability) * skip

    def clarification(self):
        return expected_value(self)

    def utility(self, pi, mode, segments):
        if not pi or any(p < 0 or not isfinite(p) for p in pi) or not isclose(sum(pi), 1):
            raise ValueError("Expected an intent distribution")
        if mode == "clarify":
            if segments:
                raise ValueError("Clarification is a separate turn")
            return self.clarification()
        if mode not in ("focus", "prose", "structured"):
            raise ValueError(mode)
        signed = mode != "focus"
        total = self.signpost_gain if signed else 0.
        counts = [0] * len(pi)
        for t, i in enumerate(segments, start=int(signed)):
            if i is None:
                value = -self.cost
            else:
                if not 0 <= i < len(pi):
                    raise ValueError(i)
                value = self.marginal(pi[i], counts[i], mode)
                counts[i] += 1
            total += self.gamma ** t * value
        return total

    def allocate(self, pi, mode):
        order = ordered_units(self, pi, mode)
        return Plan(mode, order, self.utility(pi, mode, order))

    def best(self, pi):
        options = strategies(self, pi)
        return max(options, key=lambda plan: plan.utility)

    def niau(self, pi, mode, segments, asker=None):
        if asker is not None:
            pi = tuple(float(i == asker) for i in range(len(pi)))
        optimal = self.best(pi).utility
        if optimal <= 0:
            raise ValueError("No positive normalization value")
        return self.utility(pi, mode, segments) / optimal
