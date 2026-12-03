"""Match predicted promises to hand-labelled ones and compute precision / recall / F1."""

from dataclasses import dataclass

from agents.grounding import words

# Two quotes refer to the same promise when most of the shorter one's words are in the longer.
MATCH_THRESHOLD = 0.6


def overlap(a: str, b: str) -> float:
    wa, wb = set(words(a).split()), set(words(b).split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / min(len(wa), len(wb))


def match(gold: list[str], predicted: list[str]) -> list[tuple[int, int]]:
    """Greedy one-to-one matching of quotes, best overlap first."""
    pairs = sorted(
        ((overlap(g, p), gi, pi) for gi, g in enumerate(gold) for pi, p in enumerate(predicted)),
        reverse=True,
    )
    used_g, used_p, matches = set(), set(), []
    for score, gi, pi in pairs:
        if score < MATCH_THRESHOLD:
            break
        if gi not in used_g and pi not in used_p:
            used_g.add(gi)
            used_p.add(pi)
            matches.append((gi, pi))
    return matches


@dataclass
class PRF:
    tp: int = 0
    n_pred: int = 0
    n_gold: int = 0

    @property
    def precision(self) -> float:
        return self.tp / self.n_pred if self.n_pred else 0.0

    @property
    def recall(self) -> float:
        return self.tp / self.n_gold if self.n_gold else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def add(self, tp: int, n_pred: int, n_gold: int) -> None:
        self.tp += tp
        self.n_pred += n_pred
        self.n_gold += n_gold
