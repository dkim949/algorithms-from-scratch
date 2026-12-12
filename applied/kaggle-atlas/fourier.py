"""Paired synthetic negative control for a fixed Fourier rule.

Predict class 1 when E(high) > E(low), with E(k) the squared magnitude of
the discrete Fourier coefficient at bin k. The signal can move while the
classifier keeps reading bins 3 and 8. This is a local fixture, separate
from the WOODS generator and protocol.
"""

from itertools import product
from math import cos, sin, tau
from random import Random

FIXED = (3, 8)
MOVED = (5, 6)
NUISANCE = (11, 15)


# 1. Repeat the same phases, class draws and Gaussian noise across conditions.
def score(
    agreement: float, tones: tuple[int, int], sigma: float, seed: int = 20261212
) -> tuple[float, float]:
    """Return fixed and nuisance balanced accuracy on 200 examples per class."""
    rng = Random(seed)
    hits = [0, 0]
    for i in range(400):
        label = i % 2
        nuisance = label if rng.random() < agreement else 1 - label
        a, b = rng.random() * tau, rng.random() * tau
        wave = [
            cos(tau * tones[label] * t / 64 + a)
            + cos(tau * NUISANCE[nuisance] * t / 64 + b)
            + rng.gauss(0, sigma)
            for t in range(64)
        ]

        def energy(k: int) -> float:
            return sum(
                sum(v * f(tau * k * t / 64) for t, v in enumerate(wave)) ** 2
                for f in (cos, sin)
            )

        for j, (low, high) in enumerate((FIXED, NUISANCE)):
            hits[j] += (energy(high) > energy(low)) == label

    # Equal class sizes make accuracy equal to the mean of the two recalls.
    return hits[0] / 400, hits[1] / 400


# 2. Compare each low-agreement condition with the same clean reference.
def failures(reference: float, fixed: float, nuisance: float) -> list[str]:
    """List failed transfer checks. Tying the nuisance rule is insufficient."""
    failed = []
    if fixed < 0.70:
        failed.append("BA < 0.70")
    if fixed < reference - 0.15:
        failed.append("drop > 0.15")
    if fixed <= nuisance:
        failed.append("no nuisance win")
    return failed


if __name__ == "__main__":
    conditions = product((0.92, 0.08), (FIXED, MOVED), (1, 2))
    scores = {condition: score(*condition) for condition in conditions}
    reference = scores[0.92, FIXED, 1][0]
    print("agreement  tones  noise  fixed BA  nuisance BA  transfer checks")
    for (p, bins, sd), (fixed, nuisance) in scores.items():
        if (p, bins, sd) == (0.92, FIXED, 1):
            result = "ID reference"
        elif p == 0.92:
            result = "control"
        else:
            failed = failures(reference, fixed, nuisance)
            result = "FAIL " + ", ".join(failed) if failed else "pass"
        print(f"{p:9.2f}  {bins}  {sd:5d}  {fixed:8.4f}  {nuisance:11.4f}  {result}")
