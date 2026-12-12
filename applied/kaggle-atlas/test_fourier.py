"""Regression checks for the paired Fourier negative control."""

import unittest

from fourier import FIXED, MOVED, failures, score


class FourierTest(unittest.TestCase):
    def test_paired_conditions(self) -> None:
        for p, sd, nuisance in (
            (0.92, 1, 0.92),
            (0.92, 2, 0.875),
            (0.08, 1, 0.0725),
            (0.08, 2, 0.11),
        ):
            with self.subTest(agreement=p, noise=sd):
                expected = 1.0 if sd == 1 else 0.95
                self.assertEqual(score(p, FIXED, sd), (expected, nuisance))
                self.assertEqual(score(p, MOVED, sd), (0.51, nuisance))

    def test_transfer_checks(self) -> None:
        self.assertEqual(failures(1.0, 0.51, 0.0725), ["BA < 0.70", "drop > 0.15"])
        self.assertEqual(failures(1.0, 0.85, 0.80), [])
        self.assertEqual(failures(0.85, 0.70, 0.70), ["no nuisance win"])


if __name__ == "__main__":
    unittest.main()
