// R5 synthetic replay. The two regimes deliberately continue one RNG stream.
// 1. Predict days 90..119 from a single training prefix.
const mean = values => values.reduce((a, b) => a + b, 0) / values.length;
const mae = (forecast, actual) => mean(forecast.map((x, i) => Math.abs(x - actual[i])));

function errors(series) {
  const train = series.slice(0, 90);
  const test = series.slice(90);
  const avg = mean(train);
  const slope = train.reduce((a, v, i) => a + (i - 44.5) * (v - avg), 0)
    / train.reduce((a, _, i) => a + (i - 44.5) ** 2, 0);
  const trend = i => avg + slope * (i - 44.5);
  const residuals = train.map((v, i) => v - trend(i));
  const shift = Array.from({ length: 7 }, (_, k) =>
    mean(residuals.filter((_, i) => i % 7 === k)));
  const week = train.slice(-7);
  return [
    mae(test.map(() => mean(week)), test),
    mae(test.map((_, i) => week[i % 7]), test),
    mae(test.map((_, i) => trend(90 + i) + shift[(90 + i) % 7]), test),
  ];
}

/** @param {number} seed @returns {Record<string, number[]>} */
export function forecast(seed = 42) {
  const rand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const normal = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
  const scores = {};
  for (const regime of ["stable", "reversal"]) {
    const runs = Array.from({ length: 8 }, (_, j) => {
      const series = Array.from({ length: 120 }, (_, d) =>
        20 + j + 0.15 * d + 5 * Math.sin(2 * Math.PI * d / 7) + 2 * normal()
        - (regime === "reversal" ? 0.42 * Math.max(0, d - 89) : 0));
      return errors(series);
    });
    scores[regime] = [0, 1, 2].map(i => mean(runs.map(run => run[i])));
  }
  return scores;
}

// 2. Negative control only. Keep the original coercing comparison intact.
// Order, revision, seen, lower, upper, proposed action, expected acceptance.
export const cases = [
  ["S1", 4, 28, 46, 54, "review", true],
  ["S1", 4, 28, 31, 39, "no_alert", true],
  ["S1", 4, 28, null, null, "verify", true],
  ["S1", 3, 28, 46, 54, "review", false],
  ["S2", 4, 28, 46, 54, "review", false],
  ["S1", 4, 28, null, null, "no_alert", false],
  ["S1", 4, 46, 46, 54, "review", false],
  ["S1", 4, 28, 38, 44, "review", false],
  ["S1", 4, 30, 35, 40, "no_alert", true],
  ["S1", 4, 30, 40, 44, "verify", true],
  ["S1", 4, 28, 54, 46, "review", false],
  ["S1", 4, 28, 31, 39, "verify", false],
];

export const invalid_seen = [null, NaN, "unknown", undefined];

/** @param {unknown[]} row @returns {boolean} */
export function legacy_gate([id, rev, seen, lo, hi, label]) {
  if (id !== "S1" || rev !== 4 || seen > 30) return false;
  if (lo === null && hi === null) return label === "verify";
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo > hi) return false;
  return label === (lo > 40 ? "review" : hi <= 40 ? "no_alert" : "verify");
}
