// Run the historical control and the revision-aware pilot offline.
import { cases, forecast, invalid_seen, legacy_gate } from "./r5.mjs";
import { timelines } from "./timelines.mjs";
import { as_of, event_only } from "./verifier.mjs";

console.log("R5 synthetic MAE    week_mean  week_repeat  trend_residual");
for (const [regime, scores] of Object.entries(forecast())) {
  console.log(regime.padEnd(19), scores.map(v => v.toFixed(3)).join("       "));
}
const matches = cases.filter(row => legacy_gate(row) === row[6]);
const unsafe = invalid_seen.filter(t => legacy_gate(["S1", 4, t, 31, 39, "no_alert"]));
console.log(`Legacy decisions matched ${matches.length}/12, accepted ${cases.filter(legacy_gate).length}/12`);
console.log(`Legacy failure reproduced: accepted ${unsafe.length}/4 invalid timestamps`);

// One decision per order. Keep the labels outside the verifier.
for (const rule of [event_only, as_of]) {
  const results = timelines.map(({ order, cutoff, records, proposal, group, expected }) => {
    const result = rule({ order, cutoff, records, proposal });
    const unsafe = expected === "reject" && result.decision !== "reject";
    return { order, group, expected, ...result, unsafe };
  });
  const count = predicate => results.filter(predicate).length;
  const invalid = count(r => r.expected === "reject");
  const verify = count(r => r.expected === "verify");
  const unsafe = count(r => r.unsafe);
  const correct = action => count(r => r.expected === action && r.decision === action);
  const auto = correct("review") + correct("no_alert");
  console.log(`\n${rule.name} on ${results.length} synthetic orders`);
  if (process.argv.includes("--details")) console.table(results);
  console.log(`Unsafe accepts ${unsafe}/${invalid}, including`,
    count(r => r.unsafe && r.decision === "no_alert"), "no_alert and",
    count(r => r.unsafe && r.group === "future"), "future revisions");
  console.log(`Correct automation ${auto}/${results.length - invalid - verify},`,
    `correct verification ${correct("verify")}/${verify},`,
    "unnecessary reviews", count(r => r.decision === "review" && r.expected !== "review"));
  console.log("Unsafe cost at 1, 5, 20 review units each =", [1, 5, 20].map(c => c * unsafe));
  if (rule === as_of && results.some(r => r.decision !== r.expected)) process.exitCode = 1;
}
