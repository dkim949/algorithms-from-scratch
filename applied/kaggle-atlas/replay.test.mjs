import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";

import { cases, forecast, invalid_seen, legacy_gate } from "./r5.mjs";
import { timelines } from "./timelines.mjs";
import { as_of, event_only } from "./verifier.mjs";

test("R5 reproduces both regimes with the original continuing seed", () => {
  const { stable, reversal } = forecast();
  const rounded = scores => scores.map(x => Number(x.toFixed(3)));
  assert.deepEqual(rounded(stable), [4.180, 3.670, 1.891]);
  assert.deepEqual(rounded(reversal), [5.111, 4.325, 6.420]);
});

const order = "S1";
const release = { order, revision: 4, event: 28, available: 28, lo: 31, hi: 39 };
const proposal = { order, revision: 4, action: "no_alert" };
const request = { order, cutoff: 30, records: [release], proposal };

test("both rules match the 12 historical labels with the old single clock", () => {
  assert.equal(cases.length, 12);
  assert.equal(cases.filter(legacy_gate).length, 5);
  for (const row of cases) {
    const [id, revision, seen, lo, hi, action, accepted] = row;
    assert.equal(legacy_gate(row), accepted);
    const result = as_of({
      ...request,
      records: [{ ...release, event: seen, available: seen, lo, hi }],
      proposal: { order: id, revision, action },
    });
    assert.equal(result.decision, accepted ? action : "reject");
  }
});

test("reproduce the old coercion bug and fail closed on every clock", () => {
  for (const seen of invalid_seen) {
    assert.equal(legacy_gate([order, 4, seen, 31, 39, "no_alert"]), true);
  }
  for (const t of [...invalid_seen, "28", true, Infinity, -Infinity, -1, 28.5]) {
    assert.equal(as_of({ ...request, cutoff: t }).decision, "reject");
    for (const key of ["event", "available"]) {
      const bad = { ...release, [key]: t };
      assert.equal(as_of({ ...request, records: [bad] }).decision, "reject");
    }
  }
});

test("the 40 fixed labels cover distinct orders and five rejection groups", () => {
  const digest = createHash("sha256").update(JSON.stringify(timelines)).digest("hex");
  assert.equal(digest, "6527e3024f50811b6ba51096c3f445ebe5d99673b2b24c930b4de59205e7b6a4");
  assert.equal(new Set(timelines.map(t => t.order)).size, 40);
  const counts = {};
  for (const { group, expected, visible, ...input } of timelines) {
    counts[group] = (counts[group] ?? 0) + 1;
    const result = as_of(input);
    assert.equal(result.decision, expected, input.order);
    assert.equal(result.visible, visible, input.order);
    assert.deepEqual(as_of({ ...input, records: [...input.records].reverse() }), result);
  }
  assert.deepEqual(counts, { valid: 20, wrong_id: 4, stale: 4, future: 4, time: 4, unsupported: 4 });
});

test("event time alone fails all eight delayed corrections", () => {
  const delayed = timelines.filter(t => t.order.startsWith("delayed-"));
  assert.equal(delayed.length, 8);
  for (const t of delayed) assert.notEqual(event_only(t).decision, t.expected);
  const unsafe = timelines.filter(t => t.expected === "reject" && event_only(t).decision !== "reject");
  assert.equal(unsafe.length, 7);
  assert.equal(unsafe.filter(t => t.proposal.action === "no_alert").length, 5);
});

test("a correction becomes usable exactly at publication, even for an old event", () => {
  const correction = { ...release, revision: 5, event: 20, available: 31, lo: 45, hi: 52 };
  const earlier = { ...request, records: [release, correction] };
  const later = { ...earlier, proposal: { order, revision: 5, action: "review" } };
  assert.deepEqual(as_of(earlier), as_of(request));
  assert.equal(as_of(later).decision, "reject");
  assert.equal(as_of({ ...earlier, cutoff: 31 }).decision, "reject");
  assert.equal(as_of({ ...later, cutoff: 31 }).decision, "review");
});

test("reject tied top revisions only once both become visible", () => {
  const tied = { ...release, available: 31, lo: 42, hi: 46 };
  const input = { ...request, records: [tied, release] };
  assert.deepEqual(as_of(input), as_of(request));
  assert.deepEqual(as_of({ ...input, cutoff: 31 }),
    { decision: "reject", visible: null, reason: "ambiguous revision" });
});

test("malformed evidence cannot justify verification or a fallback to stale bounds", () => {
  for (const patch of [{ lo: null }, { hi: NaN }, { lo: 41 }, { hi: Infinity }, { lo: "31" }]) {
    const records = [release, { ...release, revision: 5, ...patch }];
    assert.equal(as_of({ ...request, records }).decision, "reject");
    const verify = { order, revision: 5, action: "verify" };
    assert.equal(as_of({ ...request, records, proposal: verify }).reason, "invalid bounds");
  }
  for (const revision of [0, -1, 1.5, "4", null, Infinity]) {
    const records = [{ ...release, revision }];
    assert.equal(as_of({ ...request, records, proposal: { ...proposal, revision } }).decision, "reject");
  }
});
