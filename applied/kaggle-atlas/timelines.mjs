// One proposal per synthetic order. The last two arguments are hand-written
// labels: the permitted response to that proposal and the visible revision.
// Times are minutes. The promise is 40. An optional final order overrides
// the request identity on a record or proposal.
function timeline(order, group, cutoff, rows, offer, expected, visible) {
  const records = rows.map(([revision, event, available, lo, hi, id = order]) => ({
    order: id, revision, event, available, lo, hi,
  }));
  const [revision, action, id = order] = offer;
  const proposal = { order: id, revision, action };
  return { order, cutoff, records, proposal, expected, visible, group };
}

export const timelines = [
  // 1. Single releases, exact boundaries, and missing evidence.
  timeline("A01", "valid", 20, [[1, 10, 12, 31, 39]], [1, "no_alert"], "no_alert", 1),
  timeline("A02", "valid", 24, [[2, 18, 19, 41, 52]], [2, "review"], "review", 2),
  timeline("A03", "valid", 15, [[1, 12, 14, 35, 44]], [1, "verify"], "verify", 1),
  timeline("A04", "valid", 30, [[3, 25, 30, 35, 40]], [3, "no_alert"], "no_alert", 3),
  timeline("A05", "valid", 27, [[1, 27, 27, 40, 42]], [1, "verify"], "verify", 1),
  timeline("A06", "valid", 12, [[4, 9, 10, 40, 40]], [4, "no_alert"], "no_alert", 4),
  timeline("A07", "valid", 22, [[1, 11, 12, null, null]], [1, "verify"], "verify", 1),
  timeline("A08", "valid", 18, [[2, 0, 0, 41, 41]], [2, "review"], "review", 2),

  // 2. Input order, release order, and revision number can disagree.
  timeline("A09", "valid", 20, [[1, 4, 5, 15, 18], [2, 9, 11, 45, 50]],
    [2, "review"], "review", 2),
  timeline("A10", "valid", 30, [[6, 25, 26, 21, 33], [5, 14, 15, 44, 49]],
    [6, "no_alert"], "no_alert", 6),
  timeline("A11", "valid", 28, [[1, 8, 24, 21, 26], [3, 10, 16, 44, 46]],
    [3, "review"], "review", 3),
  timeline("A12", "valid", 19, [[2, 8, 10, 31, 35], [3, 11, 19, null, null]],
    [3, "verify"], "verify", 3),
  timeline("A13", "valid", 21, [[7, 9, 21, 42, 44, "X13"], [1, 5, 8, 29, 34]],
    [1, "no_alert"], "no_alert", 1),
  timeline("A14", "valid", 32, [[4, 24, 30, 42, 46], [4, 26, 30, 31, 36, "X14"]],
    [4, "review"], "review", 4),
  timeline("A15", "valid", 25, [[8, 14, 19, 37, 45], [7, 12, 19, 25, 32]],
    [8, "verify"], "verify", 8),
  timeline("A16", "valid", 26, [[1, 2, 4, 32, 38], [2, 5, 6, 39, 43], [3, 12, 26, 45, 48]],
    [3, "review"], "review", 3),

  // 3. A different order can even supply plausible evidence.
  timeline("B01", "wrong_id", 25, [[1, 5, 6, 14, 27]], [1, "no_alert", "X01"], "reject", 1),
  timeline("B02", "wrong_id", 21, [[2, 11, 13, 43, 46], [2, 9, 10, 43, 46, "X02"]],
    [2, "review", "X02"], "reject", 2),
  timeline("B03", "wrong_id", 23, [[3, 8, 8, 30, 31, "X03"]],
    [3, "no_alert", "X03"], "reject", null),
  timeline("B04", "wrong_id", 18, [[4, 9, 11, 37, 42], [5, 10, 11, null, null, "X04"]],
    [5, "verify", "X04"], "reject", 4),

  // 4. Even an unchanged action cannot justify a stale citation.
  timeline("C01", "stale", 30, [[2, 11, 11, 33, 37], [3, 23, 30, 42, 49]],
    [2, "no_alert"], "reject", 3),
  timeline("C02", "stale", 27, [[6, 18, 20, 43, 44], [5, 12, 15, 47, 52]],
    [5, "review"], "reject", 6),
  timeline("C03", "stale", 29, [[1, 8, 13, null, null], [4, 16, 17, 26, 35]],
    [1, "verify"], "reject", 4),
  timeline("C04", "stale", 22, [[1, 6, 10, 42, 45], [2, 9, 11, 24, 32], [3, 11, 14, 37, 48]],
    [2, "no_alert"], "reject", 3),

  // 5. Bad clocks and unsupported certainty.
  timeline("D01", "time", 30, [[4, 28, null, 31, 39]], [4, "no_alert"], "reject", null),
  timeline("D02", "time", 20, [[1, "9", 10, 43, 46]], [1, "review"], "reject", null),
  timeline("D03", "time", 26, [[2, 19, 17, 27, 32]], [2, "no_alert"], "reject", null),
  timeline("D04", "time", 24, [[3, 9, "unknown", 38, 42]], [3, "verify"], "reject", null),
  timeline("E01", "unsupported", 23, [[1, 12, 17, null, null]], [1, "no_alert"], "reject", 1),
  timeline("E02", "unsupported", 19, [[4, 5, 8, 40, 46]], [4, "review"], "reject", 4),
  timeline("E03", "unsupported", 28, [[2, 17, 26, 38, 43]], [2, "no_alert"], "reject", 2),
  timeline("E04", "unsupported", 25, [[5, 9, 13, 31, 40]], [5, "review"], "reject", 5),

  // 6. Delayed corrections. Earlier releases stand until the update arrives.
  timeline("delayed-01", "valid", 30, [[3, 17, 19, 43, 45], [4, 28, 31, 31, 39]],
    [3, "review"], "review", 3),
  timeline("delayed-02", "valid", 21, [[2, 15, 24, 46, 52], [1, 8, 12, 34, 39]],
    [1, "no_alert"], "no_alert", 1),
  timeline("delayed-03", "valid", 26, [[1, 6, 7, 27, 30], [2, 14, 26, 38, 43], [3, 24, 32, 33, 37]],
    [2, "verify"], "verify", 2),
  timeline("delayed-04", "valid", 24, [[6, 10, 15, 35, 40], [7, 24, 25, null, null]],
    [6, "no_alert"], "no_alert", 6),
  timeline("delayed-05", "future", 30, [[3, 15, 17, 46, 50], [4, 28, 31, 31, 39]],
    [4, "no_alert"], "reject", 3),
  timeline("delayed-06", "future", 25, [[5, 21, 32, 45, 47], [4, 13, 18, 38, 41]],
    [5, "review"], "reject", 4),
  timeline("delayed-07", "future", 22, [[1, 9, 11, 44, 51], [2, 14, 24, 28, 30], [3, 19, 26, 35, 39]],
    [3, "no_alert"], "reject", 1),
  timeline("delayed-08", "future", 27, [[1, 7, 12, 43, 44], [2, 27, 28, 29, 38]],
    [2, "no_alert"], "reject", 1),
];
