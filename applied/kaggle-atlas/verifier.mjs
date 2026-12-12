// Pick a revision from the order history before reading the proposal.
// Clocks count whole minutes. Revisions increase within each order.
/**
 * @typedef {{order: string, revision: number, event: number, available: number,
 *            lo: number|null, hi: number|null}} Release
 * @typedef {{order: string, cutoff: number, records: Release[],
 *            proposal: {order: string, revision: number, action: string}}} Request
 * @typedef {{visible: number|null, decision: string, reason: string}} Result
 */
const minute = t => Number.isSafeInteger(t) && t >= 0;

// 1. Filter before taking the maximum. A later correction cannot rewrite history.
function decide({ order, cutoff, records, proposal }, released) {
  function reject(reason, visible = null) {
    return { visible, decision: "reject", reason };
  }

  if (typeof order !== "string" || !order.trim() || !minute(cutoff) || !Array.isArray(records)) {
    return reject("invalid request");
  }
  const eligible = records.filter(r =>
    r?.order === order && Number.isSafeInteger(r.revision) && r.revision > 0
    && minute(r.event) && r.event <= cutoff && released(r, cutoff));
  if (!eligible.length) return reject("no visible record");
  const visible = eligible.reduce((v, r) => Math.max(v, r.revision), 0);
  const latest = eligible.filter(r => r.revision === visible);
  if (latest.length !== 1) return reject("ambiguous revision");
  if (proposal?.order !== order) return reject("wrong order", visible);
  if (proposal.revision !== visible) return reject("wrong revision", visible);

  // 2. Derive the supported action from the record, never from proposed bounds.
  const { lo, hi } = latest[0];
  let action;
  if (lo === null && hi === null) {
    action = "verify";
  } else if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo > hi) {
    return reject("invalid bounds", visible);
  } else {
    action = lo > 40 ? "review" : hi <= 40 ? "no_alert" : "verify";
  }
  if (proposal.action !== action) return reject("unsupported action", visible);
  return { visible, decision: action, reason: "supported" };
}

/** @param {Request} request @returns {Result} */
export function as_of(request) {
  return decide(request, (r, cutoff) =>
    minute(r.available) && r.event <= r.available && r.available <= cutoff);
}

/** Deliberately wrong control. @param {Request} request @returns {Result} */
export function event_only(request) {
  return decide(request, () => true);
}
