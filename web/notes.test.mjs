// node web/notes.test.mjs
import assert from "node:assert/strict";
import { tell, ago } from "./notes.js";
const now = Date.parse("2026-12-26T16:00:00Z"), H = 36e5;
const w = (h, by, more = {}) => ({ at: new Date(now - h * H).toISOString().replace(".000", ""), by, ok: true, did: "still waiting for an answer to question 5", ...more });

assert.equal(tell({}), null); assert.equal(tell(null), null); assert.equal(tell({ wake_ups: [{ at: "x" }] }), null);
assert.deepEqual([0, 1, 59, 60, 35 * 60, 48 * 60].map(m => ago(now - m * 6e4, now)), ["just now", "1 minute ago", "59 minutes ago", "1 hour ago", "35 hours ago", "2 days ago"]);

let t = tell({ wake_ups: [w(0.05, "push", { question: 5, asking: "WAKE-12: improves: a `number` moves", run: "https://github.com/emilyspringerton/EMILY/actions/runs/1" })] }, now);
assert.equal(t.woke, "3 minutes ago, because something was pushed."); assert.equal(t.went, "Fine.");
assert.equal(t.did, "Nothing new. Still waiting for an answer to question 5."); assert.equal(t.asking, "Improves: a number moves.");
assert.equal(t.timer, "Woke her 0 times so far. She started counting 3 minutes ago, and it should be every 3 hours.");
assert.ok(t.run); assert.equal(t.earlier.length, 0);
assert.equal(t.herself, "I last woke up 3 minutes ago, because something was pushed. It went fine, but there was nothing new: I’m still waiting for an answer to question 5. The question I have open is about this: “Improves: a number moves.”");
t = tell({ wake_ups: [w(2, "timer", { did: "Used the answer to question 4 about WAKE-11. Asked question 5 about WAKE-12" })] }, now);
assert.equal(t.herself, "I last woke up 2 hours ago, because my timer went off. It went fine. I used the answer to question 4 about WAKE-11. I asked question 5 about WAKE-12.");

t = tell({ wake_ups: [...Array(12).keys()].map(i => w(i * 3 + 1, i === 2 ? "push" : "timer")) }, now);       // 34 h of notes
assert.equal(t.timer, "Woke her 7 times in the last 24 hours. It should be about 8."); assert.equal(t.earlier.length, 8);

t = tell({ wake_ups: [w(1, "timer", { ok: false, did: "backlog: file missing", run: "javascript:alert(1)" })] }, now);
assert.equal(t.went, "Badly. Backlog: file missing."); assert.equal(t.did, "She got up, but something broke."); assert.equal(t.run, ""); assert.match(t.timer, /once/);
t = tell({ wake_ups: [w(1, "push", { asking: "HUD-OTHERS: the same HUD for QUEUE, if the founder likes it. session: claude-20261222-apocalypse-city" })] }, now);
assert.equal(t.asking, "The same HUD for QUEUE, if the founder likes it.");
console.log("ok");
