// Turns Emily's own notes into words: when she last woke, what woke her, what she did, how it went.
// She writes one line per wake-up: EMILY/emily-agent/wakeups.go. Change the fields in both places together.
export const NOTES = "https://raw.githubusercontent.com/emilyspringerton/EMILY/main/emily-memory/heartbeat/wakeups.json";

const DAY = 864e5, EVERY = 3;                               // she should wake every 3 hours
const why = { timer: "her timer went off", push: "something was pushed", hand: "somebody started her by hand" };
const sentence = s => { s = String(s ?? "").replace(/`/g, "").trim(); return s && s[0].toUpperCase() + s.slice(1) + (/[.!?…]$/.test(s) ? "" : "."); };

const own = did => String(did).split(". ").filter(Boolean).map(d => `I ${d[0].toLowerCase()}${d.slice(1)}.`).join(" ");   // "Used ..." -> "I used ..."

export function ago(then, now) {
  const m = Math.max(0, Math.round((now - then) / 6e4)), h = Math.round(m / 60), d = Math.round(h / 24);
  if (m < 1) return "just now";
  const say = (n, unit) => `${n} ${unit}${n === 1 ? "" : "s"} ago`;
  return m < 60 ? say(m, "minute") : h < 36 ? say(h, "hour") : say(d, "day");
}

// file: the parsed wakeups.json. Returns null when there is nothing to tell.
export function tell(file, now = Date.now()) {
  const all = (file?.wake_ups ?? []).filter(w => !Number.isNaN(Date.parse(w?.at))), w = all[0];
  if (!w) return null;
  const at = Date.parse(w.at), first = Date.parse(all.at(-1).at), full = now - first >= DAY;
  const timed = all.filter(x => x.by === "timer" && now - Date.parse(x.at) < DAY).length;
  const times = timed === 1 ? "once" : timed === 0 ? "0 times" : `${timed} times`;
  const reason = why[w.by] ?? why.hand, asking = sentence(String(w.asking ?? "").replace(/^[A-Z][A-Z0-9-]*: /, "").replace(/\s*session: \S+/g, ""));
  const quiet = /^still waiting/i.test(w.did ?? "");
  const did = !w.ok ? "She got up, but something broke." : quiet ? `Nothing new. ${sentence(w.did)}` : sentence(w.did), went = w.ok ? "Fine." : `Badly. ${sentence(w.did)}`;
  return {
    at, ok: w.ok, did, went, asking, question: w.question || 0,
    woke: `${sentence(ago(at, now)).slice(0, -1)}, because ${reason}.`,
    timer: full ? `Woke her ${times} in the last 24 hours. It should be about ${24 / EVERY}.`
                : `Woke her ${times} so far. She started counting ${ago(first, now)}, and it should be every ${EVERY} hours.`,
    run: /^https:\/\/github\.com\/emilyspringerton\/[\w.-]+\/actions\/runs\/\d+$/.test(w.run ?? "") ? w.run : "",
    herself: [`I last woke up ${ago(at, now)}, because ${reason.replace("her timer", "my timer").replace("started her", "started me")}.`,
      !w.ok ? `It went badly. ${sentence(w.did)}` : quiet ? `It went fine, but there was nothing new: I’m ${w.did}.` : `It went fine. ${own(w.did)}`,
      asking && `The question I have open is about this: “${asking}”`].filter(Boolean).join(" "),
    earlier: all.slice(1, 9).map(x => ({ at: Date.parse(x.at), ago: ago(Date.parse(x.at), now), by: { timer: "timer", push: "a push" }[x.by] ?? "by hand", did: x.ok ? sentence(x.did) : `Failed. ${sentence(x.did)}` })),
  };
}

export async function read(now = Date.now()) {              // GitHub may serve a copy up to 5 minutes old
  const r = await fetch(`${NOTES}?t=${Math.floor(now / 6e4)}`, { cache: "no-store", credentials: "omit", referrerPolicy: "no-referrer", signal: AbortSignal.timeout?.(10000) });
  if (!r.ok) throw new Error(`Her notes answered ${r.status}.`);
  return tell(await r.json(), now);
}
