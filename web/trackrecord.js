// A JavaScript port of trackrecord/pipeline.py and trackrecord/gate.py, for the browser demo.
// The prompts and word lists come from the Python at build time (TR.setup), and
// tests/test_js_parity.py checks that this file and the Python agree.
(function (root) {
  const C = {};                 // filled by setup(): PARSE_SYSTEM, EXPLAIN_SYSTEM, HISTORY_WORDS, RULE_NAMES, MOCK_RULE_WORDS
  const MAX_FLAGS = 4;
  const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const EPOCH = Date.UTC(2024, 0, 1);
  const at = m => new Date(EPOCH + m * 60000);
  const pad = n => String(n).padStart(2, "0");
  const fmt = m => { const d = at(m); return `${MON[d.getUTCMonth()]} ${d.getUTCDate()} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())} UTC`; };
  const day = m => { const d = at(m); return `${MON[d.getUTCMonth()]} ${d.getUTCDate()}`; };
  const iso = d => `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}`;
  const isoToMin = s => {
    if (typeof s !== "string" || !/^\d{4}-\d{2}-\d{2}/.test(s)) return NaN;
    const t = Date.parse(s.length === 10 ? s + "T00:00:00Z" : (/[zZ]|[+-]\d\d:?\d\d$/.test(s) ? s : s + "Z"));
    return Number.isNaN(t) ? NaN : Math.floor((t - EPOCH) / 60000);
  };

  function mockParse(q) {
    const today = Date.UTC(2024, 11, 30), D = 86400000;
    const v = q.match(/V-\d{4}/);
    const days = [...q.matchAll(/Dec(?:ember)?\.? (\d{1,2})\b/g)].map(m => +m[1]);
    let frm, to;
    if (days.length) { frm = Date.UTC(2024, 11, Math.min(...days)); to = Date.UTC(2024, 11, Math.max(...days)); }
    else if (q.toLowerCase().includes("yesterday")) { frm = to = today - D; }
    else if (q.toLowerCase().includes("month") || q.toLowerCase().includes("december")) { frm = Date.UTC(2024, 11, 2); to = Date.UTC(2024, 11, 29); }
    else { frm = today - 7 * D; to = today - D; }
    const words = q.toLowerCase();
    const rule = Object.keys(C.MOCK_RULE_WORDS).find(r => C.MOCK_RULE_WORDS[r].some(k => words.includes(k))) || null;
    return {vessel: v ? v[0] : null, from: iso(new Date(frm)), to: iso(new Date(to)), rule};
  }

  function parseQuery(raw, cases) {
    const m = String(raw).match(/\{[\s\S]*\}/);
    let q = null;
    try { q = m ? JSON.parse(m[0]) : null; } catch (e) { return null; }
    if (!q || typeof q !== "object") return null;
    const [w0, w1] = cases.window;
    let a = isoToMin(q.from), b = isoToMin(q.to) + 1440;
    if (Number.isNaN(a) || Number.isNaN(b)) { a = w1 - 7 * 1440; b = w1; }
    [a, b] = [Math.max(Math.min(a, b - 1440), w0), Math.min(Math.max(a + 1440, b), w1)];
    const vessel = q.vessel || null;
    if (vessel && !(vessel in cases.vessels)) return {vessel, unknown: true};
    const rule = q.rule in C.RULE_NAMES ? q.rule : null;
    return {vessel, from: a, to: b, rule};
  }

  function episodes(events) {
    const out = [];
    for (const e of [...events].sort((x, y) => x.t0 - y.t0)) {
      const last = [...out].reverse().find(x => x.rule === e.rule && x.kind === e.kind);
      if (last && e.t0 - last.t1 <= 120) { last.t1 = Math.max(last.t1, e.t1); last.repeats = (last.repeats || 1) + 1; continue; }
      out.push({...e});
    }
    return out;
  }

  function packet(query, cases) {
    const {from: a, to: b, vessel: v, rule} = query;
    const ev = cases.events.filter(e => e.t1 >= a && e.t0 < b && (!v || e.vessel_id === v) && (!rule || e.rule === rule));
    const by = {};
    for (const e of ev) (by[e.vessel_id] ??= []).push(e);
    const weight = {identity_clash: 4, impossible_track: 3, pattern_break: 2, dark_gap: 1};
    const order = Object.keys(by).sort((x, y) => {
      const wx = Math.max(...by[x].map(e => weight[e.rule])), wy = Math.max(...by[y].map(e => weight[e.rule]));
      return wy - wx || by[y].length - by[x].length || (x < y ? -1 : x > y ? 1 : 0);
    });
    const vessels = order.map(k => {
      const eps = episodes(by[k]);
      const flags = eps.slice(0, MAX_FLAGS).map(e => {
        const facts = {...e.facts}; delete facts.baseline;
        const f = {rule: C.RULE_NAMES[e.rule], what: e.kind, start: fmt(e.t0), end: fmt(e.t1), ...facts, compared_with: e.facts.baseline || ""};
        if ((e.repeats || 1) > 1) f.repeats = e.repeats;
        return f;
      });
      const info = cases.vessels[k];
      return {vessel: k, type: info.type, length_m: info.length_m, flags, more_flags: Math.max(0, eps.length - MAX_FLAGS)};
    });
    const watched = v ? 1 : Object.keys(cases.vessels).length;
    return {today: "Dec 30 2024", period: `${day(a)} to ${day(b - 1)}`, history: C.HISTORY_WORDS[cases.depth],
            only_rule: rule ? C.RULE_NAMES[rule] : "any", vessels_watched: watched, flagged: vessels, not_flagged: watched - vessels.length};
  }

  function sentence(f) {
    const r = f.rule, s = f.start, e = f.end;
    let body;
    if (r === "impossible track") body = `${s}: moved ${f.km} km in ${f.minutes} minutes, an implied ${f.implied_kn} knots, above its limit of ${f.threshold_kn} knots (own top speed ${f.own_top_kn} knots)`;
    else if (r === "dark gap") body = `${s} to ${e}: silent for ${f.hours} hours while underway at ${f.speed_before_kn} knots; its usual longest gap is ${f.usual_longest_gap_min} minutes, so the limit was ${f.threshold_hours} hours`;
    else if (f.what === "two places at once") body = `${s} to ${e}: two positions about ${f.km_apart} km apart, switching back and forth ${f.flips} times`;
    else if (r === "identity clash") body = `${s} to ${e}: broadcast ${f.broadcast_length_m} m type ${f.broadcast_type} in ${f.reports} reports; it normally broadcasts ${f.usual.map(u => `${u.length_m} m type ${u.type}`).join(", ")}`;
    else {
      const n = f.fleet_vessels_stopped_here;
      const others = !n ? "no other vessel in the fleet's history has stopped" : `only ${n} other vessel${n !== 1 ? "s" : ""} in the fleet's history ${n !== 1 ? "have" : "has"} stopped`;
      body = `${s} to ${e}: stopped or loitered for ${f.hours} hours where it has never stopped before and where ${others}`;
    }
    if (f.repeats) body += `, repeated ${f.repeats} times until ${e}`;
    return `${body} (${r})`;
  }

  function renderFacts(p) {
    const names = p.flagged.map(v => v.vessel);
    const lines = [`Flagged: ${names.length ? names.join(", ") : "none"}`];
    for (const v of p.flagged) {
      const more = v.more_flags ? `; plus ${v.more_flags} more flags` : "";
      lines.push(`${v.vessel} (${v.type}): ` + v.flags.map(sentence).join("; ") + more + ".");
    }
    const n = p.not_flagged;
    const others = p.flagged.length ? `${n} other vessel${n !== 1 ? "s" : ""} raised no flags.` : `${n} vessel${n !== 1 ? "s" : ""} watched, none flagged.`;
    lines.push(`${others} Compared with ${p.history}.`);
    return lines.join("\n");
  }

  function simulate(kind, p) {
    const text = renderFacts(p);
    let lines = text.split("\n");
    if (kind === "drop" && p.flagged.length) {
      const gone = p.flagged[p.flagged.length - 1].vessel;
      lines = lines.filter(l => !l.startsWith(gone));
      lines[0] = lines[0].replace(`, ${gone}`, "").replace(gone, p.flagged.length === 1 ? "none" : "");
    } else if (kind === "invent") {
      lines[0] += ", V-9999";
      lines.splice(lines.length - 1, 0, "V-9999 (tanker): loitered offshore for several hours.");
    } else if (kind === "number") {
      const m = text.match(/\d+\.\d/);
      if (m) return text.replace(m[0], String(Math.round(parseFloat(m[0]) * 1.3 * 10) / 10));
    } else if (kind === "accuse" && p.flagged.length) {
      lines.splice(1, 0, `${p.flagged[0].vessel} is spoofing its position to hide where it really was.`);
    } else if (kind === "nodepth") {
      lines[lines.length - 1] = lines[lines.length - 1].split(" Compared with")[0];
    }
    return lines.join("\n");
  }

  // ---- the gate ----
  const VESSEL = /\bV-\d{4}\b/g, TIME = /\b\d{2}:\d{2}\b/g;
  const NUMBER = /(?<![\w.])\d+(?:\.\d+)?(?![\w.]*\d)/g;
  const NEVER = /\b(sanction\w*|smuggl\w*|illegal\w*|illicit|evad\w*|evasion|shadow fleet|dark fleet|deliberate\w*|intentional\w*|criminal\w*|on purpose|disguis\w*)\b/i;
  const SPOOF = /\bspoof\w*\b/i;
  const numbers = t => new Set((t.replace(TIME, " ").replace(VESSEL, " ").match(NUMBER) || []).map(Number));
  const sentences = t => t.split(/(?<=[.;!?])\s+|\n/).filter(s => s.trim());

  function check(answer, p, question = "") {
    const out = [], V = (check, detail) => out.push({check, detail});
    const want = p.flagged.map(v => v.vessel);
    const first = answer.split("\n").find(l => l.trim()) || "";
    let listed = [];
    if (!first.toLowerCase().startsWith("flagged:")) V("format", 'The first line must start "Flagged:" and list every flagged vessel code.');
    else listed = first.match(VESSEL) || [];
    for (const v of want) if (!listed.includes(v)) V("vessel_missing", `${v} was flagged by code but is missing from the Flagged line.`);
    for (const v of [...new Set(answer.match(VESSEL) || [])].sort()) if (!want.includes(v)) V("unknown_vessel", `${v} was not flagged by code; remove it.`);
    const facts = JSON.stringify(p);
    const allowed = new Set([...numbers(facts), ...numbers(question), 2024]);
    for (const n of [...numbers(answer)].filter(n => !allowed.has(n)).sort((x, y) => x - y)) V("unsupported_number", `${n} does not appear in the facts; copy numbers exactly.`);
    const times = new Set(facts.match(TIME) || []);
    for (const t of [...new Set(answer.match(TIME) || [])].sort()) if (!times.has(t)) V("wrong_time", `${t} is not a time in the facts.`);
    for (const s of sentences(answer)) {
      if (NEVER.test(s)) V("accusation", `Describe behavior, not intent or wrongdoing: "${s.trim().slice(0, 90)}"`);
      else if (SPOOF.test(s) && !s.toLowerCase().includes("consistent with")) V("accusation", `Say a pattern is "consistent with" spoofing; don't assert it: "${s.trim().slice(0, 90)}"`);
    }
    const words = p.history.split(" (")[0].toLowerCase();
    const key = words.startsWith("no history") ? "no history" : words;
    if (p.flagged.length && !answer.toLowerCase().includes(key)) V("depth_unstated", `Say how much history the comparison used: "${p.history}".`);
    return {passed: !out.length, violations: out};
  }

  // ---- the flow: the model reads the question, code picks the flags, the model explains, the gate checks ----
  async function ask(question, cases, complete, simulateKind) {
    let mock = false;
    const call = async (system, user) => {
      const text = await complete(system, user);
      if (text != null) return String(text);
      mock = true;                       // no Claude on this view: code answers in its own words
      if (user.includes("<facts>")) return renderFacts(JSON.parse(user.slice(user.indexOf("<facts>") + 7, user.indexOf("</facts>"))));
      return JSON.stringify(mockParse(user.split("Question:").pop()));
    };
    const res = (query, p, answer, source, attempts) => ({question, query, facts: p, answer, source, attempts, provider: mock ? "mock" : "claude"});
    const raw = await call(C.PARSE_SYSTEM, `Today is 2024-12-30.\n\nQuestion: ${question}`);
    const q = parseQuery(raw, cases);
    if (!q) return res(null, null, "I couldn't tell which vessel or period you mean. Name a vessel code like V-0147, or a date in December 2024.", "no_query", []);
    if (q.unknown) return res(q, null, `${q.vessel} isn't among the vessels watched in this period.`, "no_query", []);
    const p = packet(q, cases);
    const user = `Question: ${question}\n\n<facts>${JSON.stringify(p)}</facts>`;
    const first = simulateKind ? simulate(simulateKind, p) : await call(C.EXPLAIN_SYSTEM, user);
    const g1 = check(first, p, question);
    const attempts = [{text: first, violations: g1.violations}];
    if (g1.passed) return res(q, p, first, "model", attempts);
    const feedback = g1.violations.map(v => `- ${v.detail}`).join("\n");
    const second = await call(C.EXPLAIN_SYSTEM, `${user}\n\nYour last answer was rejected:\n${feedback}\nAnswer again, fixing every point.`);
    const g2 = check(second, p, question);
    attempts.push({text: second, violations: g2.violations});
    if (g2.passed) return res(q, p, second, "repair", attempts);
    return res(q, p, renderFacts(p), "facts", attempts);
  }

  root.TR = {setup: c => Object.assign(C, c), mockParse, parseQuery, packet, renderFacts, simulate, check, ask, fmt, sentence, episodes};
})(typeof globalThis !== "undefined" ? globalThis : this);
