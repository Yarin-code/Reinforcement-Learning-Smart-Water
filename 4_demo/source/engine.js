/* SmartWater Israel: the simulator, the six rules and the learned agents in plain JavaScript (no dependencies).
 *
 * Same rules and numbers as 3_code/smartwater (Python). `node test_engine.js` checks it against recorded months.
 * Browser: window.SmartWater. Node: require('./engine.js').
 *
 *   const SW = window.SmartWater;
 *   const agents = SW.loadAgents(AGENTS_JSON);
 *   const month = SW.newMonth('drought', 7);                    // or a recorded month from months.json
 *   const run = SW.play(month, SW.policy('final', agents));     // 30 days with every value of every day
 */
(function (root, factory) { if (typeof module === 'object' && module.exports) module.exports = factory(); else root.SmartWater = factory(); })(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const DAYS = 30, CAPACITY = 1200, START_STORAGE = 500, GAMMA = 0.97;
  const WEATHER = ['cool', 'normal', 'hot'];
  const TRANSITION = [[0.70, 0.25, 0.05], [0.15, 0.70, 0.15], [0.05, 0.25, 0.70]];
  const INFLOW = [[550, 700], [430, 600], [250, 420]], RAIN = [0.08, 0.02, 0.00], EVAPORATION = [0.06, 0.10, 0.17];
  const ESSENTIAL = [120, 100], TOWN_BASE = [180, 160], TOWN_WEATHER = [[-10, -10], [0, 0], [30, 20]], NOISE = [-10, 10];
  const START_SOIL = [0.55, 0.40], START_HEALTH = [0.85, 0.85];
  const RELEASE = [0.35, 0.65, 1.00];
  const PRIORITY = [{ id: 'balanced', w: [1, 1, 1, 1] }, { id: 'urban_priority', w: [4, 4, 1, 1] }, { id: 'agriculture_priority', w: [1, 1, 3, 3] },
    { id: 'farm_A_priority', w: [1, 1, 4, 1] }, { id: 'farm_B_priority', w: [1, 1, 1, 4] }];   // weights: town A, town B, farm A, farm B
  const SCENARIOS = { normal: {}, drought: { inflow: -120 }, heatwave: { hot: true }, urban_demand_spike: { demand: 60 } };
  const OPTIONAL_MAX = 310;                                                                   // normaliser of the optional demand
  const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  const round9 = (x) => Math.round(x * 1e9) / 1e9;

  // ---------------------------------------------------------------- months
  function random(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  /** A new month with the project's distributions. The seeds are not those of the Python code: only recorded months are identical to it. */
  function newMonth(scenario, seed) {
    const u = random(seed), sc = SCENARIOS[scenario], int = (x, lo, hi) => lo + Math.min(Math.floor(x * (hi - lo + 1)), hi - lo);
    const m = { scenario: scenario, month: seed, weather: [], inflow: [], noise: [] };
    for (let t = 0; t < DAYS; t++) {
      const a = [u(), u(), u(), u()]; let w = 1;
      if (sc.hot) w = 2; else if (t > 0) { const row = TRANSITION[m.weather[t - 1]]; w = a[0] < row[0] ? 0 : a[0] < row[0] + row[1] ? 1 : 2; }
      m.weather.push(w); m.inflow.push(Math.max(0, int(a[1], INFLOW[w][0], INFLOW[w][1]) + (sc.inflow || 0)));
      m.noise.push([int(a[2], NOISE[0], NOISE[1]), int(a[3], NOISE[0], NOISE[1])]);
    }
    return m;
  }

  // ---------------------------------------------------------------- one day
  function start() { return { day: 0, storage: START_STORAGE, soil: START_SOIL.slice(), health: START_HEALTH.slice() }; }
  /** Everything known on the morning of state.day, before the decision. */
  function observe(month, state) {
    const t = state.day, w = month.weather[t], raw = state.storage + month.inflow[t], available = Math.min(CAPACITY, raw), extra = SCENARIOS[month.scenario].demand || 0;
    const optional = [0, 1].map((i) => Math.max(0, TOWN_BASE[i] + TOWN_WEATHER[w][i] + month.noise[t][i] + extra - ESSENTIAL[i]));
    const farm = state.soil.map((s) => clip(Math.ceil(round9(700 * (0.75 - s - RAIN[w] + EVAPORATION[w]))), 0, 700));
    return { day: t, weather: w, inflow: month.inflow[t], storageBefore: state.storage, available: available, spill: raw - available, essential: ESSENTIAL.slice(), optional: optional,
      farmDemand: farm, soil: state.soil.slice(), health: state.health.slice() };
  }
  /** Splits the budget in proportion to weight x unmet demand; what one user cannot take is offered to the others. */
  function share(demand, weight, budget) {
    const got = demand.map(() => 0); let left = Math.min(Math.max(0, budget), demand.reduce((a, b) => a + b, 0));
    for (let pass = 0; pass < 50 && left > 1e-8; pass++) {
      const score = demand.map((d, i) => (d - got[i] > 1e-8 ? weight[i] * (d - got[i]) : 0)), total = score.reduce((a, b) => a + b, 0); if (total <= 0) break;
      let given = 0; const unmet = demand.map((d, i) => d - got[i]);
      score.forEach((s, i) => { if (s > 0) { const x = Math.min(left * s / total, unmet[i]); got[i] += x; given += x; } }); left -= given;
    }
    return got.map((a, i) => Math.min(Math.max(a, 0), demand[i]));
  }
  /** Result of one action (0..14 = 5 * release index + priority index). Changes nothing. */
  function simulateDay(obs, action) {
    const f = RELEASE[Math.floor(action / 5)], weight = PRIORITY[action % 5].w, need = 220, enough = obs.available >= need;
    const essential = enough ? obs.essential.slice() : obs.essential.map((e) => e * obs.available / need), left = enough ? obs.available - need : 0;
    const demand = obs.optional.concat(obs.farmDemand), got = share(demand, weight, Math.min(f * left, demand.reduce((a, b) => a + b, 0)));
    const released = got.reduce((a, b) => a + b, 0), storage = Math.max(0, obs.available - essential[0] - essential[1] - released), w = obs.weather;
    const soil = [], stress = [], health = [];
    for (let i = 0; i < 2; i++) {
      const m = clip(obs.soil[i] + got[2 + i] / 700 + RAIN[w] - EVAPORATION[w], 0, 1), c = clip((0.40 - m) / 0.40, 0, 1), o = clip((m - 0.90) / 0.10, 0, 1);
      soil.push(m); stress.push(c); health.push(clip(obs.health[i] + 0.01 - 0.06 * c - 0.02 * o, 0, 1));
    }
    const missing = Math.max(0, need - essential[0] - essential[1]), optional = obs.optional[0] + obs.optional[1], unmet = Math.max(0, optional - got[0] - got[1]);
    const parts = { households: -8 * missing / need, towns: -1.5 * unmet / Math.max(1, optional), stress: -2 * (stress[0] + stress[1]) / 2, release: -0.05 * released / 800, spill: -0.10 * obs.spill / 1200,
      bonus: obs.day === DAYS - 1 ? 4 * (health[0] + health[1]) / 2 + 0.5 * storage / 1200 : 0 };
    return { action: action, release: f, priority: PRIORITY[action % 5].id, essential: essential, optional: [got[0], got[1]], irrigation: [got[2], got[3]], released: released, storage: storage,
      soil: soil, stress: stress, health: health, householdShortfall: missing, rewardParts: parts, reward: Object.values(parts).reduce((a, b) => a + b, 0) };
  }
  function next(state, result) { return { day: state.day + 1, storage: result.storage, soil: result.soil, health: result.health }; }

  // ---------------------------------------------------------------- rules
  const first = (values, tol) => { const best = Math.max.apply(null, values); return values.findIndex((v) => v >= best - tol); };
  const RULES = { balanced_full: () => 10, balanced_conservative: () => 5, urban_full: () => 11, random_policy: () => Math.floor(Math.random() * 15),
    heuristic_rule: (o) => 5 * (o.weather === 2 && o.available < 350 ? 1 : 2) + (Math.min(o.soil[0], o.soil[1]) < 0.40 ? 2 : 0),
    myopic_greedy: (o) => first(Array.from({ length: 15 }, (_, a) => simulateDay(o, a).reward), 1e-12) };

  // ---------------------------------------------------------------- learned agents
  function bytes(b64) { if (typeof atob !== 'function') return new Uint8Array(Buffer.from(b64, 'base64')); const s = atob(b64), a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return a; }
  const INPUT = { available: (o) => o.available / CAPACITY, soil_A: (o) => o.soil[0], soil_B: (o) => o.soil[1], health_A: (o) => o.health[0], health_B: (o) => o.health[1], day: (o) => o.day / (DAYS - 1),
    optional_pressure: (o) => (o.optional[0] + o.optional[1]) / OPTIONAL_MAX };
  const ODD = [1, 3, 5, 7];
  /** Active tiles of a morning: one per grid, 8 shifted grids per group, separate for every weather. */
  function activeTiles(groups, obs) {
    const out = []; let offset = 0;
    for (const g of groups) {
      const u = g.inputs.map((n) => clip(INPUT[n](obs), 0, 1)), tiles = g.bins.reduce((p, b) => p * (b + 1), 1), grid = 3 * tiles;
      for (let t = 0; t < 8; t++) { let k = 0; g.bins.forEach((b, j) => { k = k * (b + 1) + Math.floor(round9(b * u[j] + ((t * ODD[j]) % 8) / 8)); }); out.push(offset + t * grid + obs.weather * tiles + k); }
      offset += 8 * grid;
    }
    return out;
  }
  const level = (x, limits) => limits.filter((l) => round9(x) >= l).length;
  /** Row of the table: 3 water, 3 + 3 soil, 2 + 2 health, 3 weather, 4 parts of the month, 2 optional demand. */
  function tableState(o) {
    const v = [level(o.available, [350, 750]), level(o.soil[0], [0.40, 0.75]), level(o.soil[1], [0.40, 0.75]), level(o.health[0], [0.60]), level(o.health[1], [0.60]), o.weather, level(o.day, [10, 20, 27]), level(o.optional[0] + o.optional[1], [120])];
    return [3, 3, 3, 2, 2, 3, 4, 2].reduce((k, n, i) => k * n + v[i], 0);
  }
  function loadAgent(a) {
    if (a.kind === 'table') { const q = new Float32Array(bytes(a.q).buffer); return { label: a.label, q: (o) => { const s = tableState(o); return Array.from(q.subarray(15 * s, 15 * s + 15)); } }; }
    const used = new Uint32Array(bytes(a.features).buffer), w = new Float32Array(bytes(a.weights).buffer), column = new Int32Array(a.n_features).fill(-1); used.forEach((f, k) => { column[f] = k; });
    return { label: a.label, tiles: (o) => activeTiles(a.groups, o),
      q: (o) => { const c = activeTiles(a.groups, o).map((f) => column[f]).filter((k) => k >= 0); return Array.from({ length: 15 }, (_, i) => c.reduce((s, k) => s + w[i * used.length + k], 0)); } };
  }
  function loadAgents(json) { const f = {}; for (const sc in json.final) f[sc] = loadAgent(json.final[sc]); return { table: loadAgent(json.table), study3: loadAgent(json.study3), final: f }; }
  /** id: 'final', 'study3', 'table' or a rule. The final agent of the month's own scenario is used, unless another one is named. */
  function policy(id, agents, finalScenario) {
    if (RULES[id]) return { id: id, act: (o) => RULES[id](o), q: () => null };
    const pick = (month) => (id === 'final' ? agents.final[finalScenario || month.scenario] : agents[id]);
    return { id: id, act: (o, month) => first(pick(month).q(o), 0), q: (o, month) => pick(month).q(o) };
  }

  // ---------------------------------------------------------------- a whole month
  /** Plays a month. `actions` (optional) replays recorded decisions. Returns every day with its observation, result and score so far. */
  function play(month, pol, actions) {
    const days = []; let state = start(), total = 0, missing = 0;
    for (let t = 0; t < DAYS; t++) {
      const obs = observe(month, state), q = pol && pol.q ? pol.q(obs, month) : null, a = actions ? actions[t] : pol.act(obs, month), r = simulateDay(obs, a);
      total += Math.pow(GAMMA, t) * r.reward; missing += r.householdShortfall; days.push({ obs: obs, q: q, result: r, scoreSoFar: total, shortfallSoFar: missing }); state = next(state, r);
    }
    return { days: days, score: total, householdShortfall: missing, cropHealth: (state.health[0] + state.health[1]) / 2 };
  }
  return { DAYS: DAYS, CAPACITY: CAPACITY, GAMMA: GAMMA, HOUSEHOLDS: 220, WEATHER: WEATHER, RELEASE: RELEASE, PRIORITY: PRIORITY, SCENARIOS: SCENARIOS, RULES: Object.keys(RULES),
    newMonth: newMonth, start: start, observe: observe, simulateDay: simulateDay, next: next, activeTiles: activeTiles, tableState: tableState, loadAgents: loadAgents, policy: policy, play: play };
});
