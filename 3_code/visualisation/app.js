/* SmartWater Israel — Phase 6B replay engine and interface (vanilla JavaScript, offline, no dependencies).
 *
 * Every value shown comes from the embedded replay dataset (recorded Phase 5 episodes). Nothing here simulates the
 * environment, re-runs a policy, updates a Q-table or interpolates physical data: animations are cosmetic transitions
 * between recorded daily values. Display formulas (percentages, deltas) are documented in replay_manifest.json.
 */
(function () {
  'use strict';

  // ------------------------------------------------------------------ error capture (reported by the self-test)
  const ERRORS = [];
  window.addEventListener('error', (e) => ERRORS.push('error: ' + (e.message || String(e))));
  window.addEventListener('unhandledrejection', (e) => ERRORS.push('unhandled rejection: ' + String(e.reason)));
  document.addEventListener('securitypolicyviolation', (e) => ERRORS.push('blocked by the content security policy: ' + e.blockedURI));
  const consoleError = console.error.bind(console);
  console.error = function () { ERRORS.push('console.error: ' + Array.from(arguments).map(String).join(' ')); consoleError.apply(null, arguments); };

  const T_START = performance.now();
  const NS = 'http://www.w3.org/2000/svg';
  const $ = (id) => document.getElementById(id);

  // ------------------------------------------------------------------ data
  const DATA = JSON.parse($('replay-data').textContent);
  const FIGS = JSON.parse($('figure-data').textContent || '[]');
  const C = DATA.constants;
  const FI = {};
  DATA.daily_fields.forEach((f, i) => { FI[f] = i; });
  const TOL = C.display_tolerance;
  const DAYS = C.episode_days;
  const CAP = C.capacity;
  const GAMMA = C.gamma_ref;
  const FLOW_SCALE = C.farm_demand_cap; // one fixed visual scale for every pipe (700 water units = full width)
  const POLICIES = DATA.policies;
  const POL = {};
  POLICIES.forEach((p) => { POL[p.id] = p; });
  const EPISODES = new Map();
  DATA.episodes.forEach((e) => EPISODES.set(e.key, e));
  const SCEN = {};
  DATA.scenarios.forEach((s) => { SCEN[s.id] = s; });
  const SCENARIO_LABEL = { normal: 'normal', drought: 'drought', heatwave: 'heatwave (extreme stress test)', urban_demand_spike: 'urban_demand_spike' };
  const METRIC_LABEL = {
    discounted_return_ref: 'Discounted return (γ_ref = 0.97)', undiscounted_return: 'Undiscounted return',
    final_mean_health: 'Final mean crop health', mean_daily_stress: 'Mean daily crop stress',
    essential_shortfall_volume: 'Essential shortfall (volume)', avoidable_essential_shortfall_volume: 'Avoidable essential shortfall',
    optional_urban_shortfall_volume: 'Optional urban shortfall', farm_irrigation_shortfall_volume: 'Farm irrigation shortfall',
  };

  function isRL(pid) { return POL[pid].kind === 'rl'; }
  function epKey(sc, pid, ts, seed) { return sc + '|' + pid + '|' + (isRL(pid) ? ts : '-') + '|' + seed; }
  function episode(sc, pid, ts, seed) {
    const e = EPISODES.get(epKey(sc, pid, ts, seed));
    if (!e) throw new Error('episode not in the replay dataset: ' + epKey(sc, pid, ts, seed));
    return e;
  }
  function v(ep, f, t) { return ep.daily[FI[f]][t]; }
  function col(ep, f) { return ep.daily[FI[f]]; }

  // ------------------------------------------------------------------ state (single source of truth)
  const DEFAULTS = { tab: 'overview', scenario: 'normal', policy: 'qlearning', seed: 30000, ts: 11, day: 0, speed: 1,
    playing: false, cmpPolicy: 'balanced_full', cmpTs: 11, cmpTsLinked: true, metric: 'discounted_return_ref', pairedScenario: null };
  const S = Object.assign({}, DEFAULTS);
  function leftEp() { return episode(S.scenario, S.policy, S.ts, S.seed); }
  function rightEp() { return episode(S.scenario, S.cmpPolicy, S.cmpTs, S.seed); }

  // ------------------------------------------------------------------ formatting (display only; data keep full precision)
  const MINUS = '−';
  function clean(x) { return Math.abs(x) < TOL ? 0 : x; }
  function fmt(x, d) {
    if (d === undefined) d = 1;
    if (x === null || x === undefined || typeof x !== 'number' || !isFinite(x)) return 'N/A';
    x = clean(x);
    const s = Math.abs(x).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
    return (x < 0 && /[1-9]/.test(s) ? MINUS : '') + s;
  }
  function fmtSigned(x, d) { const c = clean(x); const s = fmt(c, d); return c > 0 && /[1-9]/.test(s) ? '+' + s : s; }
  function ratio(num, den) { return (den === null || Math.abs(den) < TOL) ? null : num / den; }
  // crop health: a recorded value that is not 0 is never shown as a rounded "0.000" (heatwave health is near zero)
  function fmtH(x) {
    if (typeof x === 'number' && isFinite(x) && clean(x) !== 0 && Math.abs(x) < 0.0005) return fmt(x, 6);
    return fmt(x, 3);
  }
  function fmtSignedH(x) {
    const s = fmtH(Math.abs(x));
    if (!/[1-9]/.test(s)) return s;
    return (clean(x) > 0 ? '+' : clean(x) < 0 ? MINUS : '') + s;
  }
  function fmtPct(r) { return r === null ? 'no demand' : (clean(r) * 100).toFixed(1) + ' %'; }
  // confidence-interval bounds (Revision 1, m1): formatted from the raw value, never through clean(), so a small
  // non-zero bound is never shown as 0; decimals grow up to 6, then scientific notation. An exact 0 stays 0.
  function fmtCI(x, d) {
    d = d || 3;
    if (typeof x !== 'number' || !isFinite(x)) return 'N/A';
    if (x === 0) return (0).toFixed(d);
    for (let k = d; k <= 6; k++) {
      const s = Math.abs(x).toLocaleString('en-US', { minimumFractionDigits: k, maximumFractionDigits: k });
      if (/[1-9]/.test(s)) return (x < 0 ? MINUS : '') + s;
    }
    return (x < 0 ? MINUS : '') + Math.abs(x).toExponential(2).replace('e-', 'e' + MINUS);
  }
  // scientific disclosure (Revision 1, m2 and M2); interface text only, not part of the replay data
  const MYOPIC_NOTE = 'myopic_greedy has access to the one-step environment model. It selects the action with the best immediate reward using today\'s observation only; it has no access to future weather, inflow or demand.';
  const AVOIDABLE_NOTE = 'Avoidable essential shortfall is max(0, policy essential shortfall − essential-only counterfactual shortfall) on the same exogenous conditions, using the recorded Phase 5 diagnostic. The counterfactual allocates essential water only and releases no discretionary water. It is not a competing baseline and is not causal proof or evidence of real-world safety.';
  const AVOIDABLE_LEVEL = 'It is computed for each day and summed over the 30 days of an episode (as in Phase 5); the panels show the mean of these episode totals over the 200 test seeds.';
  function disclosure(text, attr) { return '<div class="disclosure"' + (attr ? ' ' + attr : '') + '>' + icon('i-info') + '<span>' + esc(text) + '</span></div>'; }
  function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }
  function chipClass(pid) { return pid === 'qlearning' ? 'ql' : pid === 'sarsa' ? 'sarsa' : 'base'; }
  function policyColor(pid) { return pid === 'qlearning' ? '#0D9488' : pid === 'sarsa' ? '#6366F1' : '#94A3B8'; }
  function chip(pid) { return '<span class="chip ' + chipClass(pid) + '">' + esc(POL[pid].label) + '</span>'; }
  function epIdentity(ep) { return ep.policy_kind === 'rl' ? 'training seed ' + ep.training_seed : 'rule-based baseline'; }
  function weatherIcon(w) { return w === 'hot' ? 'i-sun' : w === 'cool' ? 'i-cool' : 'i-cloud'; }
  function icon(id, cls) { return '<svg class="' + (cls || '') + '" aria-hidden="true"><use href="#' + id + '"/></svg>'; }
  const HEALTH_STOPS = [[0, [127, 29, 29]], [0.25, [180, 83, 9]], [0.5, [202, 138, 4]], [0.75, [101, 163, 13]], [1, [22, 163, 74]]];
  function healthColor(h) {
    h = Math.max(0, Math.min(1, h));
    for (let i = 1; i < HEALTH_STOPS.length; i++) {
      const [x1, c1] = HEALTH_STOPS[i];
      const [x0, c0] = HEALTH_STOPS[i - 1];
      if (h <= x1) { const u = (h - x0) / (x1 - x0); return 'rgb(' + c0.map((c, k) => Math.round(c + u * (c1[k] - c))).join(',') + ')'; }
    }
    return 'rgb(22,163,74)';
  }

  // ------------------------------------------------------------------ SVG helpers
  function el(tag, attrs, parent) {
    const n = document.createElementNS(NS, tag);
    if (attrs) for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function txt(parent, x, y, s, attrs) {
    const n = el('text', Object.assign({ x: x, y: y }, attrs || {}), parent);
    n.textContent = s;
    return n;
  }
  function useIcon(parent, id, x, y, size, color) {
    const u = el('use', { href: '#' + id, x: x, y: y, width: size, height: size }, parent);
    if (color) u.setAttribute('style', 'color:' + color);
    return u;
  }

  // ------------------------------------------------------------------ playback engine (one loop at most)
  let timer = null;
  let loops = 0; // number of scheduled ticks; never above 1
  let statusMsg = '';
  function dayMs() { return 1000 / S.speed; }
  function setAnimSpeed() {
    const ms = Math.round(Math.min(600, 0.6 * dayMs()));
    document.documentElement.style.setProperty('--anim', ms + 'ms');
  }
  function clearTimer() { if (timer !== null) { clearTimeout(timer); timer = null; } loops = 0; }
  function schedule() { clearTimer(); timer = setTimeout(tick, dayMs()); loops = 1; }
  function tick() {
    timer = null; loops = 0;
    if (!S.playing) return;
    if (S.day < DAYS - 1) S.day += 1;
    if (S.day >= DAYS - 1) { S.playing = false; statusMsg = 'end'; render(); return; }
    render();
    schedule();
  }
  function play() {
    if (S.playing) return;
    if (S.day >= DAYS - 1) { statusMsg = 'end'; renderPlaybar(); return; } // no automatic new episode
    S.playing = true; statusMsg = '';
    render();
    schedule();
  }
  function pause() { S.playing = false; clearTimer(); render(); }
  function togglePlay() { if (S.playing) pause(); else play(); }
  function stop() { S.playing = false; clearTimer(); }
  function setDay(d) { stop(); S.day = Math.max(0, Math.min(DAYS - 1, d)); statusMsg = ''; render(); }
  function restart() { setDay(0); }
  function setSpeed(s) { S.speed = s; setAnimSpeed(); if (S.playing) schedule(); renderPlaybar(); }
  function resetEpisode() { stop(); S.day = 0; statusMsg = ''; } // any change of scenario, policy or seed

  // ------------------------------------------------------------------ selectors
  function fillSelect(sel, items, value) {
    sel.innerHTML = items.map((it) => '<option value="' + esc(it.value) + '">' + esc(it.label) + '</option>').join('');
    sel.value = String(value);
  }
  function policyItems() {
    return POLICIES.map((p) => ({ value: p.id, label: p.kind === 'rl' ? p.label + ' (RL)' : p.label + ' (baseline)' }));
  }
  function initSelectors() {
    fillSelect($('sel-scenario'), DATA.scenarios.map((s) => ({ value: s.id, label: SCENARIO_LABEL[s.id] })), S.scenario);
    fillSelect($('sel-policy'), policyItems(), S.policy);
    fillSelect($('sel-seed'), DATA.evaluation_seeds.map((s) => ({ value: s, label: String(s) })), S.seed);
    fillSelect($('sel-ts'), DATA.training_seeds.map((s) => ({ value: s, label: String(s) })), S.ts);
    fillSelect($('sel-cmp-policy'), policyItems(), S.cmpPolicy);
    fillSelect($('sel-cmp-ts'), DATA.training_seeds.map((s) => ({ value: s, label: String(s) })), S.cmpTs);
    $('sel-scenario').addEventListener('change', (e) => { S.scenario = e.target.value; resetEpisode(); render(); });
    $('sel-policy').addEventListener('change', (e) => { S.policy = e.target.value; resetEpisode(); render(); });
    $('sel-seed').addEventListener('change', (e) => { S.seed = Number(e.target.value); resetEpisode(); render(); });
    $('sel-ts').addEventListener('change', (e) => {
      S.ts = Number(e.target.value);
      if (S.cmpTsLinked) S.cmpTs = S.ts;
      resetEpisode(); render();
    });
    $('sel-cmp-policy').addEventListener('change', (e) => {
      S.cmpPolicy = e.target.value;
      if (S.cmpTsLinked) S.cmpTs = S.ts;
      resetEpisode(); render();
    });
    $('sel-cmp-ts').addEventListener('change', (e) => { S.cmpTs = Number(e.target.value); S.cmpTsLinked = false; resetEpisode(); render(); });
  }
  function syncSelectors() {
    $('sel-scenario').value = S.scenario; $('sel-policy').value = S.policy; $('sel-seed').value = String(S.seed);
    $('sel-ts').value = String(S.ts); $('sel-ts').disabled = !isRL(S.policy);
    $('sel-ts').title = isRL(S.policy) ? 'Training seed of the frozen model' : 'Not applicable: baselines are not trained';
    $('sel-cmp-policy').value = S.cmpPolicy; $('sel-cmp-ts').value = String(S.cmpTs); $('sel-cmp-ts').disabled = !isRL(S.cmpPolicy);
  }

  // ------------------------------------------------------------------ tabs
  const TABS = ['overview', 'compare', 'inspector', 'research'];
  function setTab(name) {
    if (TABS.indexOf(name) < 0) return;
    S.tab = name;
    TABS.forEach((t) => {
      const on = t === name;
      $('tab-' + t).hidden = !on;
      const b = $('tabbtn-' + t);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
      b.tabIndex = on ? 0 : -1;
    });
    $('playbar').classList.toggle('is-hidden', name === 'research');
    if (name === 'research' && S.playing) pause();
    render();
  }

  // ------------------------------------------------------------------ fullscreen (with a presentation-mode fallback)
  function togglePresentation(msg) {
    document.body.classList.toggle('presentation');
    statusMsg = msg || (document.body.classList.contains('presentation') ? 'presentation' : '');
    renderPlaybar();
  }
  function toggleFullscreen() {
    const d = document;
    try {
      if (d.fullscreenElement) { d.exitFullscreen(); return; }
      const root = d.documentElement;
      if (!root.requestFullscreen || d.fullscreenEnabled === false) { togglePresentation('nofs'); return; }
      const p = root.requestFullscreen();
      if (p && p.catch) p.catch(() => togglePresentation('nofs'));
    } catch (err) { togglePresentation('nofs'); }
  }

  // ------------------------------------------------------------------ network (Overview and Comparison)
  let NET_ID = 0;
  function createNetwork(host) {
    const id = 'net' + (++NET_ID);
    const svg = el('svg', { class: 'net', viewBox: '0 0 1000 560', role: 'img', 'aria-label': 'Water distribution network' }, host);
    const defs = el('defs', {}, svg);
    defs.innerHTML =
      '<linearGradient id="' + id + '-water" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#38BDF8" stop-opacity=".95"/><stop offset="1" stop-color="#0369A1" stop-opacity=".95"/></linearGradient>' +
      '<filter id="' + id + '-glow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="2.2" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>' +
      '<pattern id="' + id + '-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="rgba(220,38,38,.18)"/><line x1="0" y1="0" x2="0" y2="6" stroke="#DC2626" stroke-width="2.2"/></pattern>' +
      '<clipPath id="' + id + '-tank"><rect x="238" y="102" width="164" height="376" rx="10"/></clipPath>' +
      '<linearGradient id="' + id + '-health" x1="0" y1="0" x2="1" y2="0">' + HEALTH_STOPS.map((s) => '<stop offset="' + s[0] + '" stop-color="rgb(' + s[1].join(',') + ')"/>').join('') + '</linearGradient>';
    const N = { svg: svg, id: id };
    // header: day and weather
    N.dayText = txt(svg, 30, 40, 'DAY 1 / 30', { 'font-size': 22, 'font-weight': 700, class: 't-num' });
    const wg = el('g', { transform: 'translate(30,58)' }, svg);
    N.wRect = el('rect', { x: 0, y: 0, width: 126, height: 28, rx: 14, fill: 'rgba(255,255,255,.04)', stroke: '#2f5476' }, wg);
    N.wIcon = useIcon(wg, 'i-cloud', 9, 5, 18, '#cbd5e1');
    N.wText = txt(wg, 33, 19, 'normal', { 'font-size': 13, 'font-weight': 600 });
    // inflow source
    const sg = el('g', {}, svg);
    el('rect', { x: 26, y: 262, width: 118, height: 148, rx: 14, class: 'node' }, sg);
    useIcon(sg, 'i-drop', 69, 274, 32, '#38BDF8');
    txt(sg, 85, 326, 'INFLOW', { 'text-anchor': 'middle', 'font-size': 12, 'letter-spacing': 1.5, class: 't-muted' });
    N.inflowText = txt(sg, 85, 352, '+0.0', { 'text-anchor': 'middle', 'font-size': 21, 'font-weight': 700, class: 't-num' });
    N.rainText = txt(sg, 85, 376, 'rain 0.02', { 'text-anchor': 'middle', 'font-size': 11, class: 't-muted' });
    N.evapText = txt(sg, 85, 392, 'evap. 0.10', { 'text-anchor': 'middle', 'font-size': 11, class: 't-muted' });
    // pipes (base, rim, flow)
    function pipe(d, baseW) {
      el('path', { d: d, class: 'pipe-rim', 'stroke-width': baseW + 5 }, svg);
      el('path', { d: d, class: 'pipe-base', 'stroke-width': baseW }, svg);
      const core = el('path', { d: d, class: 'flow-core off' }, svg);
      const flow = el('path', { d: d, class: 'flow off', filter: 'url(#' + id + '-glow)' }, svg);
      return { core: core, flow: flow };
    }
    N.inflowPipe = pipe('M144,336 H232', 20);
    N.spillPipe = pipe('M402,112 H438 Q452,112 452,98 V76', 12);
    const dest = { townA: 78, townB: 202, farmA: 346, farmB: 486 };
    N.pipes = {};
    Object.keys(dest).forEach((k) => { N.pipes[k] = pipe('M408,392 C505,392 515,' + dest[k] + ' 612,' + dest[k], 18); });
    N.pipeLabels = {};
    Object.keys(dest).forEach((k) => { N.pipeLabels[k] = txt(svg, 584, dest[k] - 16, '', { 'text-anchor': 'middle', 'font-size': 12.5, 'font-weight': 600, class: 't-num', style: 'paint-order:stroke;stroke:#091321;stroke-width:4px' }); });
    // spill indicator
    N.spillGlow = el('circle', { cx: 452, cy: 60, r: 22, fill: 'rgba(56,189,248,.18)', class: 'spill-glow', opacity: 0 }, svg);
    N.spillLabel = txt(svg, 472, 54, 'SPILL', { 'font-size': 11, 'letter-spacing': 1.5, class: 't-muted' });
    N.spillText = txt(svg, 472, 73, 'none', { 'font-size': 15, 'font-weight': 650, class: 't-num' });
    // reservoir tank
    txt(svg, 320, 86, 'RESERVOIR', { 'text-anchor': 'middle', 'font-size': 12, 'letter-spacing': 2, class: 't-muted' });
    N.tankShell = el('rect', { x: 232, y: 96, width: 176, height: 388, rx: 14, class: 'tank-shell' }, svg);
    const clip = el('g', { 'clip-path': 'url(#' + id + '-tank)' }, svg);
    N.water = el('g', { class: 'water-body' }, clip);
    el('rect', { x: 230, y: 102, width: 200, height: 380, fill: 'url(#' + id + '-water)' }, N.water);
    const waveG = el('g', { class: 'wave' }, N.water);
    let wd = 'M210,106';
    for (let x = 210; x < 560; x += 30) wd += ' Q' + (x + 7.5) + ',98 ' + (x + 15) + ',106 T' + (x + 30) + ',106';
    el('path', { d: wd + ' V120 H210 Z', fill: '#7dd3fc', opacity: 0.55 }, waveG);
    for (let i = 0; i <= 4; i++) {
      const y = 478 - i * 94;
      el('line', { x1: 232, x2: 240, y1: y, y2: y, stroke: '#3b6a95', 'stroke-width': 2 }, svg);
      txt(svg, 226, y + 4, (i * 300).toLocaleString('en-US'), { 'text-anchor': 'end', 'font-size': 10.5, class: 't-num t-dim' });
    }
    // dashed line = water available at the start of the day; its label moves with the line, inside the tank
    N.avail = el('g', { class: 'avail-line' }, svg);
    el('line', { x1: 236, x2: 404, y1: 102, y2: 102 }, N.avail);
    N.availText = txt(N.avail, 398, 96, '', { 'text-anchor': 'end', 'font-size': 11, 'font-weight': 600, class: 'avail-label' });
    // Revision 1 (m6): end-of-day storage and the capacity sit in a fixed place below the tank, so they can never
    // collide with the start-of-day label; the water fill still shows end-of-day storage, the dashed line availability
    txt(svg, 320, 503, 'STORAGE, END OF DAY', { 'text-anchor': 'middle', 'font-size': 11, 'letter-spacing': 1.2, class: 't-muted' });
    N.storeLine = txt(svg, 320, 530, '', { 'text-anchor': 'middle', class: 't-num' });
    N.storeBig = el('tspan', { 'font-size': 25, 'font-weight': 750 }, N.storeLine);
    N.storeSub = el('tspan', { 'font-size': 13, class: 't-muted', dx: 6 }, N.storeLine);
    N.storeSub.textContent = '/ ' + CAP.toLocaleString('en-US');
    N.fillText = txt(svg, 320, 550, '', { 'text-anchor': 'middle', 'font-size': 12, 'font-weight': 600, class: 't-num t-muted' });
    // health legend
    txt(svg, 30, 512, 'Crop health scale', { 'font-size': 10.5, class: 't-muted' });
    el('rect', { x: 30, y: 520, width: 150, height: 9, rx: 3, fill: 'url(#' + id + '-health)' }, svg);
    txt(svg, 30, 545, '0', { 'font-size': 10, class: 't-num t-dim' });
    txt(svg, 180, 545, '1', { 'font-size': 10, 'text-anchor': 'end', class: 't-num t-dim' });
    // towns and farms
    N.towns = {};
    [['A', 22], ['B', 146]].forEach(([x, y0]) => { N.towns[x] = townCard(svg, id, 'TOWN ' + x, 612, y0); });
    N.farms = {};
    [['A', 284], ['B', 424]].forEach(([x, y0]) => { N.farms[x] = farmCard(svg, id, 'FARM ' + x, 612, y0); });
    return N;
  }
  function bar(parent, id, x, y, w, color) {
    el('rect', { x: x, y: y, width: w, height: 10, rx: 3, class: 'bar-track' }, parent);
    const short = el('rect', { x: x, y: y, width: w, height: 10, rx: 3, fill: 'url(#' + id + '-hatch)', opacity: 0 }, parent);
    const fill = el('rect', { x: x, y: y, width: w, height: 10, rx: 3, fill: color, class: 'bar-fill', style: 'transform-box:fill-box;transform-origin:0 50%;transition:transform var(--anim) ease' }, parent);
    return { short: short, fill: fill };
  }
  function setBar(b, value, demand) {
    const r = ratio(value, demand);
    b.fill.style.transform = 'scaleX(' + (r === null ? 0 : Math.max(0, Math.min(1, r))) + ')';
    b.short.setAttribute('opacity', r !== null && clean(demand - value) > 0 ? 1 : 0);
  }
  function townCard(svg, id, title, x0, y0) {
    const g = el('g', {}, svg);
    const T = { g: g };
    T.node = el('rect', { x: x0, y: y0, width: 376, height: 112, rx: 12, class: 'node' }, g);
    useIcon(g, 'i-town', x0 + 14, y0 + 11, 24, '#94A3B8');
    txt(g, x0 + 46, y0 + 30, title, { 'font-size': 15, 'font-weight': 700, 'letter-spacing': 1 });
    T.rate = txt(g, x0 + 362, y0 + 30, '', { 'text-anchor': 'end', 'font-size': 18, 'font-weight': 700, class: 't-num' });
    txt(g, x0 + 362, y0 + 45, 'of total demand supplied', { 'text-anchor': 'end', 'font-size': 10, class: 't-dim' });
    txt(g, x0 + 14, y0 + 64, 'Essential', { 'font-size': 11.5, class: 't-muted' });
    T.ess = bar(g, id, x0 + 82, y0 + 55, 160, '#38BDF8');
    T.essText = txt(g, x0 + 362, y0 + 64, '', { 'text-anchor': 'end', 'font-size': 12, class: 't-num' });
    txt(g, x0 + 14, y0 + 82, 'Optional', { 'font-size': 11.5, class: 't-muted' });
    T.opt = bar(g, id, x0 + 82, y0 + 73, 160, '#0284C7');
    T.optText = txt(g, x0 + 362, y0 + 82, '', { 'text-anchor': 'end', 'font-size': 12, class: 't-num' });
    T.statusIcon = useIcon(g, 'i-check', x0 + 13, y0 + 90, 15, '#4ade80');
    T.status = txt(g, x0 + 33, y0 + 102, '', { 'font-size': 12, 'font-weight': 600 });
    return T;
  }
  function farmCard(svg, id, title, x0, y0) {
    const g = el('g', {}, svg);
    const F = { g: g, plants: [] };
    F.node = el('rect', { x: x0, y: y0, width: 376, height: 124, rx: 12, class: 'node' }, g);
    el('rect', { x: x0 + 10, y: y0 + 10, width: 96, height: 104, rx: 8, fill: '#1c1a14', stroke: '#3a3324' }, g);
    for (let r = 0; r < 3; r++) {
      el('line', { x1: x0 + 16, x2: x0 + 100, y1: y0 + 44 + r * 30, y2: y0 + 44 + r * 30, stroke: '#4a3f2a', 'stroke-width': 2 }, g);
      for (let c = 0; c < 4; c++) {
        const px = x0 + 22 + c * 21, py = y0 + 43 + r * 30;
        const p = el('path', { d: 'M' + px + ',' + py + ' c-1,-9 -9,-13 -10,-20 c6,0 10,6 10,13 c0,-9 5,-15 11,-16 c0,7 -6,13 -11,23 z', class: 'plant', fill: '#16A34A' }, g);
        F.plants.push(p);
      }
    }
    txt(g, x0 + 118, y0 + 27, title, { 'font-size': 15, 'font-weight': 700, 'letter-spacing': 1 });
    F.health = txt(g, x0 + 362, y0 + 27, '', { 'text-anchor': 'end', 'font-size': 18, 'font-weight': 700, class: 't-num' });
    txt(g, x0 + 362, y0 + 42, 'crop health, end of day', { 'text-anchor': 'end', 'font-size': 10, class: 't-dim' });
    txt(g, x0 + 118, y0 + 64, 'Irrigation', { 'font-size': 11.5, class: 't-muted' });
    F.irr = bar(g, id, x0 + 178, y0 + 55, 96, '#38BDF8');
    F.irrText = txt(g, x0 + 362, y0 + 64, '', { 'text-anchor': 'end', 'font-size': 12, class: 't-num' });
    txt(g, x0 + 118, y0 + 86, 'Soil', { 'font-size': 11.5, class: 't-muted' });
    el('rect', { x: x0 + 178, y: y0 + 77, width: 96, height: 10, rx: 3, class: 'bar-track' }, g);
    F.soil = el('rect', { x: x0 + 178, y: y0 + 77, width: 96, height: 10, rx: 3, fill: '#0EA5E9', style: 'transform-box:fill-box;transform-origin:0 50%;transition:transform var(--anim) ease' }, g);
    [[C.soil_stress_threshold, '#DC2626'], [C.soil_target, '#e2e8f0'], [C.overwet_threshold, '#fbbf24']].forEach(([m, c]) => {
      el('line', { x1: x0 + 178 + 96 * m, x2: x0 + 178 + 96 * m, y1: y0 + 74, y2: y0 + 90, stroke: c, 'stroke-width': 1.6 }, g);
    });
    F.soilText = txt(g, x0 + 362, y0 + 86, '', { 'text-anchor': 'end', 'font-size': 12, class: 't-num' });
    txt(g, x0 + 178, y0 + 101, 'stress < ' + C.soil_stress_threshold.toFixed(2) + ' · target ' + C.soil_target.toFixed(2) + ' · overwet > ' + C.overwet_threshold.toFixed(2), { 'font-size': 8.8, class: 't-dim' });
    F.statusIcon = useIcon(g, 'i-check', x0 + 117, y0 + 104, 14, '#4ade80');
    F.status = txt(g, x0 + 136, y0 + 116, '', { 'font-size': 12, 'font-weight': 600 });
    return F;
  }
  function setFlow(p, amount) {
    const on = amount > TOL;
    const w = on ? 2.5 + 15 * Math.min(1, amount / FLOW_SCALE) : 0;
    [p.core, p.flow].forEach((n, i) => {
      n.classList.toggle('off', !on);
      n.style.strokeWidth = (i === 0 ? w + 3 : w) + 'px';
      n.setAttribute('data-amount', String(amount));
    });
  }
  function setStatus(iconEl, textEl, kind, s) {
    const map = { ok: ['i-check', '#4ade80', '#cbd5e1'], warn: ['i-warning', '#f87171', '#f87171'], info: ['i-info', '#94A3B8', '#cbd5e1'], none: ['i-info', '#64748B', '#94A3B8'] };
    const m = map[kind];
    iconEl.setAttribute('href', '#' + m[0]); iconEl.setAttribute('style', 'color:' + m[1]);
    textEl.textContent = s; textEl.setAttribute('fill', m[2]);
    textEl.setAttribute('data-status', kind);
  }
  function updateNetwork(N, ep, t) {
    const w = v(ep, 'weather', t);
    N.dayText.textContent = 'DAY ' + (t + 1) + ' / ' + DAYS;
    N.wIcon.setAttribute('href', '#' + weatherIcon(w));
    N.wIcon.setAttribute('style', 'color:' + (w === 'hot' ? '#fbbf24' : w === 'cool' ? '#7dd3fc' : '#cbd5e1'));
    N.wText.textContent = w;
    N.inflowText.textContent = '+' + fmt(v(ep, 'inflow', t));
    N.rainText.textContent = 'rain ' + fmt(v(ep, 'rain', t), 2) + ' (config)';
    N.evapText.textContent = 'evap. ' + fmt(v(ep, 'evaporation', t), 2) + ' (config)';
    setFlow(N.inflowPipe, v(ep, 'inflow', t));
    const spill = v(ep, 'spill', t);
    setFlow(N.spillPipe, spill);
    N.spillText.textContent = clean(spill) > 0 ? fmt(spill) : 'none';
    N.spillGlow.setAttribute('opacity', clean(spill) > 0 ? 1 : 0);
    const st = v(ep, 'storage_after', t), av = v(ep, 'available', t);
    N.water.style.transform = 'translateY(' + ((1 - Math.max(0, Math.min(1, st / CAP))) * 376).toFixed(2) + 'px)';
    const availShift = (1 - Math.max(0, Math.min(1, av / CAP))) * 376;
    N.avail.style.transform = 'translateY(' + availShift.toFixed(2) + 'px)';
    N.availText.textContent = 'available, start of day ' + fmt(av);
    N.availText.setAttribute('y', availShift < 22 ? 117 : 96); // near the top: below the line, inside the tank
    N.storeBig.textContent = fmt(st);
    N.fillText.textContent = (100 * st / CAP).toFixed(1) + ' % of capacity';
    const flows = { townA: v(ep, 'town_allocation_A', t), townB: v(ep, 'town_allocation_B', t), farmA: v(ep, 'irrigation_A', t), farmB: v(ep, 'irrigation_B', t) };
    Object.keys(flows).forEach((k) => { setFlow(N.pipes[k], flows[k]); N.pipeLabels[k].textContent = clean(flows[k]) > 0 ? fmt(flows[k]) : '0'; });
    ['A', 'B'].forEach((x) => {
      const T = N.towns[x];
      const ed = v(ep, 'essential_demand_' + x, t), es = v(ep, 'essential_served_' + x, t);
      const od = v(ep, 'optional_demand_' + x, t), os = v(ep, 'optional_served_' + x, t);
      setBar(T.ess, es, ed); setBar(T.opt, os, od);
      T.essText.textContent = fmt(es) + ' / ' + fmt(ed);
      T.optText.textContent = fmt(os) + ' / ' + fmt(od);
      T.rate.textContent = fmtPct(ratio(es + os, v(ep, 'town_demand_' + x, t)));
      const eShort = v(ep, 'essential_shortfall_' + x, t), oShort = v(ep, 'optional_shortfall_' + x, t);
      T.node.classList.toggle('alert', clean(eShort) > 0);
      if (clean(eShort) > 0) setStatus(T.statusIcon, T.status, 'warn', 'Essential shortfall ' + fmt(eShort) + ' (rationed)');
      else if (clean(oShort) > 0) setStatus(T.statusIcon, T.status, 'info', 'Essential met · optional shortfall ' + fmt(oShort));
      else setStatus(T.statusIcon, T.status, 'ok', 'All demand met');
      const F = N.farms[x];
      const fd = v(ep, 'farm_demand_' + x, t), irr = v(ep, 'irrigation_' + x, t), h = v(ep, 'health_after_' + x, t), soil = v(ep, 'soil_after_' + x, t);
      setBar(F.irr, irr, fd);
      F.irrText.textContent = fmt(irr) + ' / ' + fmt(fd);
      F.health.textContent = fmtH(h);
      F.health.setAttribute('fill', healthColor(h));
      F.soil.style.transform = 'scaleX(' + Math.max(0, Math.min(1, soil)) + ')';
      F.soilText.textContent = fmt(soil, 3);
      const col2 = healthColor(h), scale = (0.45 + 0.55 * Math.max(0, Math.min(1, h))).toFixed(3);
      F.plants.forEach((p) => { p.style.fill = col2; p.style.transform = 'scale(' + scale + ')'; });
      const iShort = v(ep, 'irrigation_shortfall_' + x, t);
      F.node.classList.toggle('alert', clean(iShort) > 0);
      if (Math.abs(fd) < TOL) setStatus(F.statusIcon, F.status, 'none', 'No irrigation demand today');
      else if (clean(iShort) > 0) setStatus(F.statusIcon, F.status, 'warn', 'Irrigation shortfall ' + fmt(iShort));
      else setStatus(F.statusIcon, F.status, 'ok', 'Irrigation demand met');
    });
  }

  // ------------------------------------------------------------------ line charts (30 days, cursor, hover tooltip)
  function createChart(host, opts) {
    const W = opts.width || 360, H = opts.height || 112, L = 46, R = 8, T = 8, B = 18;
    const svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': opts.label || 'chart' }, host);
    const grid = el('g', {}, svg);
    const plot = el('g', {}, svg);
    const cursor = el('line', { stroke: '#38BDF8', 'stroke-width': 1, 'stroke-dasharray': '3 3', opacity: 0.7 }, svg);
    const hover = el('rect', { x: L, y: T, width: W - L - R, height: H - T - B, fill: 'transparent' }, svg);
    const K = { host: host, svg: svg, grid: grid, plot: plot, cursor: cursor, hover: hover, W: W, H: H, L: L, R: R, T: T, B: B, opts: opts, last: null };
    hover.addEventListener('mousemove', (e) => {
      if (!K.last) return;
      const box = svg.getBoundingClientRect();
      const x = (e.clientX - box.left) * W / box.width;
      const d = Math.max(0, Math.min(DAYS - 1, Math.round((x - L) / ((W - L - R) / (DAYS - 1)))));
      const tip = $('tooltip');
      tip.innerHTML = 'Day <b>' + (d + 1) + '</b><br>' + K.last.series.map((s) => (s.label ? esc(s.label) + ': ' : '') + '<b>' + (opts.fmt || fmt)(s.values[d]) + '</b>').join('<br>');
      tip.hidden = false;
      tip.style.left = (e.clientX + 14) + 'px'; tip.style.top = (e.clientY + 10) + 'px';
    });
    hover.addEventListener('mouseleave', () => { $('tooltip').hidden = true; });
    return K;
  }
  function updateChart(K, series, t, yMin, yMax) {
    if (K.opts.fit) { // fill the available box: the coordinate height follows the box's aspect ratio
      const cw = K.host.clientWidth, ch = K.host.clientHeight;
      if (cw > 0 && ch > 0) {
        const h = Math.max(56, Math.min(240, Math.round(K.W * ch / cw)));
        if (h !== K.H) { K.H = h; K.svg.setAttribute('viewBox', '0 0 ' + K.W + ' ' + h); K.hover.setAttribute('height', h - K.T - K.B); K.sig = null; }
      }
    }
    const { W, H, L, R, T, B, opts } = K;
    if (yMax - yMin < 1e-9) { yMax += 1; yMin -= 1; }
    const X = (d) => L + d * (W - L - R) / (DAYS - 1);
    const Y = (y) => T + (1 - (y - yMin) / (yMax - yMin)) * (H - T - B);
    const sig = series.map((s) => s.key).join('|') + '|' + yMin + '|' + yMax + '|' + H;
    if (K.sig !== sig) {
      K.sig = sig;
      K.grid.innerHTML = '';
      for (let d = 0; d < DAYS; d += 1) if (d % 5 === 4 || d === 0) txt(K.grid, X(d), H - 4, String(d + 1), { 'text-anchor': 'middle', 'font-size': 10, fill: '#94A3B8', 'font-family': 'Consolas, monospace' });
      let ticks = opts.ticks ? opts.ticks(yMin, yMax) : [yMin, (yMin + yMax) / 2, yMax];
      if (H < 84) ticks = [ticks[0], ticks[ticks.length - 1]]; // short chart: minimum and maximum only
      ticks.forEach((y) => {
        el('line', { x1: L, x2: W - R, y1: Y(y), y2: Y(y), stroke: '#24405e', 'stroke-width': 1 }, K.grid);
        txt(K.grid, L - 5, Y(y) + 3.5, (opts.tickFmt || ((z) => fmt(z, 1)))(y), { 'text-anchor': 'end', 'font-size': 10.5, fill: '#B4C0D0', 'font-family': 'Consolas, monospace' });
      });
      K.plot.innerHTML = '';
      K.paths = series.map((s) => {
        const pts = s.values.map((y, d) => X(d).toFixed(2) + ',' + Y(y).toFixed(2)).join(' L');
        el('path', { d: 'M' + pts, fill: 'none', stroke: s.color, 'stroke-width': 1.4, opacity: 0.3, 'stroke-dasharray': s.dash ? '5 4' : 'none' }, K.plot);
        const done = el('path', { fill: 'none', stroke: s.color, 'stroke-width': 2.2, 'stroke-dasharray': s.dash ? '5 4' : 'none', 'stroke-linejoin': 'round' }, K.plot);
        const dot = el('circle', { r: 3.6, fill: s.color, stroke: '#091321', 'stroke-width': 1.5 }, K.plot);
        return { done: done, dot: dot, s: s };
      });
    }
    K.paths.forEach((p) => {
      const vals = p.s.values.slice(0, t + 1);
      p.done.setAttribute('d', 'M' + vals.map((y, d) => X(d).toFixed(2) + ',' + Y(y).toFixed(2)).join(' L'));
      p.dot.setAttribute('cx', X(t)); p.dot.setAttribute('cy', Y(p.s.values[t]));
    });
    K.cursor.setAttribute('x1', X(t)); K.cursor.setAttribute('x2', X(t)); K.cursor.setAttribute('y1', T); K.cursor.setAttribute('y2', H - B);
    K.last = { series: series };
  }
  function niceRange(arrs, pad) {
    let lo = Infinity, hi = -Infinity;
    arrs.forEach((a) => a.forEach((x) => { if (x < lo) lo = x; if (x > hi) hi = x; }));
    const p = (hi - lo) * (pad || 0.08) || 1;
    return [lo - p, hi + p];
  }

  // ------------------------------------------------------------------ header, playbar
  function renderHeader() {
    syncSelectors();
    const ep = leftEp();
    $('identity-line').innerHTML = chip(S.policy) + '<span>' + esc(epIdentity(ep)) + '</span>' +
      (ep.model_id ? '<span class="mono-id">' + esc(ep.model_id) + '</span>' : '') +
      '<span>· ' + esc(S.scenario) + ' · evaluation seed ' + S.seed + '</span>';
  }
  function renderPlaybar() {
    $('pb-day').innerHTML = 'Day ' + (S.day + 1) + ' <small>/ ' + DAYS + '</small>';
    $('day-slider').value = String(S.day + 1);
    const pbtn = $('btn-play');
    pbtn.querySelector('use').setAttribute('href', S.playing ? '#i-pause' : '#i-play');
    pbtn.setAttribute('aria-label', S.playing ? 'Pause' : 'Play');
    pbtn.disabled = !S.playing && S.day >= DAYS - 1;
    $('btn-prev').disabled = S.day <= 0;
    $('btn-next').disabled = S.day >= DAYS - 1;
    $('btn-end').disabled = S.day >= DAYS - 1;
    document.querySelectorAll('.speed').forEach((b) => b.setAttribute('aria-pressed', Number(b.dataset.speed) === S.speed ? 'true' : 'false'));
    let st;
    if (S.playing) st = '<b>Playing</b> ×' + S.speed + ' · ' + (dayMs() / 1000).toFixed(2).replace(/0$/, '') + ' s per day';
    else if (S.day >= DAYS - 1) st = '<b>End of episode</b> · Restart to replay';
    else st = '<b>Paused</b>';
    if (statusMsg === 'nofs') st += ' · fullscreen unavailable: presentation mode';
    else if (statusMsg === 'presentation') st += ' · presentation mode';
    $('pb-status').innerHTML = st;
    const ep = leftEp();
    const ticks = $('pb-ticks');
    if (!ticks.children.length) for (let d = 0; d < DAYS; d++) { const i = document.createElement('i'); i.textContent = (d === 0 || (d + 1) % 5 === 0) ? String(d + 1) : '·'; ticks.appendChild(i); }
    Array.from(ticks.children).forEach((i, d) => {
      const short = ep ? clean(v(ep, 'essential_unmet', d)) > 0 : false;
      i.classList.toggle('short', short);
      i.title = short ? 'Essential shortfall on day ' + (d + 1) : '';
    });
  }

  // ------------------------------------------------------------------ Overview
  let OV = null;
  function renderOverview() {
    const ep = leftEp(), t = S.day;
    if (!OV) {
      OV = { net: createNetwork($('ov-network')),
        cS: createChart($('ov-chart-storage'), { label: 'Reservoir storage', height: 104, fit: true, ticks: () => [0, 600, 1200], tickFmt: (z) => z.toLocaleString('en-US') }),
        cH: createChart($('ov-chart-health'), { label: 'Mean crop health', height: 104, fit: true, ticks: () => [0, 0.5, 1], fmt: (x) => fmt(x, 3), tickFmt: (z) => z.toFixed(2) }),
        cR: createChart($('ov-chart-return'), { label: 'Cumulative discounted return', height: 104, fit: true, fmt: (x) => fmt(x, 3), tickFmt: (z) => fmt(z, 1) }) };
    }
    updateNetwork(OV.net, ep, t);
    $('ov-network-note').textContent = 'Flow width ∝ water allocated today (one fixed scale for all pipes); reservoir level = storage at the end of the day; dashed line = water available at the start of the day.';
    // KPIs
    const st = v(ep, 'storage_after', t);
    const essD = v(ep, 'essential_demand_A', t) + v(ep, 'essential_demand_B', t);
    const essS = v(ep, 'essential_served_A', t) + v(ep, 'essential_served_B', t);
    const unmet = v(ep, 'essential_unmet', t);
    const mh = v(ep, 'mean_health_after', t);
    const g = v(ep, 'cumulative_discounted', t);
    $('kpis').innerHTML =
      kpi('', 'i-drop', 'Reservoir storage', fmt(st) + '<small>/ ' + CAP.toLocaleString('en-US') + '</small>', 'End of day, after allocation · ' + (100 * st / CAP).toFixed(1) + ' % full', st / CAP) +
      kpi(clean(unmet) > 0 ? 'alert' : '', clean(unmet) > 0 ? 'i-warning' : 'i-town', 'Essential water served', fmt(essS) + '<small>/ ' + fmt(essD) + '</small>',
        clean(unmet) > 0 ? 'Today, towns A + B · shortfall ' + fmt(unmet) + ' (rationed)' : 'Today, towns A + B · ' + fmtPct(ratio(essS, essD)), null) +
      kpi('agri', 'i-farm', 'Mean crop health', fmtH(mh) + '<small>of 1</small>', 'End of day · mean of farms A and B', mh, healthColor(mh)) +
      kpi('ret', 'i-brain', 'Cumulative discounted return', fmt(g, 3), (t === 0 ? 'Through day 1' : 'Days 1–' + (t + 1)) + ' · G = Σ 0.97<sup>i</sup> r<sub>i</sub> (γ_ref for every policy)', null);
    // day card
    const aid = v(ep, 'action_id', t), prof = v(ep, 'profile', t), wts = v(ep, 'weights', t);
    $('ov-day').className = 'card day-card';
    $('ov-day').innerHTML =
      '<div class="dc-head"><div class="dc-day">Day ' + (t + 1) + ' <small>/ ' + DAYS + '</small></div>' +
      '<span class="weather-pill ' + v(ep, 'weather', t) + '">' + icon(weatherIcon(v(ep, 'weather', t))) + esc(v(ep, 'weather', t)) + '</span></div>' +
      '<dl class="kv">' +
      '<dt>Inflow (start of day)</dt><dd>+' + fmt(v(ep, 'inflow', t)) + '</dd>' +
      '<dt>Rain / evaporation <span class="tag-derived" title="Not stored in the trace; looked up from the configuration by weather">config</span></dt><dd>' + fmt(v(ep, 'rain', t), 2) + ' / ' + fmt(v(ep, 'evaporation', t), 2) + '</dd>' +
      '<dt>Available (start of day)</dt><dd>' + fmt(v(ep, 'available', t)) + '</dd>' +
      '<dt>Spill</dt><dd>' + fmt(v(ep, 'spill', t)) + '</dd>' +
      '<div class="sep"></div>' +
      '<dt>Action</dt><dd>#' + aid + ' · f ' + fmt(v(ep, 'release_fraction', t), 2) + '</dd>' +
      '<dt>Profile</dt><dd>' + esc(prof) + '</dd>' +
      '<dt>Weights (A, B, farm A, farm B)</dt><dd>' + wts.join(', ') + '</dd>' +
      '<dt>Discretionary budget / used</dt><dd>' + fmt(v(ep, 'discretionary_budget', t)) + ' / ' + fmt(v(ep, 'discretionary_allocated', t)) + '</dd>' +
      '<div class="sep"></div>' +
      '<dt>Daily reward r<sub>t</sub></dt><dd>' + fmt(v(ep, 'reward', t), 3) + '</dd>' +
      '<dt>Terminal term (day 30 only)</dt><dd>' + fmt(v(ep, 'r_terminal', t), 3) + '</dd>' +
      '</dl>';
    // charts
    updateChart(OV.cS, [{ key: ep.key + 's', values: col(ep, 'storage_after'), color: '#38BDF8' }], t, 0, CAP);
    updateChart(OV.cH, [{ key: ep.key + 'h', values: col(ep, 'mean_health_after'), color: '#16A34A' }], t, 0, 1);
    const rr = niceRange([col(ep, 'cumulative_discounted')]);
    updateChart(OV.cR, [{ key: ep.key + 'r', values: col(ep, 'cumulative_discounted'), color: policyColor(S.policy) }], t, rr[0], rr[1]);
  }
  function kpi(cls, ic, label, value, sub, frac, barColor) {
    return '<div class="card kpi ' + cls + '"><div class="k-icon">' + icon(ic) + '</div><div class="k-label">' + esc(label) + '</div>' +
      '<div class="k-value">' + value + '</div><div class="k-sub">' + sub + '</div>' +
      (frac === null ? '' : '<div class="k-bar"><i style="transform:scaleX(' + Math.max(0, Math.min(1, frac)).toFixed(4) + ')' + (barColor ? ';background:' + barColor : '') + '"></i></div>') + '</div>';
  }

  // ------------------------------------------------------------------ Policy Comparison
  let CMP = null;
  const CMP_ROWS = [
    { label: 'Reservoir storage', tp: 'end of day', get: (e, t) => v(e, 'storage_after', t), d: 1, dir: null },
    { label: 'Essential shortfall', tp: 'today, A + B', get: (e, t) => v(e, 'essential_unmet', t), d: 1, dir: 'lower' },
    { label: 'Optional urban shortfall', tp: 'today, A + B', get: (e, t) => v(e, 'optional_unmet', t), d: 1, dir: 'lower' },
    { label: 'Farm irrigation shortfall', tp: 'today, A + B', get: (e, t) => v(e, 'irrigation_shortfall_A', t) + v(e, 'irrigation_shortfall_B', t), d: 1, dir: 'lower' },
    { label: 'Soil moisture A', tp: 'end of day', get: (e, t) => v(e, 'soil_after_A', t), d: 3, dir: null },
    { label: 'Soil moisture B', tp: 'end of day', get: (e, t) => v(e, 'soil_after_B', t), d: 3, dir: null },
    { label: 'Mean crop health', tp: 'end of day', get: (e, t) => v(e, 'mean_health_after', t), d: 3, dir: 'higher', health: true },
    { label: 'Daily reward', tp: 'today', get: (e, t) => v(e, 'reward', t), d: 3, dir: 'higher' },
    { label: 'Cumulative discounted return', tp: 'days 1–{d}, γ_ref', get: (e, t) => v(e, 'cumulative_discounted', t), d: 3, dir: 'higher' },
    { label: 'Cumulative undiscounted return', tp: 'days 1–{d}', get: (e, t) => v(e, 'cumulative_undiscounted', t), d: 3, dir: 'higher' },
  ];
  function sideId(tag, pid, ep) {
    return '<span class="side-tag">' + tag + '</span>' + chip(pid) + '<span>' + esc(epIdentity(ep)) + '</span>' + (ep.model_id ? '<span class="mono-id">' + esc(ep.model_id) + '</span>' : '');
  }
  function renderCompare() {
    const L = leftEp(), R = rightEp(), t = S.day;
    if (!CMP) {
      CMP = { l: createNetwork($('cmp-network-left')), r: createNetwork($('cmp-network-right')),
        cR: createChart($('cmp-chart-return'), { label: 'Cumulative discounted return', width: 760, height: 150, fmt: (x) => fmt(x, 3) }),
        cS: createChart($('cmp-chart-storage'), { label: 'Reservoir storage', width: 760, height: 150, ticks: () => [0, 600, 1200], tickFmt: (z) => z.toLocaleString('en-US') }) };
    }
    $('cmp-left-id').innerHTML = '<div class="side-label">' + sideId('L', S.policy, L) + '</div><div class="card-note">Left = the policy chosen in the header</div>';
    $('cmp-right-id').innerHTML = '';
    $('cmp-shared').innerHTML = '<span class="shared-pill">Scenario <b>' + esc(S.scenario) + '</b></span><span class="shared-pill">Evaluation seed <b>' + S.seed + '</b></span><span class="shared-pill">Day <b data-cmp-day>' + (t + 1) + '</b> / ' + DAYS + '</span>';
    $('cmp-left-label').innerHTML = sideId('L', S.policy, L);
    $('cmp-right-label').innerHTML = sideId('R', S.cmpPolicy, R);
    $('cmp-left-label').dataset.day = String(t); $('cmp-right-label').dataset.day = String(t);
    updateNetwork(CMP.l, L, t);
    updateNetwork(CMP.r, R, t);
    let rows = '';
    CMP_ROWS.forEach((r) => {
      const a = r.get(L, t), b = r.get(R, t), d = a - b;
      const dirTxt = r.dir === 'lower' ? '↓ lower is better' : r.dir === 'higher' ? '↑ higher is better' : 'no preferred direction';
      const shown = r.health ? fmtSignedH(d) : fmtSigned(d, r.d);
      const dc = !/[1-9]/.test(shown) ? '' : d > 0 ? 'delta-pos' : 'delta-neg'; // no arrow when the shown delta is 0
      rows += '<tr><td>' + esc(r.label) + ' <span class="tp">' + esc(r.tp.replace('{d}', String(t + 1))) + '</span></td>' +
        '<td class="num r">' + (r.health ? fmtH(a) : fmt(a, r.d)) + '</td><td class="num r">' + (r.health ? fmtH(b) : fmt(b, r.d)) + '</td><td class="num r ' + dc + '">' + shown + '</td><td class="dir">' + dirTxt + '</td></tr>';
    });
    $('cmp-table').innerHTML = '<table class="grid"><thead><tr><th>Metric</th><th class="r">L</th><th class="r">R</th><th class="r">Δ = L − R</th><th>Direction (SPEC)</th></tr></thead><tbody>' + rows + '</tbody></table>';
    const lc = policyColor(S.policy), rc = policyColor(S.cmpPolicy);
    const rr = niceRange([col(L, 'cumulative_discounted'), col(R, 'cumulative_discounted')]);
    updateChart(CMP.cR, [{ key: L.key + 'L', label: 'L', values: col(L, 'cumulative_discounted'), color: lc }, { key: R.key + 'R', label: 'R', values: col(R, 'cumulative_discounted'), color: rc, dash: true }], t, rr[0], rr[1]);
    updateChart(CMP.cS, [{ key: L.key + 'Ls', label: 'L', values: col(L, 'storage_after'), color: lc }, { key: R.key + 'Rs', label: 'R', values: col(R, 'storage_after'), color: rc, dash: true }], t, 0, CAP);
    // Revision 1 (m2): disclosure whenever either side is myopic_greedy
    const myo = [S.policy === 'myopic_greedy' ? 'L' : null, S.cmpPolicy === 'myopic_greedy' ? 'R' : null].filter(Boolean);
    $('cmp-disclosure').innerHTML = myo.length ? disclosure((myo.length === 2 ? 'L and R' : myo[0]) + ' = myopic_greedy (rule-based baseline). ' + MYOPIC_NOTE, 'data-myopic-note data-sides="' + myo.join('') + '"') : '';
    $('cmp-disclosure').hidden = !myo.length;
    $('cmp-notes').innerHTML =
      '<div class="legend"><span><i style="border-color:' + lc + '"></i>L · ' + esc(POL[S.policy].label) + '</span><span><i class="dash" style="border-color:' + rc + '"></i>R · ' + esc(POL[S.cmpPolicy].label) + '</span></div>' +
      '<p>The same evaluation seed gives both policies the same pre-generated weather, inflow and town demand (common random numbers). Reservoir storage, farm demand, soil moisture and crop health then evolve differently because of each policy\'s own decisions.</p>' +
      '<p>One episode illustrates behaviour; it is not evidence that one algorithm is better. The 200-seed results are in Research Results.</p>';
  }

  // ------------------------------------------------------------------ Decision Inspector
  function binLabels(th, d) {
    const f = (x) => (d ? x.toFixed(d) : x.toLocaleString('en-US'));
    const out = ['< ' + f(th[0])];
    for (let i = 1; i < th.length; i++) out.push('[' + f(th[i - 1]) + ', ' + f(th[i]) + ')');
    out.push('≥ ' + f(th[th.length - 1]));
    return out;
  }
  function dayPhaseLabels() {
    const s = C.state_bins.day_phase_starts;
    return s.map((a, i) => 'days ' + (a + 1) + '–' + (i + 1 < s.length ? s[i + 1] : DAYS));
  }
  function renderInspector() {
    const ep = leftEp(), t = S.day, rl = ep.policy_kind === 'rl';
    const B = C.state_bins;
    const obs = [
      ['Available water', fmt(v(ep, 'available', t)), binLabels(B.reservoir, 0)],
      ['Soil A (start of day)', fmt(v(ep, 'soil_before_A', t), 3), binLabels(B.soil, 2)],
      ['Soil B (start of day)', fmt(v(ep, 'soil_before_B', t), 3), binLabels(B.soil, 2)],
      ['Health A (start of day)', fmtH(v(ep, 'health_before_A', t)), binLabels(B.health, 2)],
      ['Health B (start of day)', fmtH(v(ep, 'health_before_B', t)), binLabels(B.health, 2)],
      ['Weather', esc(v(ep, 'weather', t)), C.weather.states],
      ['Day phase', 'day ' + (t + 1), dayPhaseLabels()],
      ['Optional urban demand A + B', fmt(v(ep, 'optional_demand_A', t) + v(ep, 'optional_demand_B', t)), binLabels(B.urban_optional_pressure, 0)],
    ];
    const bins = rl ? v(ep, 'state_bins', t) : null;
    const binRows = obs.map((o, i) => '<tr><td>' + o[0] + '</td><td class="num">' + o[1] + '</td><td>' + (bins ? esc(o[2][bins[i]]) : '<span class="na">N/A</span>') + '</td></tr>').join('');
    const aid = v(ep, 'action_id', t), ri = v(ep, 'release_index', t), pi = v(ep, 'profile_index', t);
    const essServed = v(ep, 'essential_served_A', t) + v(ep, 'essential_served_B', t);
    const next = rl && t < DAYS - 1 ? v(ep, 'state_index', t + 1) : null;
    const steps = [
      ['1', 'Observed environment', 'start of day ' + (t + 1),
        '<dl class="kv"><dt>Weather</dt><dd>' + esc(v(ep, 'weather', t)) + '</dd><dt>Storage before inflow</dt><dd>' + fmt(v(ep, 'storage_before_inflow', t)) + '</dd>' +
        '<dt>Inflow</dt><dd>+' + fmt(v(ep, 'inflow', t)) + '</dd><dt>Available</dt><dd>' + fmt(v(ep, 'available', t)) + '</dd><dt>Spill</dt><dd>' + fmt(v(ep, 'spill', t)) + '</dd>' +
        '<dt>Town demand A / B</dt><dd>' + fmt(v(ep, 'town_demand_A', t)) + ' / ' + fmt(v(ep, 'town_demand_B', t)) + '</dd>' +
        '<dt>Farm demand A / B</dt><dd>' + fmt(v(ep, 'farm_demand_A', t)) + ' / ' + fmt(v(ep, 'farm_demand_B', t)) + '</dd>' +
        '<dt>Soil A / B</dt><dd>' + fmt(v(ep, 'soil_before_A', t), 3) + ' / ' + fmt(v(ep, 'soil_before_B', t), 3) + '</dd>' +
        '<dt>Health A / B</dt><dd>' + fmtH(v(ep, 'health_before_A', t)) + ' / ' + fmtH(v(ep, 'health_before_B', t)) + '</dd></dl>' +
        '<div class="step-note" data-state-note>The full environment state X<sub>t</sub> contains both continuous and discrete components. The tabular state is a lossy encoding of the recorded observation.</div>'],
      ['2', 'State encoding', 's<sub>t</sub> = φ(X<sub>t</sub>)',
        '<div class="bigval" data-state-index>' + (rl ? 's = ' + v(ep, 'state_index', t) : '<span class="na">N/A</span>') + '</div>' +
        '<div class="step-note">' + (rl ? 'One of ' + C.state_dims.reduce((a, b) => a * b, 1).toLocaleString('en-US') + ' tabular states (8 binned features).' : 'Not recorded for baselines: they act on the observation, not on a tabular state.') + '</div>' +
        '<table class="bins"><tbody>' + binRows + '</tbody></table>' +
        '<div class="step-note">Lossy and only approximately Markov: different environment states share one tabular state.</div>'],
      ['3', 'Action selection', rl ? 'greedy, frozen Q (ε = 0)' : 'rule-based baseline',
        '<div class="bigval">a = ' + aid + '</div><dl class="kv"><dt>Index</dt><dd>5 · ' + ri + ' + ' + pi + '</dd>' +
        '<dt>Release fraction f</dt><dd>' + fmt(v(ep, 'release_fraction', t), 2) + '</dd><dt>Profile</dt><dd>' + esc(v(ep, 'profile', t)) + '</dd>' +
        '<dt>Weights (A, B, farm A, farm B)</dt><dd>' + v(ep, 'weights', t).join(', ') + '</dd></dl>' +
        '<div class="step-note">' + (rl ? 'The recorded greedy choice of the frozen model; Q-values are not shown and the choice is not re-run.' : esc(POL[S.policy].description)) +
        ' The action sets only the discretionary release fraction and the priority weights.</div>'],
      ['4', 'Water allocation', 'essential first, then discretionary',
        '<dl class="kv"><dt>① Essential (hard rule)</dt><dd></dd><dt>demand A / B</dt><dd>' + fmt(v(ep, 'essential_demand_A', t)) + ' / ' + fmt(v(ep, 'essential_demand_B', t)) + '</dd>' +
        '<dt>served A / B</dt><dd>' + fmt(v(ep, 'essential_served_A', t)) + ' / ' + fmt(v(ep, 'essential_served_B', t)) + '</dd>' +
        '<dt>shortfall</dt><dd' + (clean(v(ep, 'essential_unmet', t)) > 0 ? ' style="color:#f87171"' : '') + '>' + fmt(v(ep, 'essential_unmet', t)) + (v(ep, 'emergency_shortfall', t) ? ' (rationed)' : '') + '</dd>' +
        '<div class="sep"></div><dt>② Discretionary (action)</dt><dd></dd>' +
        '<dt>remaining after essential <span class="tag-derived" title="available − essential served">derived</span></dt><dd>' + fmt(v(ep, 'available', t) - essServed) + '</dd>' +
        '<dt>budget D (recorded)</dt><dd>' + fmt(v(ep, 'discretionary_budget', t)) + '</dd>' +
        '<dt>optional A / B</dt><dd>' + fmt(v(ep, 'optional_served_A', t)) + ' / ' + fmt(v(ep, 'optional_served_B', t)) + '</dd>' +
        '<dt>irrigation A / B</dt><dd>' + fmt(v(ep, 'irrigation_A', t)) + ' / ' + fmt(v(ep, 'irrigation_B', t)) + '</dd>' +
        '<dt>total released</dt><dd>' + fmt(v(ep, 'total_allocated', t)) + '</dd></dl>' +
        '<div class="step-note">Essential water is served by rule before the agent\'s discretionary action takes effect; the agent does not set it.</div>'],
      ['5', 'Reward', 'six logged terms',
        '<div class="bigval">r = ' + fmt(v(ep, 'reward', t), 3) + '</div><dl class="kv">' +
        '<dt>U<sub>t</sub> = Σ r (days 1–' + (t + 1) + ')</dt><dd>' + fmt(v(ep, 'cumulative_undiscounted', t), 3) + '</dd>' +
        '<dt>G<sub>t</sub> = Σ 0.97<sup>i</sup> r<sub>i</sub></dt><dd>' + fmt(v(ep, 'cumulative_discounted', t), 3) + '</dd>' +
        '<dt>terminal term</dt><dd data-terminal>' + fmt(v(ep, 'r_terminal', t), 3) + '</dd></dl>' +
        '<div class="step-note">Breakdown below. Evaluation uses γ<sub>ref</sub> = 0.97 for every policy, whatever γ it was trained with.</div>'],
      ['6', 'Next state', t < DAYS - 1 ? 'end of day ' + (t + 1) : 'terminal',
        '<dl class="kv"><dt>Storage after</dt><dd>' + fmt(v(ep, 'storage_after', t)) + '</dd>' +
        '<dt>Soil A / B</dt><dd>' + fmt(v(ep, 'soil_after_A', t), 3) + ' / ' + fmt(v(ep, 'soil_after_B', t), 3) + '</dd>' +
        '<dt>Health A / B</dt><dd>' + fmtH(v(ep, 'health_after_A', t)) + ' / ' + fmtH(v(ep, 'health_after_B', t)) + '</dd>' +
        '<dt>Stress A / B</dt><dd>' + fmt(v(ep, 'stress_A', t), 3) + ' / ' + fmt(v(ep, 'stress_B', t), 3) + '</dd>' +
        '<dt>Overwet A / B</dt><dd>' + fmt(v(ep, 'overwet_A', t), 3) + ' / ' + fmt(v(ep, 'overwet_B', t), 3) + '</dd></dl>' +
        '<div class="bigval" style="font-size:16px">' + (t === DAYS - 1 ? 'Episode ends' : rl ? 's<sub>t+1</sub> = ' + next : '<span class="na">s<sub>t+1</sub>: N/A</span>') + '</div>' +
        '<div class="step-note">' + (t === DAYS - 1 ? 'After day 30 the episode is terminal; the terminal state is never bootstrapped.' : 'Next day: new pre-generated weather, inflow and town demand.') + '</div>'],
    ];
    $('insp-pipeline').innerHTML = steps.map((s) => '<div class="card step"><div class="step-num">STEP ' + s[0] + '</div><h3>' + s[1] + ' <span class="tp">' + s[2] + '</span></h3>' + s[3] + '</div>').join('');
    // reward breakdown: fixed scale within the episode
    const comps = ['r_essential', 'r_urban', 'r_stress', 'r_release', 'r_spill', 'r_terminal'];
    const R = C.reward;
    const desc = {
      r_essential: '− ' + R.w_essential + ' · essential shortfall fraction', r_urban: '− ' + R.w_urban + ' · optional urban shortfall fraction',
      r_stress: '− ' + R.w_stress + ' · mean crop stress', r_release: '− ' + R.w_release + ' · discretionary release / ' + R.release_normalizer,
      r_spill: '− ' + R.w_spill + ' · spill / ' + R.spill_normalizer.toLocaleString('en-US'),
      r_terminal: 'day 30 only: + ' + R.terminal_health + ' · mean final health + ' + R.terminal_storage + ' · final storage / ' + R.terminal_storage_normalizer.toLocaleString('en-US'),
    };
    // one scale for days 1-29 of this episode (the day-30 terminal term is larger and is drawn clipped, value shown)
    let mx = 1e-9;
    comps.filter((c) => c !== 'r_terminal').concat(['reward']).forEach((c) => col(ep, c).forEach((x, d) => { if (d < DAYS - 1) mx = Math.max(mx, Math.abs(x)); }));
    function rwRow(name, label, val, total) {
      const raw = 50 * Math.abs(clean(val)) / mx, clip = raw > 50, w = Math.min(50, raw), left = clean(val) < 0 ? 50 - w : 50;
      return '<div class="rw-row' + (total ? ' total' : '') + '" data-component="' + name + '"><div class="rw-label"><code>' + name + '</code><span>' + esc(label) + '</span></div>' +
        '<div class="rw-track"><div class="rw-bar ' + (clean(val) < 0 ? 'neg' : 'pos') + (clip ? ' clip' : '') + '" style="left:' + left.toFixed(2) + '%;width:' + w.toFixed(2) + '%"' + (clip ? ' title="Beyond the scale of days 1–29"' : '') + '></div></div><div class="rw-val">' + fmtSigned(val, 4) + '</div></div>';
    }
    $('insp-reward').innerHTML = comps.map((c) => rwRow(c, desc[c], v(ep, c, t))).join('') + rwRow('reward', 'daily reward r_t (sum of the six terms)', v(ep, 'reward', t), true);
    $('insp-reward-tp').textContent = 'day ' + (t + 1) + ' · one bar scale for days 1–29 of this episode; the day-30 terminal term exceeds it (bar clipped, value shown)';
    // coverage and limits
    let cov;
    if (rl) {
      const seen = v(ep, 'state_seen_in_training', t), tried = v(ep, 'action_tried_in_training', t);
      cov = '<dl class="kv"><dt>State visited in training</dt><dd>' + flag(seen) + '</dd><dt>Action tried in this state in training</dt><dd>' + flag(tried) + '</dd>' +
        '<dt>Episode: unseen-state decisions</dt><dd>' + (100 * ep.summary.unseen_state_rate).toFixed(1) + ' %</dd>' +
        '<dt>Episode: untried-action decisions</dt><dd>' + (100 * ep.summary.untried_action_rate).toFixed(1) + ' %</dd></dl>' +
        '<div class="step-note">From the recorded coverage flags. An untried action keeps its initial Q = 0.</div>';
    } else {
      cov = '<dl class="kv"><dt>State visited in training</dt><dd><span class="na">N/A</span></dd><dt>Action tried in training</dt><dd><span class="na">N/A</span></dd></dl>' +
        '<div class="step-note">Baselines are not trained and have no Q-table. Training coverage of the RL models is shown in Phase 6A F08 (Research Results).</div>';
    }
    $('insp-coverage').innerHTML = cov + '<ul class="limits"><li>No Q-values are shown and no Q-table is updated.</li><li>Action selection is not re-run: the action is the one recorded in Phase 5.</li>' +
      '<li>No learning takes place during the replay.</li><li>No causal explanation of why an action was chosen is implied.</li><li>The tabular state is a lossy summary, not a perfect Markov state.</li></ul>';
  }
  function flag(x) {
    if (x === null || x === undefined) return '<span class="na">N/A</span>';
    return x ? '<span class="flag ok">' + icon('i-check') + 'yes</span>' : '<span class="flag no">' + icon('i-warning') + 'no</span>';
  }

  // ------------------------------------------------------------------ Research Results (all 200 test seeds)
  let RES_BUILT = false;
  function renderResearch() {
    const R = DATA.research;
    if (!RES_BUILT) {
      RES_BUILT = true;
      $('res-head').innerHTML = '<p><b>Aggregated Phase 5 results over all ' + R.n_test_seeds + ' test seeds (30000–30199)</b>, separate from the single replayed episode. RL rows are the mean of five trained models per seed; their 95 % confidence intervals use the environment SE and are conditional on those five models. Ranks follow the means.</p>' +
        '<div class="seg" role="group" aria-label="Metric" id="res-metric">' + R.metrics.map((m) => '<button type="button" data-metric="' + m + '">' + esc(METRIC_LABEL[m]) + '</button>').join('') + '</div>' +
        '<div class="res-notes">' + disclosure(MYOPIC_NOTE, 'data-myopic-note') + disclosure(AVOIDABLE_NOTE + ' ' + AVOIDABLE_LEVEL, 'data-avoidable-note') + '</div>';
      $('res-metric').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) { S.metric = b.dataset.metric; drawResearch(); } });
      $('res-conclusions').innerHTML = '<ol class="conclusions">' + R.conclusions.map((c) => '<li>' + esc(c) + '</li>').join('') + '</ol><div class="disclaimer">' + icon('i-warning') + '<span>' + esc(R.disclaimer) + '</span></div>';
      $('res-gallery').innerHTML = FIGS.map((f, i) => '<button type="button" class="thumb" data-fig="' + i + '"><img src="' + f.src + '" alt="' + esc(f.title) + '"><span>' + esc(f.title) + '</span></button>').join('');
      $('res-gallery').addEventListener('click', (e) => { const b = e.target.closest('.thumb'); if (b) openLightbox(Number(b.dataset.fig)); });
    }
    drawResearch();
  }
  function drawResearch() {
    const R = DATA.research;
    document.querySelectorAll('#res-metric button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.metric === S.metric ? 'true' : 'false'));
    const blocks = R.summary.filter((b) => b.metric === S.metric);
    $('res-grid').innerHTML = blocks.map((b) => {
      const dec = forestRange(b).valDec;
      const note = dec > 3 ? '<div class="step-note" data-near-zero>Values near zero: shown with ' + dec + ' decimals so that small non-zero means are not rounded to 0.' +
        (b.metric === 'final_mean_health' && b.scenario === 'heatwave' ? ' Final crop health here is near zero for every policy: exactly 0 for the six baselines, near zero but not 0 for the RL means.' : '') + '</div>' : '';
      return '<div class="card res-card" data-scenario="' + b.scenario + '"><h3><span>' + esc(SCENARIO_LABEL[b.scenario]) + '</span><span class="tp">' + esc(b.direction) + ' · n = 200 seeds</span></h3><div class="forest">' + forest(b) + '</div>' + note + '</div>';
    }).join('');
    const sc = S.pairedScenario || S.scenario;
    const rows = R.paired_primary.filter((p) => p.scenario === sc);
    const ex = (lo, hi) => lo > 0 || hi < 0;
    $('res-paired').innerHTML = '<div class="seg" role="group" aria-label="Scenario" id="res-paired-sc" style="margin-bottom:8px">' + DATA.scenarios.map((s) => '<button type="button" data-sc="' + s.id + '" aria-pressed="' + (s.id === sc) + '">' + esc(s.id) + '</button>').join('') + '</div>' +
      '<table class="grid"><thead><tr><th>Algorithm</th><th>Baseline</th><th class="r">D</th><th class="r">95 % CI</th><th class="r">Bonferroni (z = 3.279)</th><th>Interval excludes 0</th></tr></thead><tbody>' +
      rows.map((p) => '<tr data-pair="' + p.left + '|' + p.right + '"><td>' + chip(p.left) + '</td><td>' + chip(p.right) + '</td><td class="num r">' + fmtSigned(p.D, 3) + '</td><td class="num r" data-ci95>[' + fmtCI(p.ci95_low, 3) + ', ' + fmtCI(p.ci95_high, 3) + ']</td><td class="num r" data-bonf>[' + fmtCI(p.bonferroni_low, 3) + ', ' + fmtCI(p.bonferroni_high, 3) + ']</td>' +
        '<td><span class="excl ' + (ex(p.ci95_low, p.ci95_high) ? 'yes' : '') + '">95 %: ' + (ex(p.ci95_low, p.ci95_high) ? 'yes' : 'no') + '</span> · <span class="excl ' + (ex(p.bonferroni_low, p.bonferroni_high) ? 'yes' : '') + '">Bonferroni: ' + (ex(p.bonferroni_low, p.bonferroni_high) ? 'yes' : 'no') + '</span></td></tr>').join('') +
      '</tbody></table><div class="step-note">D = algorithm − baseline in mean discounted return over 200 paired seeds (positive favours the algorithm). Bonferroni over the 48 primary comparisons. An interval that includes 0 means no significant difference, which is not equivalence. Interval bounds are shown from the full-precision values: a bound that is not 0 is never rounded to 0.</div>' +
      disclosure(MYOPIC_NOTE, 'data-myopic-note');
    $('res-paired-sc').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) { S.pairedScenario = b.dataset.sc; drawResearch(); } });
  }
  function forestRange(b) {
    let lo = Infinity, hi = -Infinity;
    b.rows.forEach((r) => { lo = Math.min(lo, r.ci95_low); hi = Math.max(hi, r.ci95_high); });
    const pad = (hi - lo) * 0.06 || 0.5;
    lo -= pad; hi += pad;
    const span = hi - lo, mag = Math.ceil(-Math.log10(span));
    // decimals follow the range, so small non-zero means are never rounded to 0 and tick labels stay distinct
    return { lo: lo, hi: hi, tickDec: span >= 0.5 ? 2 : Math.min(6, Math.max(2, mag + 1)), valDec: span >= 0.05 ? 3 : Math.min(6, Math.max(3, mag + 2)) };
  }
  function forest(b) {
    const rows = b.rows.slice().sort((x, y) => x.rank - y.rank || x.label.localeCompare(y.label));
    const { lo, hi, tickDec, valDec } = forestRange(b);
    const W = 860, L = 200, Rr = 214, rowH = 25, top = 6, H = top + rows.length * rowH + 22;
    const X = (x) => L + (x - lo) / (hi - lo) * (W - L - Rr);
    let s = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="' + esc(METRIC_LABEL[b.metric]) + ' in ' + esc(b.scenario) + '">';
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const x = lo + (hi - lo) * i / ticks;
      s += '<line x1="' + X(x) + '" x2="' + X(x) + '" y1="' + top + '" y2="' + (H - 20) + '" stroke="#24405e"/>' +
        '<text x="' + X(x) + '" y="' + (H - 6) + '" font-size="10" fill="#94A3B8" text-anchor="middle" font-family="Consolas, monospace">' + fmt(x, tickDec) + '</text>';
    }
    if (lo < 0 && hi > 0) s += '<line x1="' + X(0) + '" x2="' + X(0) + '" y1="' + top + '" y2="' + (H - 20) + '" stroke="#94A3B8" stroke-dasharray="3 3"/>';
    rows.forEach((r, i) => {
      const y = top + i * rowH + rowH / 2;
      const c = policyColor(r.policy_id);
      const shape = r.policy_id === 'qlearning' ? '<circle cx="' + X(r.mean) + '" cy="' + y + '" r="5.5" fill="' + c + '" stroke="#091321" stroke-width="1.5"/>' :
        r.policy_id === 'sarsa' ? '<rect x="' + (X(r.mean) - 5) + '" y="' + (y - 5) + '" width="10" height="10" fill="' + c + '" stroke="#091321" stroke-width="1.5" transform="rotate(45 ' + X(r.mean) + ' ' + y + ')"/>' :
          '<rect x="' + (X(r.mean) - 4.5) + '" y="' + (y - 4.5) + '" width="9" height="9" fill="#94A3B8" stroke="#475569" stroke-width="1.5"/>';
      s += (r.kind === 'rl' ? '<rect x="0" y="' + (y - rowH / 2 + 1) + '" width="' + W + '" height="' + (rowH - 2) + '" fill="' + c + '" opacity=".09" rx="4"/>' : '') +
        '<text x="6" y="' + (y + 4) + '" font-size="11" fill="#94A3B8" font-family="Consolas, monospace">' + r.rank + '</text>' +
        '<text x="24" y="' + (y + 4) + '" font-size="12.5" fill="#F1F5F9" font-weight="' + (r.kind === 'rl' ? 700 : 400) + '">' + esc(r.label) + '</text>' +
        '<line x1="' + X(r.ci95_low) + '" x2="' + X(r.ci95_high) + '" y1="' + y + '" y2="' + y + '" stroke="' + (r.kind === 'rl' ? c : '#94A3B8') + '" stroke-width="2.2"/>' +
        '<line x1="' + X(r.ci95_low) + '" x2="' + X(r.ci95_low) + '" y1="' + (y - 4) + '" y2="' + (y + 4) + '" stroke="' + (r.kind === 'rl' ? c : '#94A3B8') + '" stroke-width="1.6"/>' +
        '<line x1="' + X(r.ci95_high) + '" x2="' + X(r.ci95_high) + '" y1="' + (y - 4) + '" y2="' + (y + 4) + '" stroke="' + (r.kind === 'rl' ? c : '#94A3B8') + '" stroke-width="1.6"/>' + shape +
        '<text x="' + (W - 4) + '" y="' + (y + 4) + '" font-size="11" fill="#cbd5e1" text-anchor="end" font-family="Consolas, monospace">' + fmt(r.mean, valDec) + ' [' + fmtCI(r.ci95_low, valDec) + ', ' + fmtCI(r.ci95_high, valDec) + ']</text>';
    });
    return s + '</svg>';
  }

  // ------------------------------------------------------------------ lightbox (figures unchanged)
  let LB = 0;
  function openLightbox(i) {
    LB = (i + FIGS.length) % FIGS.length;
    const f = FIGS[LB];
    $('lb-img').src = f.src; $('lb-img').alt = f.title;
    $('lb-title').textContent = f.title;
    $('lb-meta').textContent = f.file + ' · SHA-256 ' + f.sha256.slice(0, 16) + '… (matches the Phase 6A manifest) · ' + f.description;
    $('lb-body').classList.remove('full');
    $('lightbox').hidden = false;
    $('lb-close').focus();
  }
  function closeLightbox() { $('lightbox').hidden = true; }

  // ------------------------------------------------------------------ render dispatch
  function render() {
    renderHeader();
    renderPlaybar();
    if (S.tab === 'overview') renderOverview();
    else if (S.tab === 'compare') renderCompare();
    else if (S.tab === 'inspector') renderInspector();
    else renderResearch();
  }

  // ------------------------------------------------------------------ input wiring
  function initControls() {
    document.querySelectorAll('.tab').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.tab)));
    $('btn-play').addEventListener('click', togglePlay);
    $('btn-restart').addEventListener('click', restart);
    $('btn-prev').addEventListener('click', () => setDay(S.day - 1));
    $('btn-next').addEventListener('click', () => setDay(S.day + 1));
    $('btn-end').addEventListener('click', () => setDay(DAYS - 1));
    $('day-slider').addEventListener('input', (e) => setDay(Number(e.target.value) - 1));
    document.querySelectorAll('.speed').forEach((b) => b.addEventListener('click', () => setSpeed(Number(b.dataset.speed))));
    $('btn-fullscreen').addEventListener('click', toggleFullscreen);
    $('lb-close').addEventListener('click', closeLightbox);
    $('lb-prev').addEventListener('click', () => openLightbox(LB - 1));
    $('lb-next').addEventListener('click', () => openLightbox(LB + 1));
    $('lb-img').addEventListener('click', () => $('lb-body').classList.toggle('full'));
    $('lightbox').addEventListener('click', (e) => { if (e.target === $('lightbox')) closeLightbox(); });
    document.addEventListener('keydown', (e) => {
      if (!$('lightbox').hidden) {
        if (e.key === 'Escape') closeLightbox();
        else if (e.key === 'ArrowLeft') openLightbox(LB - 1);
        else if (e.key === 'ArrowRight') openLightbox(LB + 1);
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (keyIsNative(e.target, e.key)) return; // Revision 1 (m5): the focused control handles the key itself, once
      const k = e.key;
      if (k === ' ' || k === 'k' || k === 'K') { e.preventDefault(); if (S.tab !== 'research') togglePlay(); }
      else if (k === 'ArrowRight') { e.preventDefault(); setDay(S.day + 1); }
      else if (k === 'ArrowLeft') { e.preventDefault(); setDay(S.day - 1); }
      else if (k === 'Home') { e.preventDefault(); restart(); }
      else if (k === 'End') { e.preventDefault(); setDay(DAYS - 1); }
      else if (k === '1' || k === '2' || k === '3' || k === '4') setTab(TABS[Number(k) - 1]);
      else if (k === 'f' || k === 'F') toggleFullscreen();
      else if (k === 'Escape' && document.body.classList.contains('presentation')) togglePresentation('');
    });
    if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) document.body.classList.add('reduced-motion');
    let rz = null;
    window.addEventListener('resize', () => { if (rz) cancelAnimationFrame(rz); rz = requestAnimationFrame(() => { rz = null; render(); }); });
  }

  // keys that belong to the focused element: Space/Enter activate a focused button or link natively (exactly once, no
  // extra global playback); a select, text field or editable area keeps every key; the day slider keeps its arrows,
  // Home, End and Page keys. Shortcuts still work when focus is on the page or on a control that ignores the key.
  const RANGE_KEYS = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End', 'PageUp', 'PageDown'];
  function keyIsNative(tg, k) {
    const tag = tg && tg.tagName;
    if (!tag) return false;
    if (tag === 'SELECT' || tag === 'TEXTAREA' || tg.isContentEditable) return true;
    if (tag === 'INPUT') return tg.type === 'range' ? RANGE_KEYS.indexOf(k) >= 0 : true;
    if (tag === 'BUTTON' || tag === 'A' || tag === 'SUMMARY') return k === ' ' || k === 'Enter' || k === 'Spacebar';
    return false;
  }

  // ------------------------------------------------------------------ URL parameters (for screenshots and direct links)
  // Revision 1 (m4): the day parameter is accepted only as an integer 1-30 written with digits; anything else (0, 31,
  // 1.5, NaN, Infinity, empty, text) is ignored and the default day 1 stays.
  function parseDayParam(text) {
    if (typeof text !== 'string' || !/^[0-9]{1,2}$/.test(text)) return null;
    const n = Number(text);
    return Number.isInteger(n) && n >= 1 && n <= DAYS ? n - 1 : null;
  }
  function applyHash() {
    const p = new URLSearchParams(location.hash.replace(/^#/, ''));
    const g = (k) => p.get(k);
    if (g('scenario') && SCEN[g('scenario')]) S.scenario = g('scenario');
    if (g('policy') && POL[g('policy')]) S.policy = g('policy');
    if (g('seed') && DATA.evaluation_seeds.indexOf(Number(g('seed'))) >= 0) S.seed = Number(g('seed'));
    if (g('ts') && DATA.training_seeds.indexOf(Number(g('ts'))) >= 0) { S.ts = Number(g('ts')); S.cmpTs = S.ts; }
    if (g('cmp') && POL[g('cmp')]) S.cmpPolicy = g('cmp');
    if (g('cts') && DATA.training_seeds.indexOf(Number(g('cts'))) >= 0) { S.cmpTs = Number(g('cts')); S.cmpTsLinked = false; }
    const dayParam = p.has('day') ? parseDayParam(g('day')) : null;
    if (dayParam !== null) S.day = dayParam;
    document.body.setAttribute('data-day-param', !p.has('day') ? 'none' : dayParam === null ? 'ignored' : 'accepted');
    if (g('speed') && [0.5, 1, 2, 4].indexOf(Number(g('speed'))) >= 0) S.speed = Number(g('speed'));
    if (g('metric') && DATA.research.metrics.indexOf(g('metric')) >= 0) S.metric = g('metric');
    if (g('motion') === 'reduced') document.body.classList.add('reduced-motion');
    if (g('presentation') === '1') document.body.classList.add('presentation');
    return { tab: TABS.indexOf(g('tab')) >= 0 ? g('tab') : 'overview', selftest: p.has('selftest'), lightbox: g('figure') };
  }

  // ------------------------------------------------------------------ self-test (runs in the real page: #selftest)
  async function selfTest() {
    const out = [];
    const T = (name, pass, detail) => out.push({ test: name, passed: !!pass, detail: detail === undefined ? null : detail });
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    const sel = (id, val) => { const s = $(id); s.value = String(val); s.dispatchEvent(new Event('change', { bubbles: true })); };
    const key = (k) => document.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true }));
    const visible = (id) => !$(id).hidden && $(id).getBoundingClientRect().height > 0;
    try {
      T('defaults: normal, Q-Learning, seed 30000, training seed 11, day 1, comparison balanced_full, x1, paused, Overview',
        S.scenario === 'normal' && S.policy === 'qlearning' && S.seed === 30000 && S.ts === 11 && S.day === 0 && S.cmpPolicy === 'balanced_full' && S.speed === 1 && !S.playing && S.tab === 'overview' && $('pb-day').textContent.indexOf('Day 1') === 0,
        { scenario: S.scenario, policy: S.policy, seed: S.seed, ts: S.ts, day: S.day, cmp: S.cmpPolicy, speed: S.speed, playing: S.playing });
      const nRec = DATA.episodes.reduce((a, e) => a + e.daily[0].length, 0);
      T('dataset: 640 episodes and 19,200 daily records', DATA.episodes.length === 640 && nRec === 19200, { episodes: DATA.episodes.length, records: nRec });
      let maxU = 0, maxG = 0, maxStoredU = 0, maxStoredG = 0;
      DATA.episodes.forEach((e) => {
        let u = 0, g = 0;
        col(e, 'reward').forEach((r, i) => {
          u += r; g += Math.pow(GAMMA, i) * r;
          maxStoredU = Math.max(maxStoredU, Math.abs(u - v(e, 'cumulative_undiscounted', i)));
          maxStoredG = Math.max(maxStoredG, Math.abs(g - v(e, 'cumulative_discounted', i)));
        });
        maxU = Math.max(maxU, Math.abs(u - e.summary.undiscounted_return));
        maxG = Math.max(maxG, Math.abs(g - e.summary.discounted_return_ref));
      });
      T('cumulative returns recomputed in the browser from the daily rewards equal the stored values and the episode summaries (tolerance 1e-9)',
        maxU < 1e-9 && maxG < 1e-9 && maxStoredU < 1e-9 && maxStoredG < 1e-9, { max_diff_undiscounted_day30: maxU, max_diff_discounted_day30: maxG, max_diff_vs_stored_cumulative_undiscounted: maxStoredU, max_diff_vs_stored_cumulative_discounted: maxStoredG });
      for (const tab of TABS) {
        $('tabbtn-' + tab).click();
        await sleep(30);
        T('tab ' + tab + ' opens', S.tab === tab && visible('tab-' + tab) && TABS.every((o) => o === tab || $('tab-' + o).hidden));
      }
      $('tabbtn-overview').click();
      // every selectable combination resolves to its own recorded episode
      let combos = 0, bad = [];
      for (const sc of DATA.scenarios) {
        sel('sel-scenario', sc.id);
        for (const p of POLICIES) {
          sel('sel-policy', p.id);
          const tss = p.kind === 'rl' ? DATA.training_seeds : [null];
          for (const ts of tss) {
            if (ts !== null) sel('sel-ts', ts);
            for (const sd of DATA.evaluation_seeds) {
              sel('sel-seed', sd);
              combos++;
              const e = leftEp();
              const ok = e.scenario === sc.id && e.policy_id === p.id && e.evaluation_seed === sd && (ts === null ? e.training_seed === null : e.training_seed === ts) &&
                $('sel-ts').disabled === (p.kind !== 'rl') && S.day === 0 && $('identity-line').textContent.indexOf(p.label) >= 0;
              if (!ok) bad.push(e.key);
            }
          }
        }
      }
      T('all 4 scenarios x 8 policies x training seeds x 10 evaluation seeds selectable (640 combinations), training seed disabled for baselines', combos === 640 && !bad.length, { combinations: combos, failures: bad.slice(0, 5) });
      sel('sel-scenario', 'normal'); sel('sel-policy', 'qlearning'); sel('sel-ts', 11); sel('sel-seed', 30000);
      // playback
      setSpeed(4);
      $('btn-play').click();
      await sleep(700);
      const dPlaying = S.day;
      T('play advances days (x4) and runs one loop only', S.playing && dPlaying >= 2 && loops <= 1, { day: dPlaying, loops: loops });
      $('btn-play').click();
      const dPaused = S.day;
      await sleep(800);
      T('pause stops the replay', !S.playing && S.day === dPaused && loops === 0, { day: S.day });
      $('btn-play').click(); $('btn-play').click(); $('btn-play').click();
      T('repeated play/pause never creates parallel loops', loops <= 1, { loops: loops });
      pause();
      $('btn-restart').click();
      T('restart returns to day 1, paused', S.day === 0 && !S.playing && $('pb-day').textContent.indexOf('Day 1 ') === 0);
      $('btn-next').click(); $('btn-next').click(); $('btn-prev').click();
      T('next and previous day', S.day === 1 && $('pb-day').textContent.indexOf('Day 2 ') === 0);
      const sl = $('day-slider'); sl.value = '17'; sl.dispatchEvent(new Event('input', { bubbles: true }));
      T('timeline slider sets the day (slider 17 = day index 16)', S.day === 16 && $('pb-day').textContent.indexOf('Day 17 ') === 0);
      for (const sp of [0.5, 1, 2, 4]) {
        document.querySelector('.speed[data-speed="' + sp + '"]').click();
        restart();
        const t0 = performance.now();
        play();
        await sleep(1000 / sp * 2 + 1000 / sp * 0.5);
        const d = S.day, el = performance.now() - t0;
        pause();
        T('speed x' + sp + ': ' + (1000 / sp) + ' ms per day', S.speed === sp && d === 2 && document.querySelector('.speed[data-speed="' + sp + '"]').getAttribute('aria-pressed') === 'true', { day_after: d, elapsed_ms: Math.round(el) });
      }
      setSpeed(4); setDay(27); play();
      await sleep(1000);
      T('playback stops at day 30, no new episode starts, metrics stay shown', S.day === DAYS - 1 && !S.playing && loops === 0 && $('pb-day').textContent.indexOf('Day 30 ') === 0 && $('kpis').textContent.length > 20);
      play();
      await sleep(400);
      T('play at day 30 does not restart automatically', S.day === DAYS - 1 && !S.playing);
      restart(); play(); await sleep(300);
      sel('sel-scenario', 'drought');
      T('changing the scenario stops playback and resets to day 1', !S.playing && S.day === 0 && loops === 0);
      play(); await sleep(300); sel('sel-policy', 'sarsa');
      T('changing the policy stops playback and resets to day 1', !S.playing && S.day === 0);
      play(); await sleep(300); sel('sel-seed', 30040);
      T('changing the evaluation seed stops playback and resets to day 1', !S.playing && S.day === 0);
      play(); await sleep(300); sel('sel-ts', 13);
      T('changing the training seed stops playback and resets to day 1', !S.playing && S.day === 0);
      setSpeed(1);
      // keyboard
      key(' '); const kp = S.playing; key(' ');
      key('ArrowRight'); key('ArrowRight'); key('ArrowLeft');
      const kd = S.day; key('Home'); const kh = S.day; key('End'); const ke = S.day;
      key('3'); const kt = S.tab; key('1');
      T('keyboard: Space play/pause, arrows, Home, End, 1-4 tabs', kp && !S.playing && kd === 1 && kh === 0 && ke === 29 && kt === 'inspector' && S.tab === 'overview');
      // fullscreen or fallback
      const pres0 = document.body.classList.contains('presentation');
      $('btn-fullscreen').click();
      await sleep(300);
      const fsOk = !!document.fullscreenElement || document.body.classList.contains('presentation') !== pres0;
      T('fullscreen button: Fullscreen API or presentation-mode fallback', fsOk, { fullscreen_api: !!document.fullscreenElement, presentation_mode: document.body.classList.contains('presentation') });
      if (document.fullscreenElement) await document.exitFullscreen(); else if (document.body.classList.contains('presentation') !== pres0) togglePresentation('');
      // day numbering
      restart();
      const n1 = OV.net.dayText.textContent; setDay(29); const n30 = OV.net.dayText.textContent;
      T('day numbering shown 1-30 (index 0 = Day 1, index 29 = Day 30)', n1 === 'DAY 1 / 30' && n30 === 'DAY 30 / 30' && $('pb-day').textContent.indexOf('Day 30') === 0);
      // zero allocation -> no flow; positive -> flow
      let zeroCase = null, posCase = null;
      for (const e of DATA.episodes) {
        for (let t = 0; t < DAYS && (!zeroCase || !posCase); t++) {
          if (!zeroCase && v(e, 'irrigation_A', t) === 0) zeroCase = [e, t];
          if (!posCase && v(e, 'irrigation_A', t) > 1) posCase = [e, t];
        }
        if (zeroCase && posCase) break;
      }
      const showCase = (c) => { sel('sel-scenario', c[0].scenario); sel('sel-policy', c[0].policy_id); if (c[0].training_seed) sel('sel-ts', c[0].training_seed); sel('sel-seed', c[0].evaluation_seed); setDay(c[1]); };
      let zeroOk = null;
      if (zeroCase) { showCase(zeroCase); zeroOk = OV.net.pipes.farmA.flow.classList.contains('off') && OV.net.pipes.farmA.core.classList.contains('off'); }
      showCase(posCase);
      const posOk = !OV.net.pipes.farmA.flow.classList.contains('off');
      T('zero allocation shows no flow; a positive allocation shows flow', (zeroOk === null || zeroOk) && posOk, { zero_case: zeroCase ? zeroCase[0].key + ' day ' + (zeroCase[1] + 1) : 'none in the dataset', positive_case: posCase[0].key + ' day ' + (posCase[1] + 1) });
      // shortfall display
      let shortCase = null;
      for (const e of DATA.episodes) { for (let t = 0; t < DAYS; t++) if (v(e, 'essential_shortfall_A', t) > 1) { shortCase = [e, t]; break; } if (shortCase) break; }
      if (shortCase) {
        showCase(shortCase);
        const st = OV.net.towns.A.status;
        T('essential shortfall shown with warning icon, label and value', st.getAttribute('data-status') === 'warn' && st.textContent.indexOf(fmt(v(shortCase[0], 'essential_shortfall_A', shortCase[1]))) >= 0 && $('kpis').querySelector('.kpi.alert') !== null,
          { case: shortCase[0].key + ' day ' + (shortCase[1] + 1), text: st.textContent });
      } else T('essential shortfall shown with warning icon, label and value', false, 'no shortfall case found');
      // terminal reward in the inspector
      sel('sel-scenario', 'normal'); sel('sel-policy', 'qlearning'); sel('sel-ts', 11); sel('sel-seed', 30000);
      setTab('inspector'); setDay(29);
      const termTxt = document.querySelector('[data-terminal]').textContent, termVal = fmt(v(leftEp(), 'r_terminal', 29), 3);
      const bar30 = document.querySelector('[data-component="r_terminal"] .rw-val').textContent;
      setDay(0);
      const term0 = document.querySelector('[data-terminal]').textContent;
      T('terminal reward shown on day 30 only, with its recorded value', termTxt === termVal && Math.abs(v(leftEp(), 'r_terminal', 29)) > 0.1 && term0 === fmt(0, 3) && bar30.replace('+', '') === fmt(v(leftEp(), 'r_terminal', 29), 4), { day30: termTxt, day1: term0 });
      // missing data for baselines
      sel('sel-policy', 'heuristic_rule');
      const si = document.querySelector('[data-state-index]').textContent;
      T('baseline: training seed disabled, state index and coverage shown as N/A', $('sel-ts').disabled && si === 'N/A' && $('insp-coverage').textContent.indexOf('N/A') >= 0 && $('identity-line').textContent.indexOf('rule-based baseline') >= 0);
      sel('sel-policy', 'qlearning');
      const si2 = document.querySelector('[data-state-index]').textContent;
      T('RL: state index shown from the data', si2 === 's = ' + v(leftEp(), 'state_index', 0));
      // comparison synchronisation: RL vs baseline, RL vs RL, baseline vs baseline
      setTab('compare');
      const pairs = [['qlearning', 11, 'balanced_full', null], ['qlearning', 12, 'sarsa', 14], ['urban_full', null, 'myopic_greedy', null], ['sarsa', 15, 'sarsa', 15]];
      for (const [lp, lts, rp, rts] of pairs) {
        sel('sel-policy', lp); if (lts) sel('sel-ts', lts);
        sel('sel-cmp-policy', rp); if (rts) sel('sel-cmp-ts', rts);
        setSpeed(4); play(); await sleep(900); pause();
        const L = leftEp(), R = rightEp(), d = S.day;
        const same = L.scenario === R.scenario && L.evaluation_seed === R.evaluation_seed && $('cmp-left-label').dataset.day === String(d) && $('cmp-right-label').dataset.day === String(d) &&
          CMP.l.dayText.textContent === CMP.r.dayText.textContent && CMP.l.dayText.textContent === 'DAY ' + (d + 1) + ' / 30';
        const delta = Number($('cmp-table').querySelectorAll('tbody tr')[0].children[3].textContent.replace(MINUS, '-').replace(/[+,]/g, ''));
        const expect = Number(fmt(v(L, 'storage_after', d) - v(R, 'storage_after', d), 1).replace(MINUS, '-').replace(/,/g, ''));
        T('comparison synchronised: ' + lp + (lts ? ' seed ' + lts : '') + ' vs ' + rp + (rts ? ' seed ' + rts : ''), same && R.policy_id === rp && (rts === null || R.training_seed === rts) && $('sel-cmp-ts').disabled === (rts === null) && delta === expect, { day: d + 1, left: L.key, right: R.key });
        S.cmpTsLinked = true;
      }
      sel('sel-policy', 'qlearning'); sel('sel-ts', 11); sel('sel-cmp-policy', 'balanced_full'); setSpeed(1);
      // research
      setTab('research');
      const cards = document.querySelectorAll('#res-grid .res-card');
      const ranksOk = Array.from(cards).every((c) => c.querySelectorAll('svg text').length > 8);
      T('Research Results: four scenario panels (8 policies each), paired table, conclusions, 7 figures', cards.length === 4 && ranksOk && document.querySelectorAll('#res-paired tbody tr').length === 12 && document.querySelectorAll('.conclusions li').length === DATA.research.conclusions.length && document.querySelectorAll('#res-gallery .thumb').length === 7 && FIGS.length === 7);
      S.metric = 'final_mean_health'; drawResearch();
      const hb = DATA.research.summary.find((b) => b.metric === 'final_mean_health' && b.scenario === 'heatwave');
      const basesZero = hb.rows.filter((r) => r.kind === 'baseline').every((r) => r.mean === 0);
      const rlPos = hb.rows.filter((r) => r.kind === 'rl').every((r) => r.mean > 0);
      const hcard = document.querySelector('#res-grid .res-card[data-scenario="heatwave"]');
      const sarsaShown = fmt(hb.rows.find((r) => r.policy_id === 'sarsa').mean, forestRange(hb).valDec);
      T('heatwave final crop health shown near zero, never rounded to 0 (baselines exactly 0, RL means > 0 in the data)',
        basesZero && rlPos && hcard.querySelector('[data-near-zero]') !== null && hcard.textContent.indexOf(sarsaShown) >= 0 && /[1-9]/.test(sarsaShown), { sarsa_mean_shown: sarsaShown });
      S.metric = 'discounted_return_ref'; drawResearch();
      document.querySelector('#res-gallery .thumb').click();
      try { await $('lb-img').decode(); } catch (err) { /* reported through naturalWidth below */ }
      const lbOpen = !$('lightbox').hidden && $('lb-img').naturalWidth > 0;
      key('Escape');
      T('figure gallery opens the full-size view and closes with Esc', lbOpen && $('lightbox').hidden);
      setTab('overview');
      const flowEl = OV.net.pipes.townA.flow;
      const hadRM = document.body.classList.contains('reduced-motion');
      const osRM = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
      document.body.classList.remove('reduced-motion');
      const animOn = getComputedStyle(flowEl).animationName;
      document.body.classList.add('reduced-motion');
      const animOff = getComputedStyle(flowEl).animationName, transOff = getComputedStyle(OV.net.water).transitionDuration;
      if (!hadRM) document.body.classList.remove('reduced-motion');
      T('reduced motion: continuous flow animation and transitions switched off', (animOn === 'flow' || osRM) && animOff === 'none' && /^0s/.test(transOff), { normal: animOn, reduced: animOff, transition: transOff, os_prefers_reduced_motion: osRM });
      setTab('research');
      const imgs = Array.from(document.images).filter((im) => im.getAttribute('src'));
      T('all images are embedded data URIs', imgs.every((im) => im.src.indexOf('data:') === 0), { images: imgs.length });
      const res = performance.getEntriesByType('resource').filter((r) => /^https?:/i.test(r.name));
      T('no network requests', res.length === 0, { network_resources: res.map((r) => r.name) });
      // ---------------------------------------------------------------- Revision 1 checks (added after the original 43)
      setTab('compare'); sel('sel-scenario', 'normal'); sel('sel-seed', 30000);
      const myoCase = (lp, rp) => {
        sel('sel-policy', lp); if (isRL(lp)) sel('sel-ts', 11); sel('sel-cmp-policy', rp);
        const box = $('cmp-disclosure'), n = box.querySelector('[data-myopic-note]');
        return { shown: !box.hidden && !!n && n.getBoundingClientRect().height > 0 && box.textContent.indexOf(MYOPIC_NOTE) >= 0, sides: n ? n.getAttribute('data-sides') : null };
      };
      const mL = myoCase('myopic_greedy', 'balanced_full'), mR = myoCase('qlearning', 'myopic_greedy'), mB = myoCase('myopic_greedy', 'myopic_greedy'), mN = myoCase('qlearning', 'balanced_full');
      T('m2: myopic_greedy disclosure visible in Policy Comparison when it is the left, the right or both sides, and absent otherwise',
        mL.shown && mL.sides === 'L' && mR.shown && mR.sides === 'R' && mB.shown && mB.sides === 'LR' && !mN.shown && $('cmp-disclosure').hidden, { left: mL, right: mR, both: mB, neither: mN });
      setTab('research');
      const myoRes = Array.from(document.querySelectorAll('#tab-research [data-myopic-note]'));
      T('m2: myopic_greedy disclosure visible in Research Results next to the results and below the paired-comparison table',
        myoRes.length >= 2 && myoRes.every((n) => n.getBoundingClientRect().height > 0 && n.textContent.indexOf(MYOPIC_NOTE) >= 0) && $('res-paired').querySelector('[data-myopic-note]') !== null, { notes: myoRes.length });
      const avNote = document.querySelector('#tab-research [data-avoidable-note]');
      T('M2: avoidable essential shortfall explained in Research Results (definition, counterfactual not a baseline, not causal proof, daily values summed over the episode)',
        !!avNote && avNote.getBoundingClientRect().height > 0 && avNote.textContent.indexOf(AVOIDABLE_NOTE) >= 0 && avNote.textContent.indexOf('summed over the 30 days') >= 0);
      const ciCases = [[0.000223, '0.0002'], [-0.000223, MINUS + '0.0002'], [0, '0.000'], [-0, '0.000'], [3e-7, '3.00e' + MINUS + '7'], [-3e-7, MINUS + '3.00e' + MINUS + '7'], [0.0123, '0.012'], [-1.23456, MINUS + '1.235'], [0.0004, '0.0004']];
      const ciBad = ciCases.filter(([x, s]) => fmtCI(x, 3) !== s).map(([x, s]) => [x, fmtCI(x, 3), s]);
      S.pairedScenario = 'drought'; drawResearch();
      const pr = DATA.research.paired_primary.find((p) => p.scenario === 'drought' && p.left === 'sarsa' && p.right === 'heuristic_rule');
      const prCell = document.querySelector('#res-paired tr[data-pair="sarsa|heuristic_rule"] [data-ci95]');
      const boundsOk = DATA.research.paired_primary.every((p) => ['ci95_low', 'ci95_high', 'bonferroni_low', 'bonferroni_high'].every((k) => p[k] === 0 || /[1-9]/.test(fmtCI(p[k], 3))));
      T('m1: interval bounds near zero keep sign and value (drought SARSA vs heuristic_rule lower 95 % bound −0.0002, not 0.000); exact 0 stays 0; no 95 % or Bonferroni bound of the 48 is shown as 0',
        !ciBad.length && pr.ci95_low < 0 && pr.ci95_low > -0.001 && !!prCell && prCell.textContent.indexOf('[' + MINUS + '0.0002,') === 0 && boundsOk, { format_failures: ciBad, shown: prCell ? prCell.textContent : null, raw_lower_bound: pr.ci95_low });
      S.pairedScenario = null; drawResearch();
      setTab('inspector');
      const stNote = document.querySelector('[data-state-note]');
      T('m3: Decision Inspector: full state has continuous and discrete components; the tabular state is a lossy encoding of the recorded observation',
        !!stNote && stNote.textContent.indexOf('contains both continuous and discrete components') >= 0 && stNote.textContent.indexOf('lossy encoding of the recorded observation') >= 0 && $('tab-inspector').textContent.indexOf('is continuous.') < 0);
      const dayCases = [['1', 0], ['30', 29], ['07', 6], ['0', null], ['31', null], ['1.5', null], ['NaN', null], ['Infinity', null], ['', null], ['abc', null], [' 5', null], ['-1', null], ['1e1', null], [null, null]];
      const dayBad = dayCases.filter(([s, d]) => parseDayParam(s) !== d);
      T('m4: URL day accepted only as an integer 1-30 (1 and 30 accepted; 0, 31, 1.5, NaN, Infinity, empty and text rejected)', !dayBad.length, { failures: dayBad });
      setTab('overview'); restart();
      const fire = (node, k) => node.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true }));
      const p0 = S.playing, d0 = S.day, sc0 = S.scenario;
      const notPrevented = [fire($('btn-next'), ' '), fire($('btn-next'), 'Enter'), fire($('tabbtn-compare'), ' '), fire($('day-slider'), 'ArrowRight'), fire($('sel-scenario'), 'ArrowDown')];
      const untouched = S.playing === p0 && S.day === d0 && S.tab === 'overview' && S.scenario === sc0;
      fire(document.body, ' '); const bodyPlays = S.playing; fire(document.body, ' ');
      T('m5 (handler, synthetic events): Space/Enter on a button, arrows on the slider and keys on a select are left to the control (no global action, not prevented); Space on the page still toggles playback',
        notPrevented.every(Boolean) && untouched && bodyPlays && !S.playing, { not_prevented: notPrevented, state_untouched: untouched, page_space_plays: bodyPlays });
      // m6: reservoir labels; cases chosen by display condition only (the heatwave screenshot state, the highest and the
      // lowest start-of-day availability in the dataset), never by policy performance
      const rect = (n) => n.getBoundingClientRect();
      const hit = (a, b) => !(a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top);
      let hi = null, lo = null;
      DATA.episodes.forEach((e) => col(e, 'available').forEach((a, t) => { if (!hi || a > v(hi[0], 'available', hi[1])) hi = [e, t]; if (!lo || a < v(lo[0], 'available', lo[1])) lo = [e, t]; }));
      const hw = [episode('heatwave', 'sarsa', 11, 30000), 19];
      const hadRM6 = document.body.classList.contains('reduced-motion');
      document.body.classList.add('reduced-motion'); // positions are read without transitions
      const netCheck = (N, tag) => {
        const a = rect(N.availText), s = rect(N.storeLine), f = rect(N.fillText), sh = rect(N.tankShell);
        return { net: tag, ok: a.width > 0 && !hit(a, s) && !hit(a, f) && a.top >= sh.top && a.bottom <= sh.bottom && s.top >= sh.bottom && f.top >= s.top, available: N.availText.textContent, storage: N.storeLine.textContent };
      };
      const r6 = [];
      for (const c of [hw, hi, lo]) {
        showCase(c);
        const chk = netCheck(OV.net, 'overview ' + c[0].key + ' day ' + (c[1] + 1));
        chk.values_shown = OV.net.availText.textContent.indexOf(fmt(v(c[0], 'available', c[1]))) >= 0 && OV.net.storeBig.textContent === fmt(v(c[0], 'storage_after', c[1]));
        r6.push(chk);
      }
      setTab('compare');
      for (const c of [hw, hi, lo]) { showCase(c); sel('sel-cmp-policy', 'balanced_full'); r6.push(netCheck(CMP.l, 'compare L ' + c[0].key)); r6.push(netCheck(CMP.r, 'compare R')); }
      if (!hadRM6) document.body.classList.remove('reduced-motion');
      T('m6: reservoir labels never overlap: start-of-day availability inside the tank on its line, end-of-day storage and capacity below the tank (heatwave state, highest and lowest availability; Overview and both Comparison networks)',
        r6.every((x) => x.ok && x.values_shown !== false), r6);
      const netScale = rect(CMP.l.svg).width / 1000;
      T('m8: Comparison networks drawn at a readable scale (at least 0.6 of the design size at this window size)', netScale >= 0.6 && Math.abs(rect(CMP.r.svg).width / 1000 - netScale) < 0.01, { scale: +netScale.toFixed(3), window: [innerWidth, innerHeight] });
      setTab('overview'); sel('sel-scenario', 'normal'); sel('sel-policy', 'qlearning'); sel('sel-ts', 11); sel('sel-seed', 30000); sel('sel-cmp-policy', 'balanced_full'); restart();
      const hs = [OV.cS, OV.cH, OV.cR].map((K) => ({ viewbox_height: K.H, host_px: K.host.clientHeight, y_ticks: K.grid.querySelectorAll('text[text-anchor="end"]').length }));
      const shortScreen = innerHeight <= 820; // where the m7 rule applies; taller windows keep the original layout
      T('m7: Overview charts: on short screens (height <= 820 px) a usable height with three y ticks and vertical scrolling; on taller screens the original one-screen layout is kept',
        shortScreen ? hs.every((h) => h.viewbox_height >= 84 && h.host_px >= 80 && h.y_ticks >= 3) : hs.every((h) => h.host_px >= 56 && h.y_ticks >= 2) && $('tab-overview').scrollHeight <= $('tab-overview').parentElement.clientHeight + 2,
        { short_screen_rule: shortScreen, charts: hs, window: [innerWidth, innerHeight] });
      T('no browser errors during the session', ERRORS.length === 0, ERRORS.slice(0, 5));
    } catch (err) {
      T('self-test ran without exceptions', false, String(err && err.stack || err));
    }
    const passed = out.every((r) => r.passed);
    const report = { passed: passed, tests: out.length, failed: out.filter((r) => !r.passed).length, results: out,
      timing: { ready_ms: Math.round(READY_MS), user_agent: navigator.userAgent },
      memory: performance.memory ? { used_js_heap_mb: +(performance.memory.usedJSHeapSize / 1048576).toFixed(1), total_js_heap_mb: +(performance.memory.totalJSHeapSize / 1048576).toFixed(1) } : null,
      errors: ERRORS.slice() };
    $('selftest-output').textContent = JSON.stringify(report);
    document.title = 'SELFTEST:' + (passed ? 'PASS' : 'FAIL');
    return report;
  }

  // ------------------------------------------------------------------ start
  let READY_MS = 0;
  function init() {
    const h = applyHash();
    initSelectors();
    initControls();
    setAnimSpeed();
    setTab(h.tab);
    READY_MS = performance.now() - T_START;
    document.body.setAttribute('data-ready-ms', String(Math.round(READY_MS)));
    document.body.setAttribute('data-errors', String(ERRORS.length));
    if (h.lightbox !== null && h.lightbox !== undefined && h.tab === 'research') openLightbox(Number(h.lightbox) || 0);
    if (h.selftest) setTimeout(selfTest, 50);
  }
  init();
})();
