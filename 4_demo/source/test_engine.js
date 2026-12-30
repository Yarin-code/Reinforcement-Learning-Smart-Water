/* Checks engine.js against the months recorded with the Python project:  node test_engine.js */
const fs = require('fs'), path = require('path'), SW = require('./engine.js'), read = (f) => JSON.parse(fs.readFileSync(path.join(__dirname, f), 'utf8'));
const agents = SW.loadAgents(read('agents.json')), data = read('months.json'); let values = 0, worst = 0, decisions = 0, wrong = 0, ties = 0, qWorst = 0;
const see = (a, b) => { values++; worst = Math.max(worst, Math.abs(a - b)); };
for (const m of data.months) for (const id in m.runs) {
  const rec = m.runs[id], learned = !!rec.q, live = SW.policy(id, agents), run = SW.play(m, live, rec.action_id); see(run.score, rec.return);
  run.days.forEach((d, t) => {
    const r = d.result;
    [[d.obs.available, 'available'], [r.storage, 'storage_after'], [r.householdShortfall, 'essential_unmet'], [r.optional[0], 'optional_alloc_A'], [r.optional[1], 'optional_alloc_B'], [r.irrigation[0], 'irrigation_A'], [r.irrigation[1], 'irrigation_B'],
      [r.soil[0], 'soil_after_A'], [r.soil[1], 'soil_after_B'], [r.health[0], 'health_after_A'], [r.health[1], 'health_after_B'], [r.stress[0], 'stress_A'], [r.stress[1], 'stress_B'], [r.reward, 'reward']].forEach(([x, k]) => see(x, rec[k][t]));
    if (learned) rec.q[t].forEach((x, a) => { qWorst = Math.max(qWorst, Math.abs(x - d.q[a])); });
    if (id !== 'random_policy') {                                                  // the random rule cannot be repeated
      const a = live.act(d.obs, m); decisions++;
      if (a !== rec.action_id[t]) { const tie = learned ? d.q[a] === d.q[rec.action_id[t]] : Math.abs(SW.simulateDay(d.obs, a).reward - rec.reward[t]) < 1e-9; tie ? ties++ : wrong++; }
    }
  });
}
const ok = worst < 1e-6 && wrong === 0 && qWorst < 1e-4;
console.log(`${data.months.length} months, ${values} values: largest difference ${worst.toExponential(1)}; ${decisions} decisions: ${wrong} different, ${ties} equal-value ties; action values within ${qWorst.toExponential(1)}`);
console.log(ok ? 'PASS' : 'FAIL'); process.exit(ok ? 0 : 1);
