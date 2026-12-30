"""Q-Learning and SARSA correctness (SPEC §7, Phase 3 gate)."""

from __future__ import annotations

import numpy as np
import pytest

from smartwater.agents import (
    EpsilonSchedule,
    GreedyAgentPolicy,
    QLearningAgent,
    SarsaAgent,
    load_agent,
)
from smartwater.environment import WaterEnv
from smartwater.evaluate import evaluate_policies
from smartwater.state_encoding import n_states
from smartwater.train import train_agent


# --------------------------------------------------------------------------- hand-computed updates


def test_qlearning_toy_update():
    agent = QLearningAgent(n_states=2, n_actions=2, alpha=0.5, gamma=0.9, seed=1)
    agent.q[1] = [1.0, 3.0]
    error = agent.update(state=0, action=1, reward=2.0, next_state=1, done=False)
    # target = 2 + 0.9 * max(1, 3) = 4.7; Q = 0 + 0.5 * (4.7 - 0) = 2.35
    assert error == pytest.approx(4.7)
    assert agent.q[0, 1] == pytest.approx(2.35)
    # Second update from the new value: target 4.7, Q = 2.35 + 0.5 * (4.7 - 2.35) = 3.525
    agent.update(0, 1, 2.0, 1, False)
    assert agent.q[0, 1] == pytest.approx(3.525)
    assert agent.q[0, 0] == 0.0 and list(agent.q[1]) == [1.0, 3.0]  # nothing else touched


def test_sarsa_toy_update():
    agent = SarsaAgent(n_states=2, n_actions=2, alpha=0.5, gamma=0.9, seed=1)
    agent.q[1] = [1.0, 3.0]
    # SARSA backs up the action actually chosen next (a' = 0), not the max.
    agent.update(state=0, action=1, reward=2.0, next_state=1, done=False, next_action=0)
    assert agent.q[0, 1] == pytest.approx(0.5 * (2.0 + 0.9 * 1.0))  # 1.45
    with pytest.raises(ValueError):
        agent.update(0, 1, 2.0, 1, False)  # missing next action


@pytest.mark.parametrize("cls", [QLearningAgent, SarsaAgent])
def test_terminal_bootstrap_zero(cls):
    agent = cls(n_states=2, n_actions=2, alpha=1.0, gamma=0.99, seed=1)
    agent.q[1] = [1000.0, 1000.0]  # would dominate the target if bootstrapped
    agent.update(0, 0, 5.0, next_state=1, done=True, next_action=0)
    assert agent.q[0, 0] == pytest.approx(5.0)
    agent.update(0, 1, -2.0, next_state=None, done=True)
    assert agent.q[0, 1] == pytest.approx(-2.0)


# --------------------------------------------------------------------------- toy MDP: on- vs off-policy


def _run_toy(agent, episodes: int, epsilon: float) -> None:
    """Two-step episodic MDP.

    state 0: action 0 -> terminal, r = 1;  action 1 -> state 1, r = 0
    state 1: action 0 -> terminal, r = 10; action 1 -> terminal, r = 0
    """
    sarsa = isinstance(agent, SarsaAgent)
    for _ in range(episodes):
        s, a = 0, agent.select_action(0, epsilon)
        while True:
            if s == 0 and a == 0:
                agent.update(0, 0, 1.0, None, True)
                break
            if s == 0 and a == 1:
                a2 = agent.select_action(1, epsilon)
                if sarsa:
                    agent.update(0, 1, 0.0, 1, False, a2)
                else:
                    agent.update(0, 1, 0.0, 1, False)
                s, a = 1, a2
                continue
            agent.update(1, a, 10.0 if a == 0 else 0.0, None, True)
            break


def test_toy_mdp_qlearning_learns_optimal_values():
    agent = QLearningAgent(2, 2, alpha=0.01, gamma=0.9, seed=3)
    _run_toy(agent, 40000, epsilon=0.3)
    # q*: Q(1,0)=10, Q(1,1)=0, Q(0,0)=1, Q(0,1)=0.9*10=9 (greedy target, independent of exploration)
    assert agent.q[1, 0] == pytest.approx(10.0, abs=0.05)
    assert agent.q[0, 0] == pytest.approx(1.0, abs=0.05)
    assert agent.q[0, 1] == pytest.approx(9.0, abs=0.3)
    assert int(np.argmax(agent.q[0])) == 1


def test_toy_mdp_sarsa_learns_epsilon_greedy_values():
    agent = SarsaAgent(2, 2, alpha=0.01, gamma=0.9, seed=3)
    _run_toy(agent, 40000, epsilon=0.3)
    # On-policy: in state 1 the eps-greedy policy picks the good action w.p. 1 - 0.3 + 0.15 = 0.85,
    # so Q(0,1) -> 0.9 * (0.85 * 10 + 0.15 * 0) = 7.65, clearly below Q-learning's 9.0.
    assert agent.q[1, 0] == pytest.approx(10.0, abs=0.05)
    assert agent.q[0, 1] == pytest.approx(7.65, abs=0.5)
    assert agent.q[0, 1] < 8.5


# --------------------------------------------------------------------------- exploration


def test_epsilon_schedule():
    s = EpsilonSchedule(0.5, 0.05, 0.8, 1000)
    assert s.decay_episodes == 800
    assert s.value(0) == pytest.approx(0.5)
    assert s.value(400) == pytest.approx(0.275)
    assert s.value(799) == pytest.approx(0.5 - 0.45 * 799 / 800)
    assert s.value(800) == s.value(999) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        EpsilonSchedule(0.05, 0.5, 0.8, 10)


def test_epsilon_zero_is_greedy_and_ties_are_random_but_seeded():
    agent = QLearningAgent(3, 4, 0.1, 0.9, seed=5)
    agent.q[0] = [0.0, 2.0, 1.0, -1.0]
    state_before = agent.rng.bit_generator.state
    assert all(agent.select_action(0, 0.0) == 1 for _ in range(200))
    assert agent.rng.bit_generator.state == state_before  # no exploratory draws at epsilon = 0
    # All-zero row: ties broken uniformly at random, not always action 0.
    picks = [agent.select_action(2, 0.0) for _ in range(4000)]
    counts = np.bincount(picks, minlength=4)
    assert counts.min() > 850
    other = QLearningAgent(3, 4, 0.1, 0.9, seed=5)
    assert [other.select_action(2, 0.0) for _ in range(4000)] == picks


# --------------------------------------------------------------------------- training on the water environment


def test_training_reproducible_and_counts(cfg):
    a = train_agent(cfg, "sarsa", episodes=60, training_seed=11)
    b = train_agent(cfg, "sarsa", episodes=60, training_seed=11)
    c = train_agent(cfg, "sarsa", episodes=60, training_seed=12)
    assert np.array_equal(a.agent.q, b.agent.q) and a.curve == b.curve
    assert not np.array_equal(a.agent.q, c.agent.q)
    assert np.isfinite(a.agent.q).all()
    assert a.agent.state_visits.sum() == a.agent.sa_visits.sum() == 60 * 30
    assert a.agent.updates == 60 * 30
    assert a.agent.q.shape == (n_states(cfg), 15)
    assert [r["env_seed"] for r in a.curve[:2]] == [11_000_000, 11_000_001]
    with pytest.raises(ValueError):
        train_agent(cfg, "qlearning", episodes=5, training_seed=99)  # not a configured training seed


class _SpyEnv(WaterEnv):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.executed: list[list[int]] = []

    def reset(self, seed, scenario="normal"):
        self.executed.append([])
        return super().reset(seed, scenario)

    def step(self, action_id):
        self.executed[-1].append(int(action_id))
        return super().step(action_id)


class _SpySarsa(SarsaAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.next_actions: list[int | None] = []

    def update(self, state, action, reward, next_state, done, next_action=None):
        self.next_actions.append(None if done else next_action)
        return super().update(state, action, reward, next_state, done, next_action)


def test_sarsa_uses_actual_next_action(cfg):
    env = _SpyEnv(cfg)
    agent = _SpySarsa(n_states(cfg), cfg.n_actions, 0.1, 0.97, seed=11)
    train_agent(cfg, "sarsa", episodes=20, training_seed=11, epsilon_start=0.9, epsilon_end=0.5, env=env, agent=agent)
    executed = [a for episode in env.executed for a in episode]
    assert len(executed) == len(agent.next_actions) == 20 * 30
    for t, nxt in enumerate(agent.next_actions):
        if nxt is not None:  # the action used in the SARSA target is the one executed next
            assert executed[t + 1] == nxt
        else:
            assert (t + 1) % 30 == 0  # only the last step of each episode is terminal


def test_qlearning_target_uses_max_not_next_action(cfg):
    run = train_agent(cfg, "qlearning", episodes=30, training_seed=11, epsilon_start=0.9, epsilon_end=0.9)
    agent = run.agent
    # Re-play one update by hand on the learned table.
    s, a, s2 = 3, 4, 5
    agent.q[s2] = np.arange(15, dtype=float)
    before = agent.q[s, a]
    agent.update(s, a, -1.0, s2, False)
    assert agent.q[s, a] == pytest.approx(before + agent.alpha * (-1.0 + agent.gamma * 14.0 - before))


def test_eval_does_not_train(cfg):
    run = train_agent(cfg, "qlearning", episodes=40, training_seed=11)
    agent = run.agent
    snapshot = (agent.q.copy(), agent.state_visits.copy(), agent.sa_visits.copy(), agent.updates)
    policy = GreedyAgentPolicy(cfg, agent, "q_test")
    res = evaluate_policies(cfg, {"q_test": policy}, "drought", [90000, 90001, 90002])
    assert np.array_equal(agent.q, snapshot[0])
    assert np.array_equal(agent.state_visits, snapshot[1]) and np.array_equal(agent.sa_visits, snapshot[2])
    assert agent.updates == snapshot[3]
    rl = [s for s in res.summaries if s["policy"] == "q_test"]
    assert len(rl) == 3 and all(0.0 <= s["unseen_state_rate"] <= 1.0 for s in rl)
    rows = [r for r in res.traces if r["policy"] == "q_test"]
    assert {"state_index", "state_seen_in_training", "action_tried_in_training"} <= set(rows[0])
    # Greedy evaluation is reproducible (seeded tie-breaking).
    again = evaluate_policies(cfg, {"q_test": GreedyAgentPolicy(cfg, agent, "q_test")}, "drought", [90000, 90001, 90002])
    assert [r["action_id"] for r in again.traces if r["policy"] == "q_test"] == [r["action_id"] for r in rows]


def test_mixed_trace_csv_roundtrip(cfg, tmp_path):
    """Regression: one streamed CSV holding baselines *and* an RL agent, recomputable from disk."""
    from smartwater.baselines import make_baselines
    from smartwater.evaluate import GzipCsvSink, read_trace_csv
    from smartwater.metrics import summarize_episode

    run = train_agent(cfg, "qlearning", episodes=20, training_seed=11)
    policies = {**make_baselines(cfg), "q": GreedyAgentPolicy(cfg, run.agent, "q")}
    sink = GzipCsvSink(tmp_path / "daily.csv.gz")
    res = evaluate_policies(cfg, policies, "normal", [90020, 90021], trace_sink=sink)
    sink.close()
    rows = read_trace_csv(tmp_path / "daily.csv.gz")
    by_episode: dict[tuple, list] = {}
    for r in rows:
        by_episode.setdefault((r["policy"], int(r["seed"])), []).append(r)
    for s in res.summaries:
        again = summarize_episode(by_episode[(s["policy"], s["seed"])], cfg)
        assert again["discounted_return_ref"] == pytest.approx(s["discounted_return_ref"])
        assert ("unseen_state_rate" in again) == (s["policy"] == "q")
        if s["policy"] == "q":
            assert again["unseen_state_rate"] == pytest.approx(s["unseen_state_rate"])


def test_coverage_counts_match_unseen_flags(cfg):
    run = train_agent(cfg, "sarsa", episodes=30, training_seed=12)
    policy = GreedyAgentPolicy(cfg, run.agent, "s_test")
    res = evaluate_policies(cfg, {"s_test": policy}, "heatwave", [90010])
    for r in (r for r in res.traces if r["policy"] == "s_test"):
        s = r["state_index"]
        assert r["state_seen_in_training"] == int(run.agent.state_visits[s] > 0)
        assert r["action_tried_in_training"] == int(run.agent.sa_visits[s, r["action_id"]] > 0)


def test_save_load_roundtrip(cfg, tmp_path):
    run = train_agent(cfg, "qlearning", episodes=10, training_seed=13)
    run.agent.save(tmp_path / "model", {"name": "model", **run.metadata})
    loaded, meta = load_agent(tmp_path / "model", cfg)
    assert isinstance(loaded, QLearningAgent)
    assert np.array_equal(loaded.q, run.agent.q)
    assert np.array_equal(loaded.sa_visits, run.agent.sa_visits)
    assert meta["training_seed"] == 13 and meta["experiment"] == "primary-normal"
    assert meta["config_label"] == "calibrated-K700"


def test_model_names_with_dots(cfg, tmp_path):
    """Regression: names like 'qlearning_a0.1_g0.97_s11' must not be truncated at the first dot."""
    from smartwater.agents import model_files

    name = "qlearning_a0.1_g0.97_s11_e10_normal"
    q = train_agent(cfg, "qlearning", episodes=10, training_seed=11)
    s = train_agent(cfg, "sarsa", episodes=10, training_seed=11)
    q.agent.save(tmp_path / name, {"name": name})
    s.agent.save(tmp_path / name.replace("qlearning", "sarsa"), {"name": "sarsa"})
    assert model_files(tmp_path / name) == (tmp_path / f"{name}.npz", tmp_path / f"{name}.json")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [f"{name}.npz", f"{name}.json", f"{name.replace('qlearning', 'sarsa')}.npz", f"{name.replace('qlearning', 'sarsa')}.json"]
    )
    for given in (tmp_path / name, tmp_path / f"{name}.npz", str(tmp_path / f"{name}.json")):
        loaded, _ = load_agent(given, cfg)
        assert isinstance(loaded, QLearningAgent)


def test_mixed_scenario_rotation(cfg):
    run = train_agent(cfg, "qlearning", episodes=8, training_seed=11,
                      scenarios=["normal", "drought", "heatwave", "urban_demand_spike"])
    assert [r["scenario"] for r in run.curve] == ["normal", "drought", "heatwave", "urban_demand_spike"] * 2
    assert run.metadata["experiment"] == "secondary-mixed-scenario"
