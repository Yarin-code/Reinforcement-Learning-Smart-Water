"""Study 3 linear semi-gradient SARSA (docs/STUDY3_PROTOCOL.md §3): update semantics, generalisation,
equivalence with tabular SARSA under one-hot features, training loop, persistence, frozen evaluation."""

from __future__ import annotations

import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from smartwater.agents import SarsaAgent, load_agent
from smartwater.config import build_config
from smartwater.environment import WaterEnv
from smartwater.evaluate import evaluate_policies
from smartwater.study3_train import train_tile_sarsa
from smartwater.tile_coding import TileCoder
from smartwater.tile_sarsa import GreedyTilePolicy, TileSarsaAgent, load_tile_agent

from .conftest import make_obs

TEST_TRAINING_SEED = 99  # a test-only training seed: environment seeds 99,000,000+; never used by any study


@pytest.fixture(scope="module")
def tcfg(cfg):
    raw = copy.deepcopy(cfg.raw)
    raw["seeds"]["training"] = [TEST_TRAINING_SEED]
    scen = {name: {"description": sc.description, "inflow_offset": sc.inflow_offset,
                   "force_weather": None if sc.force_weather is None else ("cool", "normal", "hot")[sc.force_weather],
                   "town_demand_offset": sc.town_demand_offset} for name, sc in cfg.scenarios.items()}
    return build_config(raw, scen, source="<test>")


@pytest.fixture()
def agent(cfg):
    return TileSarsaAgent(TileCoder(cfg), cfg.n_actions, alpha_effective=0.5, gamma=0.9, seed=1)


# --------------------------------------------------------------------------- hand-computed updates


def test_nonterminal_update_uses_the_chosen_next_action_not_the_argmax(agent):
    s, s2 = make_obs(available=300.0), make_obs(day=6, available=900.0)
    x, x2 = agent.features(s), agent.features(s2)
    assert not set(x.tolist()) & set(x2.tolist())
    agent.w[2, x2] = 1.0  # Q(s', 2) = 24: the argmax
    agent.w[0, x2] = 0.25  # Q(s', 0) = 6: the action actually chosen next
    agent.w[4, x] = 0.1  # Q(s, 4) = 2.4
    before = agent.w.copy()
    delta = agent.update(x, 4, reward=-1.0, done=False, x_next=x2, next_action=0)
    expected = -1.0 + 0.9 * 6.0 - 2.4  # 2.0, not -1 + 0.9 * 24 - 2.4
    assert delta == pytest.approx(expected)
    assert agent.q_values(x)[4] == pytest.approx(2.4 + 0.5 * expected)  # Q moves by alpha_effective * delta
    changed = np.argwhere(agent.w != before)
    assert {tuple(c) for c in changed} == {(4, int(i)) for i in x}  # only the chosen action's active weights
    assert np.allclose(agent.w[4, x] - before[4, x], 0.5 / 24 * expected)
    with pytest.raises(ValueError):
        agent.update(x, 4, -1.0, done=False, x_next=x2)  # SARSA needs the next action


def test_terminal_update_has_no_bootstrap(agent):
    x, x2 = agent.features(make_obs()), agent.features(make_obs(day=29, available=50.0))
    agent.w[:, x2] = 1000.0
    delta = agent.update(x, 3, reward=5.0, done=True, x_next=x2, next_action=0)
    assert delta == pytest.approx(5.0)
    assert agent.q_values(x)[3] == pytest.approx(0.5 * 5.0)


def test_generalisation_to_neighbours_but_not_to_disjoint_states_or_other_actions(agent):
    s = make_obs(available=500.0)
    near, far = replace(s, available=490.0), replace(s, available=1100.0, weather=2)
    x, xn, xf = (agent.features(o) for o in (s, near, far))
    shared = len(set(x.tolist()) & set(xn.tolist()))
    assert 0 < shared < 24 and not set(x.tolist()) & set(xf.tolist())
    agent.update(x, 7, reward=-24.0, done=True)
    assert agent.q_values(x)[7] == pytest.approx(0.5 * -24.0)
    assert agent.q_values(xn)[7] == pytest.approx(0.5 * -24.0 * shared / 24)  # neighbour learns in proportion
    assert agent.q_values(xf)[7] == 0.0  # disjoint features: unchanged
    assert np.all(np.delete(agent.q_values(x), 7) == 0.0)  # other actions: unchanged


class OneHotCoder:
    """One active feature per state: linear SARSA must then reduce to tabular SARSA (Lecture 7 p. 15)."""

    def __init__(self, n: int) -> None:
        self.n_features, self.n_active, self.group_offsets = n, 1, [0]


def test_one_hot_features_reproduce_tabular_sarsa():
    lin = TileSarsaAgent(OneHotCoder(3), 2, alpha_effective=0.3, gamma=0.9, seed=5)
    tab = SarsaAgent(n_states=3, n_actions=2, alpha=0.3, gamma=0.9, seed=5)
    rng = np.random.default_rng(90004)
    for _ in range(500):
        s, a, s2, a2 = (int(v) for v in rng.integers(0, [3, 2, 3, 2]))
        r, done = float(rng.normal()), bool(rng.random() < 0.3)
        lin.update(np.array([s]), a, r, done, np.array([s2]), a2)
        tab.update(s, a, r, None if done else s2, done, None if done else a2)
    assert np.allclose(lin.w.T, tab.q, atol=1e-12)


# --------------------------------------------------------------------------- training loop


def test_training_bootstraps_on_the_action_actually_executed(tcfg, monkeypatch):
    executed, bootstrapped = [], []
    real_step, real_update = WaterEnv.step, TileSarsaAgent.update

    def step(self, action_id):
        executed.append(int(action_id))
        return real_step(self, action_id)

    def update(self, x, action, reward, done, x_next=None, next_action=None):
        bootstrapped.append((int(action), None if done else int(next_action)))
        return real_update(self, x, action, reward, done, x_next, next_action)

    monkeypatch.setattr(WaterEnv, "step", step)
    monkeypatch.setattr(TileSarsaAgent, "update", update)
    train_tile_sarsa(tcfg, 3, TEST_TRAINING_SEED, 0.1, epsilon_start=0.5, epsilon_end=0.5)
    assert len(executed) == len(bootstrapped) == 90
    for t, (a, a_next) in enumerate(bootstrapped):
        assert a == executed[t]
        if a_next is not None:
            assert a_next == executed[t + 1]  # the bootstrap action is the next action executed
        else:
            assert t % 30 == 29  # only the last day is terminal


def test_training_is_deterministic_and_checkpoints_do_not_change_it(tcfg):
    a1, c1, m1 = train_tile_sarsa(tcfg, 20, TEST_TRAINING_SEED, 0.05)
    seen = []
    a2, c2, _ = train_tile_sarsa(tcfg, 20, TEST_TRAINING_SEED, 0.05, checkpoints=(0, 10, 20),
                                 on_checkpoint=lambda k, ag: seen.append((k, ag.weights_hash())))
    assert a1.weights_hash() == a2.weights_hash() and np.isfinite(a1.w).all()
    assert [k for k, _ in seen] == [0, 10, 20] and seen[-1][1] == a1.weights_hash()
    assert [r["discounted_return_ref"] for r in c1] == [r["discounted_return_ref"] for r in c2]
    assert [r["env_seed"] for r in c1] == [99_000_000 + i for i in range(20)]
    assert m1["training_seed"] == TEST_TRAINING_SEED and a1.updates == 600
    a3, _, _ = train_tile_sarsa(tcfg, 20, TEST_TRAINING_SEED, 0.10)
    assert a3.weights_hash() != a1.weights_hash()


def test_training_refuses_unknown_seeds_and_other_scenarios(tcfg):
    with pytest.raises(ValueError):
        train_tile_sarsa(tcfg, 2, 31, 0.05)  # not in this config's training seeds
    with pytest.raises(ValueError):
        train_tile_sarsa(tcfg, 2, TEST_TRAINING_SEED, 0.05, scenario="drought")


# --------------------------------------------------------------------------- persistence and frozen evaluation


@pytest.fixture(scope="module")
def trained(tcfg, tmp_path_factory):
    agent, _, meta = train_tile_sarsa(tcfg, 15, TEST_TRAINING_SEED, 0.05)
    path = tmp_path_factory.mktemp("tile") / "tile_sarsa_test_s99"
    agent.save(path, {"name": "tile_sarsa_test_s99", **meta})
    return agent, path


def test_save_load_round_trip_is_exact_and_frozen(tcfg, trained):
    agent, path = trained
    loaded, meta = load_tile_agent(path, tcfg)
    assert np.array_equal(loaded.w, agent.w) and np.array_equal(loaded.feature_visits, agent.feature_visits)
    assert np.array_equal(loaded.feature_action_visits, agent.feature_action_visits)
    assert meta["model_hash"] == agent.weights_hash() and meta["alpha_per_feature"] == pytest.approx(0.05 / 24)
    assert meta["feature_schema"]["n_features"] == 35112
    with pytest.raises(ValueError):
        loaded.w[0, 0] = 1.0  # read-only


def test_greedy_evaluation_does_not_change_the_model(tcfg, trained):
    _, path = trained
    loaded, _ = load_tile_agent(path, tcfg)
    before = loaded.weights_hash()
    pol = GreedyTilePolicy(tcfg, loaded, "tile")
    res = evaluate_policies(tcfg, {"tile": pol}, "drought", [90010, 90011], include_essential_only=False)
    assert len(res.summaries) == 2 and loaded.weights_hash() == before
    row = res.traces[0]
    assert {"tile_q_selected", "tile_action_all_unseen", "state_index"} <= set(row)


def _corrupt(path, tmp_path, *, meta=None, arrays=None):
    src_npz, src_json = path.with_name(path.name + ".npz"), path.with_name(path.name + ".json")
    dst = tmp_path / "bad"
    m = json.loads(src_json.read_text(encoding="utf-8"))
    with np.load(src_npz) as f:
        a = {k: f[k].copy() for k in f.files}
    if meta:
        meta(m)
    if arrays:
        arrays(a)
    np.savez_compressed(dst.with_name("bad.npz"), **a)
    dst.with_name("bad.json").write_text(json.dumps(m), encoding="utf-8")
    return dst


@pytest.mark.parametrize("case", ["nan", "shape", "tampered", "schema", "algorithm", "extra_array", "mode"])
def test_malformed_models_are_rejected(tcfg, trained, tmp_path, case):
    _, path = trained
    edits = {
        "nan": dict(arrays=lambda a: a["weights"].__setitem__((0, 0), np.nan)),
        "shape": dict(arrays=lambda a: a.__setitem__("weights", a["weights"][:, :-1])),
        "tampered": dict(arrays=lambda a: a["weights"].__setitem__((1, 5), 0.123)),
        "schema": dict(meta=lambda m: m["feature_schema"].__setitem__("schema_version", "v0")),
        "algorithm": dict(meta=lambda m: m.__setitem__("algorithm", "sarsa")),
        "extra_array": dict(arrays=lambda a: a.__setitem__("q", np.zeros(3))),
        "mode": dict(meta=lambda m: m["feature_schema"].__setitem__("input_mode", "coarse")),
    }[case]
    bad = _corrupt(path, tmp_path, **edits)
    with pytest.raises((ValueError, KeyError)):
        load_tile_agent(bad, tcfg)


def test_tabular_loader_refuses_tile_models(tcfg, trained):
    _, path = trained
    with pytest.raises((ValueError, KeyError)):  # no tabular fields: the tabular loader cannot build an agent
        load_agent(path, tcfg)


def test_policy_tie_breaking_is_seeded_and_repeatable(tcfg):
    agent = TileSarsaAgent(TileCoder(tcfg), tcfg.n_actions, 0.05, 0.97, 1)  # all zeros: every decision is a tie
    pol = GreedyTilePolicy(tcfg, agent, "zero")
    env = WaterEnv(tcfg)

    def actions(seed):
        obs = env.reset(seed, "normal")
        pol.reset(seed)
        out = []
        while not env.done:
            out.append(pol.act(obs))
            assert pol.decision_info()["tile_action_all_unseen"] == 1  # optimistic unseen actions are reported
            obs, *_ = env.step(out[-1])
        return out

    assert actions(90020) == actions(90020)
    assert actions(90020) != actions(90021)
    assert len(set(actions(90020))) > 3
