import copy
import json

from gridguard_rl.env import apply_action, build_scenario, parse_completion, score
from gridguard_rl.policies import heuristic_policy, oracle_policy, random_policy


def test_parse_handles_prose_and_garbage():
    obj, ok = parse_completion('Sure! {"thought": "x", "action": {"tool": "shed_load", "args": {}}} done')
    assert ok and obj["action"]["tool"] == "shed_load"
    assert parse_completion("no json here")[1] is False
    assert parse_completion(None)[1] is False


def test_scenarios_are_deterministic_and_violate_a_limit():
    a, b = build_scenario(7), build_scenario(7)
    assert a.prompt == b.prompt and a.sev0 > 0


def test_invalid_outputs_score_low_and_do_not_crash():
    assert score(3, "garbage")["reward"] == 0.0
    assert score(3, '{"action": {"tool": "launch_missiles", "args": {}}}')["reward"] == 0.1
    bad = json.dumps({"action": {"tool": "dispatch_gen", "args": {"bus_id": 0, "mw": 1e9}}})
    assert score(3, bad)["reward"] <= 0.1


def test_actions_are_validated_against_generator_limits():
    net = copy.deepcopy(build_scenario(3).net)
    g = net.gen.iloc[0]
    ok, _, _ = apply_action(net, {"tool": "dispatch_gen", "args": {"bus_id": int(g.bus), "mw": float(g.max_p_mw) + 50}})
    assert not ok


def test_oracle_beats_baselines():
    seeds = [11, 12]
    o = sum(oracle_policy(s)[1]["reward"] for s in seeds)
    h = sum(score(s, heuristic_policy(s))["reward"] for s in seeds)
    r = sum(score(s, random_policy(s))["reward"] for s in seeds)
    assert o > h and o > r
