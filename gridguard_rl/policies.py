"""Reference policies used as baselines and to build supervised targets."""
from __future__ import annotations

import json

import networkx as nx
import numpy as np
import pandapower.topology as top

from .env import TOOLS, build_scenario, line_loading, score


def _fmt(thought: str, tool: str, args: dict) -> str:
    return json.dumps({"thought": thought, "action": {"tool": tool, "args": args}})


def random_policy(seed: int) -> str:
    """Random valid-looking action. Shows what chance performance looks like."""
    sc = build_scenario(seed)
    rng = np.random.default_rng(seed + 10_000)
    net = sc.net
    tool = TOOLS[int(rng.integers(0, 3))]
    if tool == "dispatch_gen":
        g = net.gen.iloc[int(rng.integers(0, len(net.gen)))]
        return _fmt("random", tool, {"bus_id": int(g.bus), "mw": float(rng.uniform(g.min_p_mw, g.max_p_mw))})
    if tool == "switch_line":
        return _fmt("random", tool, {"line_id": int(rng.integers(0, len(net.line))), "status": "Open"})
    return _fmt("random", tool, {"bus_id": int(net.load.bus.iloc[int(rng.integers(0, len(net.load)))]), "percentage": 20})


def heuristic_policy(seed: int) -> str:
    """What a simple rule would do: shed 25% at the closest load to the alert."""
    sc = build_scenario(seed)
    g = top.create_nxgraph(sc.net, respect_switches=False)
    dist = nx.single_source_shortest_path_length(g, sc.alert["bus"])
    loads = sc.net.load[sc.net.load.p_mw > 0]
    bus = int(min(loads.bus, key=lambda b: dist.get(int(b), 99)))
    return _fmt("Shed load nearest to the alert.", "shed_load", {"bus_id": bus, "percentage": 25})


def candidates(seed: int) -> list[tuple[str, dict]]:
    sc = build_scenario(seed)
    net, alert = sc.net, sc.alert
    g = top.create_nxgraph(net, respect_switches=False)
    dist = nx.single_source_shortest_path_length(g, alert["bus"])
    out: list[tuple[str, dict]] = []
    gens = net.gen[net.gen.in_service].copy()
    gens["d"] = gens.bus.map(lambda b: dist.get(int(b), 99))
    for r in gens.sort_values("d").head(8).itertuples():
        lo, hi, cur = r.min_p_mw, r.max_p_mw, r.p_mw
        for mw in {round(lo, 1), round((cur + lo) / 2, 1), round((cur + hi) / 2, 1), round(hi, 1)}:
            out.append(("dispatch_gen", {"bus_id": int(r.bus), "mw": float(mw)}))
    ld = np.where(net.line.in_service.values, line_loading(net), 0.0)
    for i in np.argsort(-ld)[:5]:  # only lines listed in the prompt
        out.append(("switch_line", {"line_id": int(i), "status": "Open"}))
    loads = net.load[net.load.p_mw > 0].copy()
    loads["d"] = loads.bus.map(lambda b: dist.get(int(b), 99))
    for r in loads.sort_values("d").head(8).itertuples():
        for pct in (10, 25, 50):
            out.append(("shed_load", {"bus_id": int(r.bus), "percentage": pct}))
    return out


def oracle_policy(seed: int) -> tuple[str, dict]:
    """Best single action among candidates by actual power-flow reward. Returns (completion, score)."""
    best, best_s = None, None
    for tool, args in candidates(seed):
        text = _fmt("candidate", tool, args)
        s = score(seed, text)
        if best_s is None or s["reward"] > best_s["reward"]:
            best, best_s = (tool, args), s
    tool, args = best
    return _fmt(explain(seed, tool, args, best_s), tool, args), best_s


def explain(seed: int, tool: str, args: dict, s: dict) -> str:
    """Short rationale built from verified facts, not from a template about the alert."""
    a = build_scenario(seed).alert
    head = (
        f"Line {a['line']} is at {a['value']:.0f}% of its rating."
        if a["kind"] == "thermal"
        else f"Bus {a['bus']} voltage is {a['value']:.2f} p.u."
    )
    verb = {
        "dispatch_gen": f"Redispatching the generator at bus {args.get('bus_id')} to {args.get('mw')} MW",
        "switch_line": f"Opening line {args.get('line_id')}",
        "shed_load": f"Shedding {args.get('percentage')}% of load at bus {args.get('bus_id')}",
    }[tool]
    end = "clears all violations" if s["sev1"] is not None and s["sev1"] < 1e-6 else "reduces the violation"
    return f"{head} {verb} {end}."
