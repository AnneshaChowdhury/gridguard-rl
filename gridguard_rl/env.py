"""Physics-grounded grid contingency environment.

Scenarios are built on the IEEE 118-bus case from pandapower. A scenario scales
part of the load (and sometimes trips a line) until the grid violates a limit,
then asks an LLM for ONE corrective action. The action is applied to the network
and an AC power flow decides whether the violation was actually resolved.

Index convention: bus and line ids are pandapower indices (bus 0 is "Bus 1" in
the textbook numbering). Prompts and actions use the same indices.
"""
from __future__ import annotations

import copy
import functools
import json
import re
import warnings
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandapower.topology as top

warnings.filterwarnings("ignore")

V_MIN = 0.94  # per unit
V_MAX = 1.06
TOOLS = ("dispatch_gen", "switch_line", "shed_load")


@functools.lru_cache(maxsize=1)
def _base():
    net = pn.case118()
    pp.runpp(net, numba=False)
    s = np.hypot(net.res_line.p_from_mw, net.res_line.q_from_mvar).values
    # The stock case has huge line ratings, so define realistic ones from the base flow.
    rating = np.maximum(1.4 * s, 60.0)
    return net, rating


def ratings() -> np.ndarray:
    return _base()[1]


def run_pf(net) -> bool:
    try:
        pp.runpp(net, numba=False, init="dc")
        return bool(net.converged) and not np.isnan(net.res_bus.vm_pu.values).any()
    except Exception:
        return False


def line_loading(net) -> np.ndarray:
    s = np.hypot(net.res_line.p_from_mw, net.res_line.q_from_mvar).values
    return s / ratings() * 100.0


def severity(net) -> float:
    """Sum of limit violations: 1.0 per 100% of excess line loading, 10 per p.u. of voltage excess."""
    ld = np.nan_to_num(line_loading(net), nan=500.0)
    vm = net.res_bus.vm_pu.values
    # Open lines carry no flow; ignore them.
    ld = np.where(net.line.in_service.values, ld, 0.0)
    sev = np.clip(ld - 100.0, 0, None).sum() / 100.0
    sev += 10.0 * np.clip(V_MIN - vm, 0, None).sum()
    sev += 10.0 * np.clip(vm - V_MAX, 0, None).sum()
    return float(sev)


@dataclass
class Scenario:
    seed: int
    net: object = field(repr=False)
    alert: dict = field(default_factory=dict)
    sev0: float = 0.0
    prompt: str = ""


def _alert(net) -> dict | None:
    ld = np.where(net.line.in_service.values, line_loading(net), 0.0)
    if ld.max() > 100.0:
        i = int(ld.argmax())
        return {"kind": "thermal", "line": i, "value": float(ld[i]), "bus": int(net.line.from_bus[i])}
    vm = net.res_bus.vm_pu
    if vm.min() < V_MIN:
        b = int(vm.idxmin())
        return {"kind": "undervoltage", "bus": b, "value": float(vm[b])}
    return None


def _context(net, alert) -> str:
    g = top.create_nxgraph(net, respect_switches=False)
    dist = nx.single_source_shortest_path_length(g, alert["bus"])
    gens = net.gen[net.gen.in_service].copy()
    gens["d"] = gens.bus.map(lambda b: dist.get(int(b), 99))
    gens = gens.sort_values("d").head(8)
    gtxt = ", ".join(f"{int(r.bus)}:{r.p_mw:.0f}/{r.max_p_mw:.0f}" for r in gens.itertuples())
    loads = net.load[net.load.p_mw > 0].copy()
    loads["d"] = loads.bus.map(lambda b: dist.get(int(b), 99))
    loads = loads.sort_values("d").head(8)
    ltxt = ", ".join(f"{int(r.bus)}:{r.p_mw:.0f}" for r in loads.itertuples())
    ld = np.where(net.line.in_service.values, line_loading(net), 0.0)
    top5 = np.argsort(-ld)[:5]
    mtxt = ", ".join(f"{int(i)}:{ld[i]:.0f}%" for i in top5)
    return (
        f"Generators near the alert (bus:MW now/max): {gtxt}. "
        f"Loads near the alert (bus:MW): {ltxt}. Most loaded lines (id:loading): {mtxt}."
    )


def make_prompt(net, alert) -> str:
    if alert["kind"] == "thermal":
        a = f"Thermal Overload detected at Line {alert['line']}. Limit: 100% Current Value: {alert['value']:.0f}%"
    else:
        a = f"Undervoltage detected at Bus {alert['bus']}. Limit: {V_MIN:.2f} p.u. Current Value: {alert['value']:.2f} p.u."
    return (
        "You are GridGuard, an autonomous grid operator. Tools: dispatch_gen(bus_id, mw), "
        "switch_line(line_id, status), shed_load(bus_id, percentage). "
        f"CRITICAL ALERT: {a}. {_context(net, alert)} "
        'Reply with JSON only: {"thought": "...", "action": {"tool": "...", "args": {...}}}'
    )


@functools.lru_cache(maxsize=512)
def build_scenario(seed: int) -> Scenario:
    base, _ = _base()
    rng = np.random.default_rng(seed)
    for _ in range(50):
        net = copy.deepcopy(base)
        k = rng.choice(len(net.load), size=int(rng.integers(3, 15)), replace=False)
        f = float(rng.uniform(1.1, 1.45))
        net.load.loc[net.load.index[k], ["p_mw", "q_mvar"]] *= f
        if rng.random() < 0.3:  # N-1: trip a random line first
            net.line.loc[int(rng.integers(0, len(net.line))), "in_service"] = False
        if not run_pf(net):
            continue
        alert = _alert(net)
        if alert is None:
            continue
        sc = Scenario(seed=seed, net=net, alert=alert, sev0=severity(net))
        sc.prompt = make_prompt(net, alert)
        return sc
    raise RuntimeError(f"could not build scenario for seed {seed}")


# ---------------------------------------------------------------- actions

def parse_completion(text: str):
    """Return (obj, ok). Accepts surrounding prose; takes the first top-level JSON object."""
    if not isinstance(text, str):
        return None, False
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            depth += text[i] == "{"
            depth -= text[i] == "}"
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1]), True
                except Exception:
                    break
        start = text.find("{", start + 1)
    return None, False


def apply_action(net, action) -> tuple[bool, str, float]:
    """Mutate net. Returns (valid, reason, shed_mw)."""
    if not isinstance(action, dict) or action.get("tool") not in TOOLS or not isinstance(action.get("args"), dict):
        return False, "bad tool", 0.0
    tool, a = action["tool"], action["args"]
    try:
        if tool == "dispatch_gen":
            bus, mw = int(a["bus_id"]), float(a["mw"])
            idx = net.gen.index[(net.gen.bus == bus) & net.gen.in_service]
            if len(idx) == 0:
                return False, "no generator at bus", 0.0
            g = idx[0]
            if not (net.gen.at[g, "min_p_mw"] - 1e-6 <= mw <= net.gen.at[g, "max_p_mw"] + 1e-6):
                return False, "mw outside generator limits", 0.0
            net.gen.at[g, "p_mw"] = mw
            return True, "ok", 0.0
        if tool == "switch_line":
            lid, status = int(a["line_id"]), str(a["status"]).lower()
            if lid not in net.line.index or status not in ("open", "closed"):
                return False, "bad line or status", 0.0
            net.line.at[lid, "in_service"] = status == "closed"
            return True, "ok", 0.0
        if tool == "shed_load":
            bus, pct = int(a["bus_id"]), float(a["percentage"])
            idx = net.load.index[net.load.bus == bus]
            if len(idx) == 0 or not (0 < pct <= 100):
                return False, "bad load or percentage", 0.0
            shed = float(net.load.loc[idx, "p_mw"].sum()) * pct / 100.0
            net.load.loc[idx, ["p_mw", "q_mvar"]] *= 1 - pct / 100.0
            return True, "ok", shed
    except (KeyError, ValueError, TypeError):
        return False, "bad args", 0.0
    return False, "unknown", 0.0


def score(seed: int, completion: str) -> dict:
    """Reward in [-0.5, 1.0] with components, for one completion on one scenario."""
    sc = build_scenario(seed)
    out = {"reward": 0.0, "format": 0.0, "valid": 0.0, "resolved": 0.0, "cost": 0.0, "sev0": sc.sev0, "sev1": None}
    obj, ok = parse_completion(completion)
    if not ok or not isinstance(obj, dict) or "action" not in obj:
        return out
    out["format"] = 0.1
    net = copy.deepcopy(sc.net)
    valid, reason, shed = apply_action(net, obj["action"])
    if not valid:
        out["reward"] = out["format"]
        out["reason"] = reason
        return out
    out["valid"] = 0.1
    if not run_pf(net):
        out["reward"] = -0.5  # action broke the grid (islanding or divergence)
        out["reason"] = "power flow failed"
        return out
    sev1 = severity(net)
    out["sev1"] = sev1
    frac = float(np.clip((sc.sev0 - sev1) / max(sc.sev0, 1e-9), 0.0, 1.0))
    out["resolved"] = 0.6 * frac + (0.2 if sev1 < 1e-6 else 0.0)
    total_load = float(_base()[0].load.p_mw.sum())
    out["cost"] = -min(0.3, 0.3 * shed / (0.05 * total_load))  # shedding 5% of system load costs 0.3
    out["reward"] = out["format"] + out["valid"] + out["resolved"] + out["cost"]
    return out
