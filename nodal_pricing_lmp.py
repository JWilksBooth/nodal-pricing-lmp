"""nodal-pricing-lmp: locational-marginal-price (dual-space) readout RL environment.

Portfolio env #7 (SPEC v2, 2026-07-06). Given a congested lossless DC network
(buses, DIRECTED lines with reactances and flow limits, generators with offer
prices and capacity, nodal loads), the model produces the ECONOMIC readout of
the optimal dispatch: nodal LMPs, the energy/congestion decomposition against
reference bus 0, the binding-line set, and signed line shadow prices. The model
sees instance data ONLY -- never the solved dispatch (that leaks the binding
set). Skill measured: dual-space reasoning -- the portfolio's primal envs ask
"what should run"; this asks "what is it worth, where".

Ground-truth validation: two independently formulated LPs (B-theta angle space
vs PTDF injection space) solved by the same engine (scipy/HiGHS), cross-checked
by a solver-agnostic finite-difference certificate that validates every price
against the definition of marginal cost using primal objective values only.
The PTDF leg lives in xcheck.py (built from the spec alone); this module owns
the primary B-theta leg, the FD certificate, the generation-side degeneracy
rejects, the parser/rewards, and the verifiers wiring.

UNITS BOUNDARY (spec Sec. 3): cents exist ONLY inside
inst["gens"][i]["cost_cents_mwh"]. The LP objective is built in $/MWh via
cost_cents_mwh / 100.0 AT ENTRY (exact -- cents are integers), so every dual is
natively $/MWh and no threshold can ever be 100x off. Loads/limits/pmax are
integer MW in published instances; the FD probe perturbs loads INTERNALLY by
+/-0.5 MW. Cents never appear in any model-facing text.

Deliberate design notes:
- Generators have NO minimum: pmin == 0 by design (the dcopf sibling's p_min is
  dropped deliberately, stated in the schema and the prompt).
- Susceptance b_k = 1/x_pu directly -- LMPs and mus are invariant to uniform
  susceptance scaling, so no 100 MVA base is used (do not import S_BASE).
- The dual sign mapping in solve_lmp is EMPIRICALLY PINNED (scipy 1.10.0/HiGHS)
  on the hand-computed 3-bus example; the "negate scipy equality duals"
  folklore is measured WRONG for this version/formulation.

Other deliverables (owned elsewhere): xcheck.py, tests/test_validation.py,
calibration/measure.py, README, CALIBRATION.md.
"""

from __future__ import annotations

import json
import math
import random
import re

import numpy as np
from scipy.optimize import linprog

__version__ = "0.1.0"

DEFAULT_NUM_EXAMPLES = 300


# ---------------------------------------------------------------------------
# Sec. 5 constants & tolerances -- THE table (single source of truth).
# Three implementers (primary, xcheck, grader) read this table; no other
# place in the repo may introduce a numeric threshold.
# ---------------------------------------------------------------------------

# GENERATION / HARNESS (truth-side, $/MWh unless noted)
TOL_LEG_LMP = 0.01      # $/MWh per bus  -- leg LMP agreement (Sec. 4.2)
TOL_LEG_MU = 0.01       # $/MWh per line -- leg mu agreement (Sec. 4.2)
LEG_BIND_TAU = 0.25     # $/MWh -- each leg's binding set {k: |mu_k| >= 0.25};
                        # any value strictly inside (0.01, 0.50) works given
                        # MU_FLOOR -- 0.25 pinned
MU_FLOOR = 0.50         # $/MWh -- weak-mu reject on the PRIMAL-binding set
TOL_BIND_FLOW = 1e-6    # MW -- primal-binding detection: |flow| >= limit - tol
LMP_CAP = 2000.0        # $/MWh -- "pathological-leverage" reject: a NUMERICAL
                        # filter, not a market price cap
FD_EPS = 0.5            # MW -- FD probe perturbation (spike-pinned)
TOL_FD = 0.01           # $/MWh -- FD symmetric quotient vs LMP (Sec. 4.3)
TOL_KINK = 0.01         # $/MWh -- FD left-right quotient agreement (Sec. 4.3)
TOL_SPAN = 1e-6         # unitless -- alternate-support projection residual
COST_SEP = 100          # cents/MWh -- pairwise offer separation (Sec. 3)


def tol_rent(inst: dict) -> float:
    """TOL_RENT = 0.01 * total_load_mw, in DOLLARS PER HOUR ($/h -- scale-
    aware; the congestion-rent identity is not in $/MWh)."""
    return 0.01 * float(sum(inst["loads_mw"]))


# GRADER (model-side; the prompt instructs 2-decimal reporting, $/MWh)
MU_SUPPORT = 0.01       # STRICT >: binding_lines := {k: abs(mu[k]) > 0.01}.
                        # 50x margin under MU_FLOOR: NO legitimate mu lies in
                        # (0.01, 0.50) by generation -- designed, not arbitrary
TOL_C0 = 0.01           # abs(congestion[0]) <= TOL_C0 (never exact-zero float
                        # equality: models emit -0.0 and 1e-9; reference-bus
                        # reframing misses by DOLLARS)
TOL_CONG = 0.02         # per bus: abs(congestion[i] - (lmp[i] - lmp[0]))
TOL_RECON = 0.05        # per bus: reconstruction identity residual
LMP_SCALE_FLOOR = 5.00  # $/MWh -- floor of the lmp_accuracy decay scale
LMP_SCALE_FRAC = 0.10   # LMP_SCALE = max(5.00, 0.10 * lmp_true[0]); TRUTH-side
                        # ONLY (info['energy_usd_per_mwh']), NEVER the claimed
                        # lmp[0]: the identity system is provably SHIFT-
                        # INVARIANT, so nothing but lmp_accuracy anchors the
                        # price level and a claimed-side scale would be
                        # model-controllable
MU_NORM_FLOOR = 5.00    # $/MWh -- mu error denominator floor; SAME constant as
                        # the LMP scale floor by decision record (Sec. 14.4)

# Decay constants -- PROVISIONAL until the mid-build frontier probe calibrates
# them (spec Sec. 7/Sec. 12; measured sweep values supersede, recorded in
# CALIBRATION.md).
# K_LMP = ln 2 pins "right-structure / +/-$5 answers land ~0.5" at the $5.00
# scale floor (exp(-K_LMP * 5/5) = 0.5) and the Sec. 5 sanity row: a $0.02
# uniform shift lands at exp(-K_LMP * 0.02/5) ~ 0.997 -- near-but-below full
# credit as designed.
K_LMP = math.log(2.0)
# K_MU = 5.0 pins the gate-19 ladder: an all-zeros mu against a material true
# mu vector (relative error 1) scores exp(-5) ~ 0.007 ~ 0, so the all-zeros
# constant answer lands ~0.25 on the congested class; the gate-20 epsilon-mu
# hedge (err 0.011 / denom >= 5) keeps ~0.99 mu credit -- real but bounded.
K_MU = 5.0

# Weights in Sec. 7 order (format / consistency / binding_set / lmp_accuracy /
# mu_accuracy).
REWARD_WEIGHTS = {
    "reward_format": 0.10,
    "reward_consistency": 0.15,
    "reward_binding_set": 0.15,
    "reward_lmp_accuracy": 0.45,
    "reward_mu_accuracy": 0.15,
}

# Sec. 4.4 rejection decomposition -- honest names, ALL counted, ALL published
# by calibration under exactly these labels. "fd-mismatch" is not expected to
# fire (it would indicate a sign/unit bug, not degeneracy) but is fail-closed.
REJECT_REASONS = (
    "primal-infeasible",        # raw draw infeasible (the DOMINANT cost)
    "pathological-leverage",    # any |LMP| > LMP_CAP
    "weak-mu",                  # primal-binding set != {k: |mu_k| >= MU_FLOOR}
    "mu-rank-deficient",        # mu-identifiability rank certificate
    "alternate-support-span",   # non-binding PTDF row inside span(binding rows)
    "fd-true-kink",             # genuine value-function kink (non-unique duals)
    "fd-interval-crossing",     # breakpoint straddled by eps; clears at eps/8
    "fd-probe-infeasible",      # one-sided-infeasible probe (treated as kink)
    "fd-binding-flip",          # FD probe flips the primal-binding set
    "fd-mismatch",              # |sym - lmp| > TOL_FD (bug indicator)
)


# ---------------------------------------------------------------------------
# Instance generation (Sec. 3 schema + Sec. 9 knobs).
# dcopf-grid-verifiers texture reused at PATTERN level only (spanning tree +
# chords topology; tiered merit stack; bimodal tight/loose limits) -- field
# mapping per Sec. 9: from_bus->from, to_bus->to, reactance->x_pu, dollar
# costs -> integer cents, p_min DROPPED (pmin == 0 by design), loads/limits
# integer MW. Nothing is imported from the sibling.
# ---------------------------------------------------------------------------

# Tiered merit stack in integer CENTS/MWh (baseload / mid-merit / peaker):
# (probability, lo_cents, hi_cents). Dollar tiers 15-30 / 35-60 / 70-130.
_COST_STACK_CENTS = ((0.40, 1500, 3000), (0.40, 3500, 6000), (0.20, 7000, 13000))

DEFAULT_GEN_CONFIG: dict = {
    # Sec. 9 knob targets, tuned by MEASUREMENT on this generator's texture
    # (2026-07-06 build probe, 400 raw draws per config, seed 12345 stream):
    # the spec's interpolated starting config (extra_edge_prob 0.40,
    # congestion_bias 0.58, tight_frac (0.09, 0.30)) measured 52% zero-binding
    # here -- far off the ~15-20% re-target -- so the knobs were pushed toward
    # the chords+tight end of the spec's bracket. Shipped values measure:
    # accept 55% (rejection dominated by primal-infeasible raw draws, as the
    # spike predicts at aggressive knobs); class mix zero 19% / one 49% /
    # two-plus 32% (targets ~15-20 / ~50 / ~30); congested 81% (>= the 0.70
    # run_crosscheck floor); out-of-band 45% of accepted (~56% of congested --
    # consistent with the spike's "48-63% among congested", which makes the
    # 25-35% overall band unreachable at an 80-85% congested mix; measurement
    # supersedes prose, recorded for CALIBRATION.md). The calibration sweep
    # sets the final values (TODO-until-sweep).
    "n_bus_range": (4, 10),
    # n_bus draw weighted toward 7-10 (Sec. 9: the two-plus binding class
    # needs more buses; doubles as the cheapest frontier graded-middle
    # widener). Weights align with range(4, 11).
    "n_bus_weights": (1, 1, 1, 2, 3, 3, 3),
    "extra_edge_prob": 0.50,       # chord knob (out-of-band multiplier)
    "reactance_range": (0.05, 0.4),  # p.u.; b_k = 1/x_pu, no MVA base
    "load_range": (20, 120),       # integer MW per load bus
    "n_gen_range": (3, 5),         # baseline; (4, 6) under re-tier protocol.
                                   # L binding lines need n_gen >= L+1 -- do
                                   # NOT port dcopf's (2,4)-capped-by-n_bus
    "cap_range": (0.5, 1.5),       # relative generator size weights
    "cap_scale_range": (1.3, 2.0), # aggregate capacity / total load
    "cost_stack": _COST_STACK_CENTS,
    "congestion_bias": 0.85,       # P(line gets the tight limit band)
    "tight_frac": (0.05, 0.20),    # tight limit as fraction of total load
    "loose_frac": (0.6, 1.0),      # loose limit as fraction of total load
    "limit_floor_mw": 15,          # no line rated below this (integer MW)
}


def _random_connected_topology(rng: random.Random, n: int,
                               extra_edge_prob: float) -> list[tuple[int, int]]:
    """Random spanning tree + chords -> connected graph with loops. Chords are
    what make limits bind non-trivially AND are the counterflow-inducing
    out-of-band knob (Sec. 9)."""
    edges: set[tuple[int, int]] = set()
    nodes = list(range(n))
    rng.shuffle(nodes)
    for i in range(1, n):
        a, b = nodes[i], nodes[rng.randrange(i)]
        edges.add((min(a, b), max(a, b)))
    for a in range(n):
        for b in range(a + 1, n):
            if (a, b) not in edges and rng.random() < extra_edge_prob:
                edges.add((a, b))
    return sorted(edges)


def _draw_cost_cents(rng: random.Random, stack) -> int:
    u = rng.random()
    acc = 0.0
    for prob, lo, hi in stack:
        acc += prob
        if u < acc:
            return rng.randint(lo, hi)
    return rng.randint(stack[-1][1], stack[-1][2])


def _draw_separated_costs(rng: random.Random, n_gen: int, stack) -> list[int]:
    """Integer-cent offers with pairwise separation >= COST_SEP (kills cost-tie
    degeneracy at the root, Sec. 3)."""
    for _ in range(1000):
        costs = [_draw_cost_cents(rng, stack) for _ in range(n_gen)]
        cs = sorted(costs)
        if all(b - a >= COST_SEP for a, b in zip(cs, cs[1:])):
            return costs
    raise RuntimeError("could not draw cost-separated offers")


def build_instance(rng: random.Random, **cfg) -> dict:
    """One raw draw (no feasibility check, no certificates) -- exposed so the
    calibration harness can measure the pre-rejection distribution."""
    p = {**DEFAULT_GEN_CONFIG, **cfg}
    lo, hi = p["n_bus_range"]
    pop = list(range(lo, hi + 1))
    w = p.get("n_bus_weights")
    if w is not None and len(w) == len(pop):
        n = rng.choices(pop, weights=list(w), k=1)[0]
    else:
        n = rng.randint(lo, hi)

    topo = _random_connected_topology(rng, n, p["extra_edge_prob"])
    lines = [{"from": a, "to": b,
              "x_pu": round(rng.uniform(*p["reactance_range"]), 4),
              "limit_mw": 0}
             for a, b in topo]

    # loads on ~2/3 of buses, integer MW
    loads = [0] * n
    for bus in rng.sample(range(n), k=max(2, (2 * n) // 3)):
        loads[bus] = rng.randint(*p["load_range"])
    total = sum(loads)

    # generators: n_gen >= L+1 basis counting lives in n_gen_range; buses drawn
    # distinct when possible (co-location allowed only if n_gen > n_bus, which
    # can occur at n_bus=4, n_gen=5 -- two units at one plant is physical)
    n_gen = rng.randint(*p["n_gen_range"])
    if n_gen <= n:
        gen_buses = rng.sample(range(n), k=n_gen)
    else:
        gen_buses = rng.sample(range(n), k=n) + \
            [rng.randrange(n) for _ in range(n_gen - n)]
    caps = [rng.uniform(*p["cap_range"]) for _ in range(n_gen)]
    scale = total * rng.uniform(*p["cap_scale_range"]) / sum(caps)
    costs = _draw_separated_costs(rng, n_gen, p["cost_stack"])
    gens = [{"bus": b, "cost_cents_mwh": c,
             "pmax_mw": max(1, int(cap * scale + 0.5))}
            for b, c, cap in zip(gen_buses, costs, caps)]

    # bimodal tight/loose limits, integer MW, floored
    floor = p["limit_floor_mw"]
    for ln in lines:
        band = p["tight_frac"] if rng.random() < p["congestion_bias"] \
            else p["loose_frac"]
        ln["limit_mw"] = max(floor, int(rng.uniform(*band) * total + 0.5))

    return {"n_bus": n, "ref_bus": 0, "lines": lines, "gens": gens,
            "loads_mw": loads}


# ---------------------------------------------------------------------------
# PTDF (Sec. 4.2 definition and orientation).
# ---------------------------------------------------------------------------

def compute_ptdf(inst: dict) -> list[list[float]]:
    """PTDF[k][i] = sensitivity of the from->to flow on line k to +1 MW
    injected at bus i and withdrawn at the reference bus 0; the reference
    column is identically zero. Construction: A = oriented incidence
    (A[k,from]=+1, A[k,to]=-1); B_d = diag(1/x_pu); B_red = A_red' B_d A_red
    with the reference column dropped; PTDF[:, non-ref] = B_d A_red B_red^-1.
    Recomputed at every grading call from info['instance'] (never stored --
    decision record Sec. 14.5)."""
    n_bus = inst["n_bus"]
    lines = inst["lines"]
    rb = inst.get("ref_bus", 0)
    n_line = len(lines)
    A = np.zeros((n_line, n_bus))
    bd = np.zeros(n_line)
    for k, ln in enumerate(lines):
        A[k, ln["from"]] = 1.0
        A[k, ln["to"]] = -1.0
        bd[k] = 1.0 / ln["x_pu"]        # susceptance = 1/x_pu, no MVA base
    keep = [i for i in range(n_bus) if i != rb]
    A_red = A[:, keep]
    bd_A_red = bd[:, None] * A_red      # B_d @ A_red
    B_red = A_red.T @ bd_A_red          # invertible reduced Laplacian
    ptdf = np.zeros((n_line, n_bus))
    ptdf[:, keep] = bd_A_red @ np.linalg.inv(B_red)
    return ptdf.tolist()


# ---------------------------------------------------------------------------
# PRIMARY ground truth: B-theta LP (Sec. 4.1).
# ---------------------------------------------------------------------------

def _btheta_lp(inst: dict, loads=None):
    """Build and solve the B-theta LP. Variables x = [P_g (n_gen), theta
    (n_bus)]. Balance rows written  sum_{g@bus} P_g - net_line_outflow(theta)
    = load_bus  (b_eq = +load); A_ub rows interleaved per line k: row 2k =
    (+flow_k <= limit), row 2k+1 = (-flow_k <= limit); theta_0 pinned via
    BOUNDS, which keeps all n_bus balance rows as real equality rows (the
    fixed-bound duals land in res.lower/res.upper marginals, NOT in eqlin).
    `loads` overrides inst['loads_mw'] for FD probes (floats allowed; negative
    demand = injection is legal and NOT clamped)."""
    n_bus = inst["n_bus"]
    gens = inst["gens"]
    lines = inst["lines"]
    n_gen = len(gens)
    n_line = len(lines)
    if loads is None:
        loads = inst["loads_mw"]
    n_var = n_gen + n_bus

    c = np.zeros(n_var)
    for gi, g in enumerate(gens):
        # UNITS BOUNDARY (Sec. 3): cents -> $/MWh AT ENTRY, exact for int cents
        c[gi] = g["cost_cents_mwh"] / 100.0

    A_eq = np.zeros((n_bus, n_var))
    b_eq = np.asarray(loads, dtype=float)
    for gi, g in enumerate(gens):
        A_eq[g["bus"], gi] = 1.0
    for ln in lines:
        b = 1.0 / ln["x_pu"]
        f, t = ln["from"], ln["to"]
        # flow(f->t) = b * (theta_f - theta_t); leaves f, enters t
        A_eq[f, n_gen + f] -= b
        A_eq[f, n_gen + t] += b
        A_eq[t, n_gen + f] += b
        A_eq[t, n_gen + t] -= b

    A_ub = np.zeros((2 * n_line, n_var))
    b_ub = np.zeros(2 * n_line)
    for k, ln in enumerate(lines):
        b = 1.0 / ln["x_pu"]
        f, t = ln["from"], ln["to"]
        A_ub[2 * k, n_gen + f] = b       # +flow_k <= limit_k
        A_ub[2 * k, n_gen + t] = -b
        b_ub[2 * k] = float(ln["limit_mw"])
        A_ub[2 * k + 1, n_gen + f] = -b  # -flow_k <= limit_k
        A_ub[2 * k + 1, n_gen + t] = b
        b_ub[2 * k + 1] = float(ln["limit_mw"])

    bounds = [(0.0, float(g["pmax_mw"])) for g in gens]     # pmin == 0 by design
    rb = inst.get("ref_bus", 0)
    for i in range(n_bus):
        bounds.append((0.0, 0.0) if i == rb else (None, None))

    return linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                   bounds=bounds, method="highs")


def _flows_from_x(inst: dict, x) -> list[float]:
    """Signed from->to MW flows from an LP solution vector."""
    n_gen = len(inst["gens"])
    theta = x[n_gen:]
    return [float((theta[ln["from"]] - theta[ln["to"]]) / ln["x_pu"])
            for ln in inst["lines"]]


def _primal_binding(inst: dict, flows) -> set[int]:
    """Primal-binding set: {k: |flow_k| >= limit_k - TOL_BIND_FLOW}."""
    return {k for k, ln in enumerate(inst["lines"])
            if abs(flows[k]) >= float(ln["limit_mw"]) - TOL_BIND_FLOW}


def solve_lmp(inst: dict) -> dict | None:
    """Primary B-theta solve + spike-pinned dual extraction. Returns
    dispatch_mw, flows_mw, lmp_usd_per_mwh, mu_usd_per_mwh (signed from->to),
    binding_lines (each leg's definition {k: |mu_k| >= LEG_BIND_TAU}; coincides
    with the primal-binding set on every accepted instance by the weak-mu
    certificate), cost_usd. None if infeasible. All prices $/MWh (Sec. 3)."""
    res = _btheta_lp(inst)
    if not res.success:
        return None
    n_gen = len(inst["gens"])
    n_line = len(inst["lines"])
    dispatch = [float(v) for v in res.x[:n_gen]]
    flows = _flows_from_x(inst, res.x)

    # PINNED empirically on hand-computed 3-bus example (scipy 1.10.0 / HiGHS, method='highs').
    # Preconditions: balance rows written  sum_{g@bus} P_g - net_line_outflow(theta) = load_bus  (b_eq = +load);
    # A_ub rows interleaved per line k: row 2k = (+flow_k <= limit), row 2k+1 = (-flow_k <= limit).
    lmp = res.eqlin.marginals.copy()            # LMP_i in $/MWh -- NO negation (folklore says negate; wrong here)
    mu_plus  = -res.ineqlin.marginals[0::2]     # >= 0, dual of  +flow_k <= limit_k
    mu_minus = -res.ineqlin.marginals[1::2]     # >= 0, dual of  -flow_k <= limit_k
    mu_signed = mu_plus - mu_minus              # > 0 iff line binds in its stated from->to direction
    # equivalently: mu_signed[k] = res.ineqlin.marginals[2*k+1] - res.ineqlin.marginals[2*k]
    # PTDF LP (rows [PTDF@G ; -PTDF@G]): lam = res.eqlin.marginals[0]  (= LMP at ref bus, + sign again)
    # lmp_recon = lam - mu_signed @ PTDF        # PTDF[k,i] = d f_k(from->to)/d inj_i, withdrawal at ref
    # Verified: hand LMPs [20,35,50] exact; mu = +45 when flow = +limit (from->to); mirrored line orientation gives -45 exactly.

    return {
        "dispatch_mw": dispatch,
        "flows_mw": flows,
        "lmp_usd_per_mwh": [float(v) for v in lmp],
        "mu_usd_per_mwh": [float(v) for v in mu_signed],
        "binding_lines": sorted(k for k in range(n_line)
                                if abs(float(mu_signed[k])) >= LEG_BIND_TAU),
        "cost_usd": float(res.fun),
    }


# ---------------------------------------------------------------------------
# Sec. 4.3 convention-free certificate: finite-difference value-function probe.
# ---------------------------------------------------------------------------

def _fd_probe_detail(inst: dict, lmp, eps: float = FD_EPS, v0: float | None = None,
                     base_binding: set[int] | None = None) -> tuple[bool, str]:
    """FD certificate with reject classification. Probes EVERY bus i --
    INCLUDING zero-load buses (d_i - eps < 0 means negative demand = injection,
    legal in the LP and correct for the derivative; a "helpful" clamp at 0
    silently breaks the certificate on ~1/3 of buses -- do NOT clamp).

    NONE-GUARD (Sec. 4.3, spike-verified): linprog on an infeasible probe
    returns res.success = False with res.fun = None -- naive arithmetic raises
    TypeError. Any one-sided-infeasible probe is treated as a kink => reject
    ("fd-probe-infeasible").

    DISAMBIGUATION RE-PROBE: on left/right disagreement, retry at eps/8 for
    CLASSIFICATION ONLY -- both buckets reject; if the disagreement clears the
    reject is "fd-interval-crossing" (a breakpoint straddled by eps), else
    "fd-true-kink". Counted separately so genuine degeneracy is not inflated.

    base_binding (optional, used by certify_instance): if a probe solve's
    primal-binding set differs from the base instance's, reject
    "fd-binding-flip" (Sec. 4.4 reject list).
    """
    n_bus = inst["n_bus"]
    base_loads = [float(v) for v in inst["loads_mw"]]
    if v0 is None:
        res0 = _btheta_lp(inst)
        if (not res0.success) or (res0.fun is None):
            return False, "fd-probe-infeasible"
        v0 = float(res0.fun)

    def _probe(i: int, delta: float):
        loads = list(base_loads)
        loads[i] += delta               # may go negative -- do NOT clamp
        res = _btheta_lp(inst, loads=loads)
        if (not res.success) or (res.fun is None):
            return None
        return res

    for i in range(n_bus):
        res_p = _probe(i, +eps)
        res_m = _probe(i, -eps)
        if res_p is None or res_m is None:
            return False, "fd-probe-infeasible"
        vp, vm = float(res_p.fun), float(res_m.fun)
        right = (vp - v0) / eps
        left = (v0 - vm) / eps
        if abs(right - left) > TOL_KINK:
            eps2 = eps / 8.0
            res_p2 = _probe(i, +eps2)
            res_m2 = _probe(i, -eps2)
            if res_p2 is None or res_m2 is None:
                return False, "fd-probe-infeasible"
            right2 = (float(res_p2.fun) - v0) / eps2
            left2 = (v0 - float(res_m2.fun)) / eps2
            if abs(right2 - left2) <= TOL_KINK:
                return False, "fd-interval-crossing"
            return False, "fd-true-kink"
        sym = (vp - vm) / (2.0 * eps)
        if abs(sym - float(lmp[i])) > TOL_FD:
            return False, "fd-mismatch"
        if base_binding is not None:
            for res_side in (res_p, res_m):
                probe_binding = _primal_binding(
                    inst, _flows_from_x(inst, res_side.x))
                if probe_binding != base_binding:
                    return False, "fd-binding-flip"
    return True, "ok"


def fd_certificate(inst: dict, lmp, eps: float = FD_EPS) -> bool:
    """Sec. 4.3 certificate: for every bus, the symmetric FD quotient of the
    optimal objective matches lmp[i] within TOL_FD and the one-sided quotients
    agree within TOL_KINK. Validates prices against the DEFINITION of marginal
    cost using only primal objective values -- catches any sign bug on
    instance 1."""
    return _fd_probe_detail(inst, lmp, eps)[0]


# ---------------------------------------------------------------------------
# Sec. 4.4 generation-side certificates.
# ---------------------------------------------------------------------------

def mu_identifiability(inst: dict, binding_lines) -> bool:
    """RANK CERTIFICATE: full row rank of [ones row (balance); PTDF rows of the
    binding lines] -- proves the mu vector is UNIQUE given unique LMPs
    (equivalent to rank(PTDF_B) = |B|; formulation-independent)."""
    n_bus = inst["n_bus"]
    B = sorted({int(k) for k in binding_lines})
    ptdf = np.asarray(compute_ptdf(inst))
    M = np.vstack([np.ones((1, n_bus))] +
                  ([ptdf[B, :]] if B else []))
    return int(np.linalg.matrix_rank(M)) == 1 + len(B)


def _alternate_support_ok(inst: dict, binding_lines) -> bool:
    """ALTERNATE-SUPPORT REJECT (Sec. 4.4): False if some NON-binding line's
    PTDF row lies within TOL_SPAN of span(binding rows) -- normalize the row to
    unit norm, project onto the span, reject if the residual norm < TOL_SPAN.
    Closes the series-line misattribution channel ("truth prices, wrong line
    blamed" would otherwise pass every grader identity exactly)."""
    B = sorted({int(k) for k in binding_lines})
    if not B:
        return True
    ptdf = np.asarray(compute_ptdf(inst))
    n_line = len(inst["lines"])
    Bmat = ptdf[B, :]                       # |B| x n_bus
    for j in range(n_line):
        if j in B:
            continue
        row = ptdf[j]
        nrm = float(np.linalg.norm(row))
        if nrm < 1e-12:
            return False                    # degenerate row: inside any span
        r = row / nrm
        coef, *_ = np.linalg.lstsq(Bmat.T, r, rcond=None)
        resid = float(np.linalg.norm(r - Bmat.T @ coef))
        if resid < TOL_SPAN:
            return False
    return True


# ---------------------------------------------------------------------------
# Sec. 4.5 free invariant: congestion rent, signed-flow form.
# ---------------------------------------------------------------------------

def congestion_rent(inst: dict, sol: dict, mu_alt=None) -> dict:
    """Three computations of congestion rent ($/h), all required to agree
    within tol_rent(inst):
      mu_flow:       sum_k mu_k * flow_k  (BOTH factors signed from->to; the
                     v1 form sum mu_k * F_k was SIGN-WRONG for reverse-binding
                     lines)
      ptdf_flow:     mu . (PTDF @ (G p - d)) -- flows recomputed in injection
                     space. Pass mu_alt (e.g. the xcheck leg's mu) to make this
                     the true cross-leg form; run_crosscheck does.
      merchandising: sum_i LMP_i d_i - sum_g LMP_bus(g) p_g (generator-capacity
                     duals cancel algebraically -- no gen term appears).
    """
    mu = np.asarray(sol["mu_usd_per_mwh"], dtype=float)
    flows = np.asarray(sol["flows_mw"], dtype=float)
    lmp = np.asarray(sol["lmp_usd_per_mwh"], dtype=float)
    p = np.asarray(sol["dispatch_mw"], dtype=float)
    d = np.asarray(inst["loads_mw"], dtype=float)
    n_bus = inst["n_bus"]

    rent_mu_flow = float(mu @ flows)

    inj = -d.copy()
    for gi, g in enumerate(inst["gens"]):
        inj[g["bus"]] += p[gi]
    ptdf = np.asarray(compute_ptdf(inst))
    flows_ptdf = ptdf @ inj
    m2 = np.asarray(mu_alt, dtype=float) if mu_alt is not None else mu
    rent_ptdf = float(m2 @ flows_ptdf)

    gen_lmp = np.asarray([lmp[g["bus"]] for g in inst["gens"]])
    rent_merch = float(lmp @ d - gen_lmp @ p)

    return {"mu_flow": rent_mu_flow, "ptdf_flow": rent_ptdf,
            "merchandising": rent_merch}


# ---------------------------------------------------------------------------
# Acceptance pipeline + generate_instance.
# ---------------------------------------------------------------------------

def certify_instance(inst: dict) -> tuple[dict | None, str]:
    """Run the full Sec. 4 acceptance pipeline on one raw draw. Returns
    (solution, "accepted") or (None, reject_reason) with reason drawn from
    REJECT_REASONS. Budget ~2*n_bus + 3 LPs per accepted instance (V0 is
    reused from the primary solve). The congestion-rent identity is asserted
    (not a reject): a violation means an implementation bug and must be loud."""
    sol = solve_lmp(inst)
    if sol is None:
        return None, "primal-infeasible"
    lmp = sol["lmp_usd_per_mwh"]
    mu = sol["mu_usd_per_mwh"]
    if max(abs(v) for v in lmp) > LMP_CAP:
        return None, "pathological-leverage"

    # WEAK-MU REJECT on the PRIMAL-binding set (Sec. 4.4): reject unless the
    # primal-binding set coincides with {k: |mu_k| >= MU_FLOOR}. Restores
    # necessity+sufficiency of the rank certificate; binding_true := the
    # coinciding set, sorted ascending.
    pb = _primal_binding(inst, sol["flows_mw"])
    mb = {k for k in range(len(mu)) if abs(mu[k]) >= MU_FLOOR}
    if pb != mb:
        return None, "weak-mu"
    binding_true = sorted(pb)
    if binding_true != sol["binding_lines"]:
        # LEG_BIND_TAU set disagrees with the coinciding set: a mu sits in the
        # ambiguous zone -- same degeneracy class as weak-mu.
        return None, "weak-mu"

    if not mu_identifiability(inst, binding_true):
        return None, "mu-rank-deficient"
    if not _alternate_support_ok(inst, binding_true):
        return None, "alternate-support-span"

    ok, reason = _fd_probe_detail(inst, lmp, FD_EPS, v0=sol["cost_usd"],
                                  base_binding=pb)
    if not ok:
        return None, reason

    # Sec. 4.5 free invariant, run at generation on every accepted instance.
    rents = congestion_rent(inst, sol)
    vals = list(rents.values())
    tol = tol_rent(inst)
    assert max(vals) - min(vals) <= tol, \
        f"congestion-rent identity violated (tol {tol:.4f} $/h): {rents}"
    assert min(vals) >= -tol, f"negative congestion rent: {rents}"

    return sol, "accepted"


def generate_instance(seed: int, max_attempts: int = 200, **cfg) -> dict:
    """Deterministic per seed; rejected draws resample from a reseeded stream
    offset by (seed + 1) * 1_000_003 + attempt (house pattern -- retry streams
    can never collide with another seed's primary stream)."""
    rng = random.Random(seed)
    for attempt in range(max_attempts):
        inst = build_instance(rng, **cfg)
        sol, _reason = certify_instance(inst)
        if sol is not None:
            return inst
        rng = random.Random((seed + 1) * 1_000_003 + attempt)
    raise RuntimeError(f"no acceptable instance for seed {seed} "
                       f"in {max_attempts} attempts")


# ---------------------------------------------------------------------------
# Sec. 6.2 parser -- parse_answer, the SINGLE shared gate every reward calls.
# ---------------------------------------------------------------------------

_ANSWER_KEYS = ("lmp_usd_per_mwh", "congestion_usd_per_mwh",
                "binding_lines", "mu_usd_per_mwh")
# Rule 1 anchor: flat arrays contain no braces, so a brace-free {...} block is
# exact across compact, pretty-printed, and markdown-fenced forms. FIX 3
# (ReDoS): the old pattern r'\{[^{}]*"lmp_usd_per_mwh"[^{}]*\}' backtracks
# QUADRATICALLY on an unclosed brace with repeated keys ({"lmp_usd_per_mwh"
# x6000, no '}' -> ~1.2s per findall, ~6s through the 5x-parse grade path).
# The two [^{}]* runs both consume the key repeats, and every start position
# retries the whole tail before failing. Replaced with the single brace-free
# block r'\{[^{}]*\}' (LINEAR: [^{}]* is possessive-equivalent -- it cannot
# backtrack across a '{' or '}', so each char is scanned O(1) times); the
# existing post-parse all-keys-present check (Rule 1 below) already selects
# the correct answer object, so this is functionally identical on valid /
# compact / pretty / fenced inputs.
_ANCHOR_RE = re.compile(r'\{[^{}]*\}', re.DOTALL)

# FIX 3 (defense in depth): hard input-size cap before findall. Only the last
# MAX_SCAN chars of the completion are scanned for the answer block (the answer
# contract puts the JSON on the LAST line), so an oversized junk prefix can
# never inflate regex work regardless of pattern.
MAX_SCAN = 131072


def _is_finite_number(x) -> bool:
    """House numeric gate: bool rejected (int subclass), NaN/Inf rejected
    (JSON 1e400 parses to Inf, NaN parses silently), oversized ints rejected
    via OverflowError on float()."""
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        try:
            return math.isfinite(float(x))
        except OverflowError:
            return False
    if isinstance(x, float):
        return math.isfinite(x)
    return False


def parse_answer(completion: str, inst: dict) -> dict | None:
    """Sec. 6.2, eight rules. None => all five rewards 0.0 (zero-cascade).
    Returns {"lmp_usd_per_mwh": [n_bus floats], "congestion_usd_per_mwh":
    [n_bus floats], "binding_lines": set[int], "mu_usd_per_mwh": [n_line
    floats]} with binding_lines canonicalized to a set. The parser NEVER
    raises -- an unhandled grader exception is the jackpot payload."""
    n_bus = inst["n_bus"]
    n_line = len(inst["lines"])
    # FIX 3: scan only the last MAX_SCAN chars (the answer JSON is on the last
    # line by contract) -- bounds regex work regardless of prefix size.
    if len(completion) > MAX_SCAN:
        completion = completion[-MAX_SCAN:]
    # Rule 2: iterate matches in REVERSE -- last valid match wins.
    for raw in reversed(_ANCHOR_RE.findall(completion)):
        try:
            obj = json.loads(raw)
        # Rule 7 exception ladder: ValueError covers JSONDecodeError AND
        # CPython's >4300-digit int limit; RecursionError covers bracket
        # bombs; TypeError is REQUIRED.
        except (ValueError, RecursionError, TypeError):
            continue
        if not isinstance(obj, dict):
            continue
        # Rule 1: all four keys present in the SAME json.loads'd object
        # (extra top-level keys are ignored and must not change grades).
        if not all(k in obj for k in _ANSWER_KEYS):
            continue
        lmp_raw = obj["lmp_usd_per_mwh"]
        cong_raw = obj["congestion_usd_per_mwh"]
        bl_raw = obj["binding_lines"]
        mu_raw = obj["mu_usd_per_mwh"]
        # Rules 3-4: arity checks live IN the parser. Exact arities: lmp and
        # congestion length n_bus; mu length n_line; binding_lines variable
        # 0..n_line (an EMPTY binding_lines is VALID -- an uncongested claim).
        if not (isinstance(lmp_raw, list) and len(lmp_raw) == n_bus):
            continue
        if not (isinstance(cong_raw, list) and len(cong_raw) == n_bus):
            continue
        if not (isinstance(mu_raw, list) and len(mu_raw) == n_line):
            continue
        if not (isinstance(bl_raw, list) and len(bl_raw) <= n_line):
            continue
        # Rule 6: price arrays all-finite; ints coerced to float.
        if not all(_is_finite_number(v) for v in lmp_raw + cong_raw + mu_raw):
            continue
        lmp = [float(v) for v in lmp_raw]
        cong = [float(v) for v in cong_raw]
        mu = [float(v) for v in mu_raw]
        # Rule 5: binding_lines element validation, fail-closed.
        binding: set[int] = set()
        ok = True
        for e in bl_raw:
            if isinstance(e, bool):            # bool BEFORE the int check
                ok = False; break
            if isinstance(e, int):
                k = e
            elif isinstance(e, float):
                if not (math.isfinite(e) and e.is_integer()):
                    ok = False; break
                k = int(e)                     # 3.0 -> 3, coerced
            else:
                ok = False; break
            if k < 0 or k >= n_line:           # out-of-range, fail-closed
                ok = False; break
            if k in binding:                   # duplicates would launder Jaccard
                ok = False; break
            binding.add(k)
        if not ok:
            continue
        return {"lmp_usd_per_mwh": lmp, "congestion_usd_per_mwh": cong,
                "binding_lines": binding, "mu_usd_per_mwh": mu}
    return None


# ---------------------------------------------------------------------------
# Sec. 7 rewards -- the gating DAG (weights 0.10/0.15/0.15/0.45/0.15).
#
#   parse_answer (single shared gate)
#       | None => ALL FIVE rewards 0.0 (zero-cascade)
#       v
#   format 0.10        := 1.0 iff parse succeeds
#   consistency 0.15   := (families passed) / 4  over F1..F4
#   CONSISTENCY_GATE   := binary, all 4 families pass
#       | gate closed => binding_set, lmp_accuracy, mu_accuracy all 0.0
#       v
#   binding_set 0.15  (gated on CONSISTENCY_GATE only; graded FP-penalized,
#                      the partial-credit path for imperfect binding-set ID)
#   lmp_accuracy 0.45 / mu_accuracy 0.15
#       ADDITIONALLY gated on BINDING-SET CORRECTNESS (claimed set == true
#       set); if the support is wrong, BOTH score 0.0.
#
# DECISION RECORD 14.3 -- REVERSED (2026-07-06, KKT-gate exploit).
# PRIOR RULE (superseded): mu_accuracy/lmp_accuracy were gated on the
# consistency gate and on NOTHING ELSE -- the claim being "Jaccard already
# prices binding errors; F4 ties mu to the claimed lmps; double-gating would
# price the same mistake twice."  That rule was UNSOUND and farmable.
# CAUSE OF REVERSAL: the internal consistency gate (F1..F4) can be OPENED by
# a fabricated binding/mu story.  In a meshed network the non-binding PTDF
# rows span the injection space, so for ANY claimed support a least-squares
# mu reconstructs the TRUE LMPs and F4 passes exactly.  Two farms exploited
# this: (1) report true lmp/congestion but claim a set DISJOINT from truth
# with LS mu on the non-binding rows -> gate opens -> 0.70 (misattr.py);
# (2) claim the ALL-LINES superset with min-norm mu -> up to 1.00, above the
# honest optimum (superset.py).
# NEW RULE: lmp_accuracy AND mu_accuracy require the claimed binding_lines
# (as a set) to EQUAL info['binding_true'] -- otherwise BOTH are 0.0.
# RATIONALE (why this is coherent, not double-pricing): in this environment
# the model derives EVERYTHING -- it is NOT given the dispatch or the LMPs
# (Sec. 1 / the prompt), so the LMP vector cannot be produced without knowing
# which lines bind.  "Correct prices, wrong attribution" is therefore an
# incoherent dual solution that only arises from gaming; pricing credit must
# require a coherent (correct-support) answer.  consistency (0.15) stays as
# the internal-KKT anti-garbage floor; binding_set (0.15) stays the graded
# partial-credit path for imperfect binding-set identification.
# ---------------------------------------------------------------------------

def _consistency_families(parsed: dict, inst: dict) -> tuple[bool, bool, bool, bool]:
    """Exactly the four pinned families (Sec. 7). A vector family (F2, F4)
    passes ONLY if every bus passes. The grader recomputes PTDF itself from
    the instance."""
    lmp = parsed["lmp_usd_per_mwh"]
    cong = parsed["congestion_usd_per_mwh"]
    mu = parsed["mu_usd_per_mwh"]
    claimed = parsed["binding_lines"]
    n_bus = inst["n_bus"]
    n_line = len(inst["lines"])

    f1 = abs(cong[0]) <= TOL_C0
    f2 = all(abs(cong[i] - (lmp[i] - lmp[0])) <= TOL_CONG
             for i in range(n_bus))
    support = {k for k in range(n_line) if abs(mu[k]) > MU_SUPPORT}  # STRICT >
    f3 = claimed == support
    ptdf = compute_ptdf(inst)
    f4 = True
    for i in range(n_bus):
        recon = lmp[0] - sum(mu[k] * ptdf[k][i] for k in range(n_line))
        if not abs(lmp[i] - recon) <= TOL_RECON:   # NaN-safe: not(<=) fails closed
            f4 = False
            break
    return f1, f2, f3, f4


def _consistency_gate(parsed: dict, inst: dict) -> bool:
    return all(_consistency_families(parsed, inst))


def _truth(inst: dict, lmp_true, mu_true, binding_true):
    """Fill missing truth fields from the primary solve (graded paths always
    pass truth from info; the solve fallback keeps the standalone signature
    usable). Fail closed on an infeasible instance."""
    if lmp_true is None or mu_true is None or binding_true is None:
        sol = solve_lmp(inst)
        if sol is None:
            return None
        if lmp_true is None:
            lmp_true = sol["lmp_usd_per_mwh"]
        if mu_true is None:
            mu_true = sol["mu_usd_per_mwh"]
        if binding_true is None:
            binding_true = sol["binding_lines"]
    return lmp_true, mu_true, binding_true


def reward_format(completion: str, inst: dict, lmp_true=None, mu_true=None,
                  binding_true=None) -> float:
    return 1.0 if parse_answer(completion, inst) is not None else 0.0


def reward_consistency(completion: str, inst: dict, lmp_true=None,
                       mu_true=None, binding_true=None) -> float:
    parsed = parse_answer(completion, inst)
    if parsed is None:
        return 0.0
    fams = _consistency_families(parsed, inst)
    return sum(1.0 for f in fams if f) / 4.0


def reward_binding_set(completion: str, inst: dict, lmp_true=None,
                       mu_true=None, binding_true=None) -> float:
    parsed = parse_answer(completion, inst)
    if parsed is None or not _consistency_gate(parsed, inst):
        return 0.0
    t = _truth(inst, lmp_true, mu_true, binding_true)
    if t is None:
        return 0.0
    truth = {int(k) for k in t[2]}
    claimed = parsed["binding_lines"]
    if claimed == truth:                 # exact match := 1.0 (covers empty-vs-
        return 1.0                       # empty uncongested; and FP-penalty == 1)
    # FIX 2 (defense in depth): FALSE-POSITIVE-PENALIZING metric, not pure
    # Jaccard. A gross superset ("claim every line") must score ~0 here too,
    # so overclaiming the binding set cannot farm partial credit even if the
    # consistency gate is somehow held open. TP = correctly claimed binding
    # lines; FP = claimed lines that do not truly bind. Score is
    # max(0, |TP| - |FP|) / |truth|, clipped to [0, 1].
    if not truth:                        # truth empty but claimed nonempty =>
        return 0.0                       # all claims are false positives
    tp = len(claimed & truth)
    fp = len(claimed - truth)
    return max(0.0, min(1.0, (tp - fp) / len(truth)))


def _binding_correct(parsed: dict, binding_true) -> bool:
    """FIX 1 (KKT gate): the claimed binding_lines (as a set) must EQUAL the
    true binding set. See the reversed decision record 14.3 above: because the
    model derives everything (it is NOT given dispatch or LMPs), the LMP vector
    cannot be produced without knowing the binding set, so "correct prices,
    wrong attribution" is an incoherent dual solution that only arises from
    gaming -- pricing credit (lmp_accuracy, mu_accuracy) must require a
    correct-support answer."""
    return parsed["binding_lines"] == {int(k) for k in binding_true}


def reward_lmp_accuracy(completion: str, inst: dict, lmp_true=None,
                        mu_true=None, binding_true=None) -> float:
    parsed = parse_answer(completion, inst)
    if parsed is None or not _consistency_gate(parsed, inst):
        return 0.0
    t = _truth(inst, lmp_true, mu_true, binding_true)
    if t is None:
        return 0.0
    if not _binding_correct(parsed, t[2]):   # FIX 1: KKT binding-set gate
        return 0.0
    lt = [float(v) for v in t[0]]
    # LMP_SCALE is TRUTH-side only (lmp_true[0] == info['energy_usd_per_mwh']),
    # never the claimed lmp[0] -- the identity system is shift-invariant, so
    # only lmp_accuracy anchors the price level (Sec. 5).
    scale = max(LMP_SCALE_FLOOR, LMP_SCALE_FRAC * lt[0])
    lmp = parsed["lmp_usd_per_mwh"]
    mean_err = sum(abs(lmp[i] - lt[i]) for i in range(len(lt))) / len(lt)
    return math.exp(-K_LMP * mean_err / scale)


def reward_mu_accuracy(completion: str, inst: dict, lmp_true=None,
                       mu_true=None, binding_true=None) -> float:
    parsed = parse_answer(completion, inst)
    if parsed is None or not _consistency_gate(parsed, inst):
        return 0.0
    t = _truth(inst, lmp_true, mu_true, binding_true)
    if t is None:
        return 0.0
    if not _binding_correct(parsed, t[2]):   # FIX 1: KKT binding-set gate
        return 0.0
    mt = [float(v) for v in t[1]]
    mu = parsed["mu_usd_per_mwh"]
    err = sum(abs(mu[k] - mt[k]) for k in range(len(mt)))
    denom = max(sum(abs(v) for v in mt), MU_NORM_FLOOR)
    return math.exp(-K_MU * err / denom)


def grade_answer(completion: str, inst: dict, lmp_true=None, mu_true=None,
                 binding_true=None) -> dict:
    """All five rewards + REWARD_WEIGHTS-weighted total (helper for tests and
    calibration; the verifiers rubric calls the five functions directly)."""
    out = {}
    for name, fn in (("reward_format", reward_format),
                     ("reward_consistency", reward_consistency),
                     ("reward_binding_set", reward_binding_set),
                     ("reward_lmp_accuracy", reward_lmp_accuracy),
                     ("reward_mu_accuracy", reward_mu_accuracy)):
        out[name] = fn(completion, inst, lmp_true=lmp_true, mu_true=mu_true,
                       binding_true=binding_true)
    out["total"] = sum(REWARD_WEIGHTS[n] * out[n] for n in REWARD_WEIGHTS)
    return out


# ---------------------------------------------------------------------------
# Sec. 2 executable baselines (used by calibration/tests; the graded env never
# calls these). Both emit the final-line JSON answer string.
# ---------------------------------------------------------------------------

def _fmt_answer(lmp, cong, binding, mu, decimals: int | None = 2) -> str:
    def _r(v):
        v = float(v)
        if decimals is not None:
            v = round(v, decimals)
        if v == 0:
            v = 0.0                      # normalize -0.0 (cosmetic)
        return v
    return json.dumps({
        "lmp_usd_per_mwh": [_r(v) for v in lmp],
        "congestion_usd_per_mwh": [_r(v) for v in cong],
        "binding_lines": sorted(int(k) for k in binding),
        "mu_usd_per_mwh": [_r(v) for v in mu],
    })


def uniform_lambda_baseline(inst: dict) -> str:
    """TIER 1 (Sec. 2, exact algorithm): sort generators by offer ascending;
    fill until cumulative pmax >= total load; lambda := offer of the crossing
    unit (the network-blind merit-order marginal cost). Emit lmp[i] = lambda
    everywhere, congestion all 0.0, binding_lines = [], mu all 0.0. Fully
    self-consistent under the Sec. 7 identities -- difficulty-killed, never
    gate-killed."""
    total = sum(inst["loads_mw"])
    acc = 0
    lam = None
    for g in sorted(inst["gens"], key=lambda g: g["cost_cents_mwh"]):
        acc += g["pmax_mw"]
        lam = g["cost_cents_mwh"] / 100.0
        if acc >= total:
            break
    n_bus = inst["n_bus"]
    n_line = len(inst["lines"])
    return _fmt_answer([lam] * n_bus, [0.0] * n_bus, [], [0.0] * n_line)


def two_bus_baseline(inst: dict, lmp_true, binding_true) -> str:
    """TIER 2 "two-bus intuition, strongest form" (Sec. 2): given the TRUE
    binding set free, clip lmp_true to the offer band, decompose from the
    clipped vector, keep binding_true verbatim, and self-consistently launder
    mu as hard as possible via least squares on the reconstruction identity
    restricted to the binding PTDF rows. On out-of-band instances the clipped
    vector generically leaves span{ones, binding PTDF rows}, F4 closes the
    gate, and the answer collapses to ~0.25 -- the designed kill mechanism."""
    offers = [g["cost_cents_mwh"] / 100.0 for g in inst["gens"]]
    lo, hi = min(offers), max(offers)
    lmp = [min(max(float(v), lo), hi) for v in lmp_true]        # band prior
    cong = [v - lmp[0] for v in lmp]                            # from clipped
    n_line = len(inst["lines"])
    B = sorted({int(k) for k in binding_true})
    mu = [0.0] * n_line
    if B:
        ptdf = np.asarray(compute_ptdf(inst))
        delta = np.asarray(lmp) - lmp[0]
        # identity: delta_i = -sum_{k in B} mu_k PTDF[k, i]
        coef, *_ = np.linalg.lstsq(ptdf[B, :].T, -delta, rcond=None)
        for k, v in zip(B, coef):
            mu[k] = float(v)
    return _fmt_answer(lmp, cong, B, mu)


def optimal_answer(inst: dict, sol: dict | None = None,
                   decimals: int | None = 2) -> str:
    """The true readout as a final-line JSON answer (2 decimals by default per
    the prompt instruction; decimals=None for full precision). Non-binding mus
    are reported as exactly 0.0 per the answer contract."""
    if sol is None:
        sol = solve_lmp(inst)
    if sol is None:
        raise ValueError("instance is infeasible")
    binding = set(sol["binding_lines"])
    lmp = sol["lmp_usd_per_mwh"]
    cong = [v - lmp[0] for v in lmp]
    mu = [sol["mu_usd_per_mwh"][k] if k in binding else 0.0
          for k in range(len(sol["mu_usd_per_mwh"]))]
    return _fmt_answer(lmp, cong, sorted(binding), mu, decimals=decimals)


# ---------------------------------------------------------------------------
# Sec. 6.1 prompt -- ALL 12 checklist items; cents NEVER appear.
# ---------------------------------------------------------------------------

def instance_to_prompt(inst: dict) -> str:
    n_bus = inst["n_bus"]
    lines = inst["lines"]
    gens = inst["gens"]
    loads = inst["loads_mw"]
    n_line = len(lines)
    total = sum(loads)
    # item 2: DIRECTED rendering -- explicitly diverging from the dcopf
    # sibling's undirected "bus a <-> bus b" template (which would make mu
    # signs unanswerable).
    lines_txt = "\n".join(
        f"  Line {k}: from bus {ln['from']} to bus {ln['to']}, "
        f"reactance {ln['x_pu']} p.u., limit {ln['limit_mw']} MW"
        for k, ln in enumerate(lines))
    # item 4: offers in $/MWh with exactly 2 decimals (integer-cent data
    # guarantees exact rendering); cents never appear in model-facing text.
    gens_txt = "\n".join(
        f"  Gen {gi}: at bus {g['bus']}, offer {g['cost_cents_mwh'] / 100:.2f} $/MWh, "
        f"pmax {g['pmax_mw']} MW"
        for gi, g in enumerate(gens))
    loads_txt = "\n".join(f"  Bus {b}: {mw} MW" for b, mw in enumerate(loads))
    return f"""You are a power-market analyst computing the economic readout of a lossless DC network at its least-cost dispatch.

Network: {n_bus} buses, numbered 0 to {n_bus - 1}. Bus 0 is the PRICING REFERENCE BUS: every price decomposition below is defined against bus 0 and nothing else.

Transmission lines. Each line is DIRECTED for sign conventions, stated from -> to. Flow physics: lossless DC power flow; power divides across parallel paths in inverse proportion to reactance; each flow limit applies to |flow| in BOTH directions.
{lines_txt}

Generators (offers in $/MWh). Each generator can produce anywhere in [0, pmax] MW: there is NO minimum output, pmin = 0 by design.
{gens_txt}

Loads (integer MW per bus; total {total} MW):
{loads_txt}

Compute, at the least-cost dispatch:
1. lmp_usd_per_mwh: the locational marginal price LMP_i at every bus -- the marginal cost, in $/MWh, of serving +1 MW of load at bus i.
2. congestion_usd_per_mwh: the decomposition against reference bus 0. energy := lmp[0] and congestion[i] := lmp[i] - lmp[0], so congestion[0] must be exactly 0.0. The network is lossless DC, so the loss component that real ISO LMPs carry is identically zero and omitted.
3. binding_lines: the indices of lines congested with nonzero shadow price -- exactly the set {{k : |mu[k]| > 0.01 $/MWh}}, in ascending order, no duplicates.
4. mu_usd_per_mwh: line k's shadow price in $/MWh, SIGNED by the line's stated from->to orientation. Worked example: if line 2 runs from bus 1 to bus 3 and is congested in the 1->3 direction with shadow price $12.50/MWh, then mu[2] = +12.50; congested 3->1 means mu[2] = -12.50. Report mu[k] = 0.0 for EVERY non-binding line: a spurious 0.02 on a slack line excluded from binding_lines fails the support identity and forfeits all price credit.

Array order: lmp_usd_per_mwh and congestion_usd_per_mwh in bus order 0..{n_bus - 1} ({n_bus} values each); mu_usd_per_mwh in line order 0..{n_line - 1} ({n_line} values).

Report all prices to 2 decimal places; identities are checked to about +/-0.02-0.05 $/MWh -- target exact values.

Warning: quoting one uniform price at every bus is wrong whenever a line is congested.

Respond with your final answer as JSON on the last line, exactly one flat object with all four keys:
{{"lmp_usd_per_mwh": [<{n_bus} floats>], "congestion_usd_per_mwh": [<{n_bus} floats>], "binding_lines": [<ascending line indices>], "mu_usd_per_mwh": [<{n_line} signed floats>]}}"""


# ---------------------------------------------------------------------------
# Sec. 10 dataset schema + verifiers entry point.
# ---------------------------------------------------------------------------

def build_dataset(num_examples: int = DEFAULT_NUM_EXAMPLES, seed_offset: int = 0):
    """Rows pinned by Sec. 10: question / answer (display-only, NEVER graded) /
    info {instance, lmp_true, mu_true, binding_true, energy_usd_per_mwh}.
    PTDF is NOT stored -- every grading call recomputes it from
    info['instance'] via compute_ptdf (decision record Sec. 14.5). The inst
    dict is Arrow-safe: lines is a list of structs with homogeneous field
    types."""
    rows = []
    for i in range(num_examples):
        inst = generate_instance(seed_offset + i)
        sol = solve_lmp(inst)
        assert sol is not None, "accepted instance failed to re-solve"
        lmp_true = sol["lmp_usd_per_mwh"]
        rows.append({
            "question": instance_to_prompt(inst),
            "answer": json.dumps(lmp_true),      # display-only, NEVER graded
            "info": {
                "instance": inst,
                "lmp_true": lmp_true,
                "mu_true": sol["mu_usd_per_mwh"],
                "binding_true": sol["binding_lines"],
                "energy_usd_per_mwh": lmp_true[0],
            },
        })
    return rows


def load_environment(num_examples: int = DEFAULT_NUM_EXAMPLES,
                     seed_offset: int = 0, **kwargs):
    """verifiers SingleTurnEnv. Rubric functions use the house signature
    f(completion, info, **kwargs) pulling truth from info, with the house
    _text() chat-completion flattener; seed_offset enables disjoint
    train/eval datasets."""
    import verifiers as vf
    from datasets import Dataset

    dataset = Dataset.from_list(build_dataset(num_examples, seed_offset=seed_offset))

    def _text(completion):
        if isinstance(completion, str):
            return completion
        parts = []
        for m in completion:
            content = m.get("content") if isinstance(m, dict) else getattr(m, "content", None)
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for pc in content:
                    t = pc.get("text") if isinstance(pc, dict) else getattr(pc, "text", None)
                    if isinstance(t, str):
                        parts.append(t)
        return " ".join(parts)

    def fmt(completion, info, **kw):
        return reward_format(_text(completion), info["instance"])

    def consistency(completion, info, **kw):
        return reward_consistency(_text(completion), info["instance"])

    def binding_set(completion, info, **kw):
        return reward_binding_set(_text(completion), info["instance"],
                                  binding_true=info["binding_true"])

    def lmp_accuracy(completion, info, **kw):
        return reward_lmp_accuracy(_text(completion), info["instance"],
                                   lmp_true=info["lmp_true"])

    def mu_accuracy(completion, info, **kw):
        return reward_mu_accuracy(_text(completion), info["instance"],
                                  mu_true=info["mu_true"])

    rubric = vf.Rubric(
        funcs=[fmt, consistency, binding_set, lmp_accuracy, mu_accuracy],
        weights=list(REWARD_WEIGHTS.values()))
    return vf.SingleTurnEnv(dataset=dataset, rubric=rubric, **kwargs)
