"""Calibration harness: class mix, out-of-band fraction (with side
decomposition), the rung ladder, rejection decomposition, and the
decay-constant fit (SPEC v7-v2 §9).

Headline metrics per config: the **class mix** (zero-binding / one /
two-plus; targets ~15-20% / ~50% / ~30%), the **out-of-band fraction**
(target 25-35%, side decomposition below-cheapest / above-priciest /
negative published because the tiered stack is asymmetric), and the **rung
ladder** — uniform-lambda / two-bus-given-set / all-zeros / optimal median
AND mean total rewards, graded through the REAL reward stack.  SHIP GATE
(hard): MEAN total-reward separation >= 0.08 between adjacent rungs
uniform-lambda < two-bus(binding-set-given) < optimal.  The gate is measured
on the MEAN, not the median: the two-bus baseline is deliberately BIMODAL
(~1.0 on in-band instances, ~0.21 on out-of-band ones — the designed kill),
and since out-of-band is < 50% the median two-bus instance sits at the
in-band mode (~1.0), reading a spurious 0.000 two-bus -> optimal separation
that hides the entire kill; the mean integrates over both modes and recovers
the real ~0.34 separation.  Both median and mean ladders are printed for
transparency, and the per-class breakdown keeps the separation visible on
the out-of-band slice where it actually lives.  Secondary: the
§4.4 rejection decomposition over raw draws under honest names
(interval-crossing counted separately from true-kink; budget accept-rate,
not gate-rate), the congested nodal-spread median ($25-60 band), the
decay-constant fit k_hat, and the honest-rounding pass rate (gate-22
analogue — must be 100%).

    python calibration/measure.py --n 200

The default n=200 sweep is ~10 configs x n instances x ~5 grading calls
plus a k-draw rejection probe per config (k scales with --n); at the
spike's ~10 ms/instance budget expect a few minutes.  Use --n 50 for a
quick pass.  Results land in calibration/sweep_results.json; the measured
uniform-lambda median on the shipped config is printed as the CEILING
constant to write into tests/test_validation.py gate 2 (measurement
supersedes the §2 prose expectation — record conflicts in CALIBRATION.md).

Both baselines are MECHANICAL algorithms pinned verbatim in §2 — this file
is their single implementation; tests/test_validation.py imports them from
here so two implementers cannot drift.
"""

import sys, os, json, math, argparse, random
from statistics import mean, median

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from nodal_pricing_lmp import (
    generate_instance, build_instance, solve_lmp, compute_ptdf,
    mu_identifiability, reward_format, reward_consistency,
    reward_binding_set, reward_lmp_accuracy, reward_mu_accuracy,
    DEFAULT_GEN_CONFIG, REWARD_WEIGHTS,
)

# ---- §5 truth-side constants, re-declared as literals from the spec table
MU_FLOOR      = 0.50    # weak-mu floor on the PRIMAL-binding set (§4.4)
TOL_BIND_FLOW = 1e-6    # primal-binding detection: |flow| >= limit - tol (MW)
LMP_CAP       = 2000.0  # pathological-leverage reject (§4.4)
FD_EPS        = 0.5     # FD probe perturbation, MW (spike-pinned)
TOL_FD        = 0.01    # FD symmetric quotient vs LMP (§4.3)
TOL_KINK      = 0.01    # FD left-right quotient agreement (§4.3)
TOL_SPAN      = 1e-6    # alternate-support projection residual (§4.4)

# Weights pinned by §7; assert the module agrees, then use literals so
# nothing here depends on REWARD_WEIGHTS' key names.
W = (0.10, 0.15, 0.15, 0.45, 0.15)   # format, consistency, binding, lmp, mu
assert sorted(REWARD_WEIGHTS.values()) == sorted(W)


def total(g):
    return sum(w * v for w, v in zip(W, g))


# ------------------------------------------------------------ answer plumbing

def round2(xs):
    return [round(float(x), 2) for x in xs]


def make_answer(lmp, cong, binding, mu):
    """The §6 flat answer object (flat arrays only, four pinned keys)."""
    return {"lmp_usd_per_mwh": list(lmp),
            "congestion_usd_per_mwh": list(cong),
            "binding_lines": list(binding),
            "mu_usd_per_mwh": list(mu)}


def answer_comp(ans):
    return json.dumps(ans)


def grade5(completion, inst, lmp_t, mu_t, bind_t):
    kw = dict(lmp_true=lmp_t, mu_true=mu_t, binding_true=bind_t)
    return (reward_format(completion, inst),
            reward_consistency(completion, inst),
            reward_binding_set(completion, inst, **kw),
            reward_lmp_accuracy(completion, inst, **kw),
            reward_mu_accuracy(completion, inst, **kw))


# ------------------------------------------------------------ §2 baselines

def uniform_lambda_baseline(inst):
    """TIER 1 'uniform lambda' — §2 exact algorithm: sort generators by
    offer ascending; fill until cumulative pmax >= total load; lambda :=
    offer of the unit that crosses.  Emit lmp[i] = lambda everywhere,
    congestion all 0.0, binding_lines = [], mu all 0.0.  Fully
    self-consistent under the §7 identities by construction."""
    total_load = sum(inst["loads_mw"])
    lam, cum = None, 0
    for g in sorted(inst["gens"], key=lambda g: g["cost_cents_mwh"]):
        cum += g["pmax_mw"]
        lam = g["cost_cents_mwh"] / 100.0
        if cum >= total_load:
            break
    nb, nl = inst["n_bus"], len(inst["lines"])
    return make_answer([round(lam, 2)] * nb, [0.0] * nb, [], [0.0] * nl)


def two_bus_baseline(inst, lmp_true, binding_true):
    """TIER 2 'two-bus intuition, strongest form' — §2 mechanical
    construction, given the TRUE binding set free:
      lmp[i]        := clip(lmp_true[i], [min offer, max offer])
      congestion[i] := lmp[i] - lmp[0]           (from the clipped vector)
      binding_lines := binding_true verbatim
      mu            := least-squares solution of the reconstruction
                       identity restricted to the given binding rows
                       (self-consistently launders as hard as possible).
    On in-band instances the clip is the identity (near-exact); on
    out-of-band instances the clipped vector generically leaves
    span{ones, binding PTDF rows} and F4 closes the gate."""
    off = [g["cost_cents_mwh"] / 100.0 for g in inst["gens"]]
    lo, hi = min(off), max(off)
    lmp = [min(max(float(v), lo), hi) for v in lmp_true]
    cong = [v - lmp[0] for v in lmp]
    nl = len(inst["lines"])
    mu = [0.0] * nl
    bt = sorted(binding_true)
    if bt:
        P = np.array(compute_ptdf(inst), dtype=float)
        A = -P[bt, :].T             # lmp[i] - lmp[0] = -sum_k mu_k * PTDF_ki
        x, *_ = np.linalg.lstsq(A, np.array(cong, dtype=float), rcond=None)
        for k, v in zip(bt, x):
            mu[k] = float(v)
    return make_answer(round2(lmp), round2(cong), bt, round2(mu))


def all_zeros_answer(inst):
    """Published ladder row: the zero-knowledge constant answer (gate 19)."""
    nb, nl = inst["n_bus"], len(inst["lines"])
    return make_answer([0.0] * nb, [0.0] * nb, [], [0.0] * nl)


# ----------------------------------------------- §4.4 rejection decomposition

REJECT_NAMES = [
    "primal-infeasible",        # dominant cost — budget accept-rate (§9)
    "pathological-leverage",    # |LMP| > 2000 numerical filter, NOT a price cap
    "weak-mu",                  # primal-binding set != {k: |mu_k| >= MU_FLOOR}
    "mu-rank-deficient",        # [ones; binding PTDF rows] loses row rank
    "alternate-support-span",   # slack row within TOL_SPAN of binding span
    "fd-probe-infeasible",      # one-sided probe infeasible == kink (None-guard)
    "fd-interval-crossing",     # kink clears at eps/8: generator-bound breakpoint
    "fd-true-kink",             # genuine value-function kink: non-unique duals
    "fd-sym-mismatch",          # FD quotient disagrees with the LMP
    "fd-binding-flip",          # FD probe flips the binding set
]


def _primal_binding(inst, sol):
    return {k for k, (f, ln) in enumerate(zip(sol["flows_mw"], inst["lines"]))
            if abs(f) >= ln["limit_mw"] - TOL_BIND_FLOW}


def _perturbed(inst, i, eps):
    """Load probe copy — NO clamping at 0: negative demand = injection,
    legal in the LP and correct for the derivative (§4.3)."""
    loads = [float(v) for v in inst["loads_mw"]]
    loads[i] += eps
    out = dict(inst)
    out["loads_mw"] = loads
    return out


def _fd_reject(inst, sol):
    """§4.3 probe on EVERY bus (including zero-load buses), classified into
    the honest §4.4 buckets.  Uses primal objective values only."""
    V0 = sol["cost_usd"]
    lmp = sol["lmp_usd_per_mwh"]
    base_bind = _primal_binding(inst, sol)
    for i in range(inst["n_bus"]):
        sp = solve_lmp(_perturbed(inst, i, +FD_EPS))
        sm = solve_lmp(_perturbed(inst, i, -FD_EPS))
        if sp is None or sm is None:
            return "fd-probe-infeasible"
        right = (sp["cost_usd"] - V0) / FD_EPS
        left = (V0 - sm["cost_usd"]) / FD_EPS
        if abs(right - left) > TOL_KINK:
            e8 = FD_EPS / 8.0            # disambiguation re-probe (§4.3)
            sp8 = solve_lmp(_perturbed(inst, i, +e8))
            sm8 = solve_lmp(_perturbed(inst, i, -e8))
            if sp8 is None or sm8 is None:
                return "fd-probe-infeasible"
            r8 = (sp8["cost_usd"] - V0) / e8
            l8 = (V0 - sm8["cost_usd"]) / e8
            return ("fd-interval-crossing" if abs(r8 - l8) <= TOL_KINK
                    else "fd-true-kink")
        sym = (sp["cost_usd"] - sm["cost_usd"]) / (2 * FD_EPS)
        if abs(sym - lmp[i]) > TOL_FD:
            return "fd-sym-mismatch"
        if (_primal_binding(inst, sp) != base_bind
                or _primal_binding(inst, sm) != base_bind):
            return "fd-binding-flip"
    return None


def classify_reject(inst):
    """Harness-side §4.4 acceptance pipeline over a RAW draw, built only
    from spec primitives (solve_lmp objectives, compute_ptdf,
    mu_identifiability) so the published decomposition is independent of
    generation internals.  Returns None (accept) or a §4.4 reject name."""
    sol = solve_lmp(inst)
    if sol is None:
        return "primal-infeasible"
    lmp, mu = sol["lmp_usd_per_mwh"], sol["mu_usd_per_mwh"]
    if max(abs(v) for v in lmp) > LMP_CAP:
        return "pathological-leverage"
    pb = _primal_binding(inst, sol)
    if pb != {k for k, v in enumerate(mu) if abs(v) >= MU_FLOOR}:
        return "weak-mu"
    bt = sorted(pb)
    if bt and not mu_identifiability(inst, bt):
        return "mu-rank-deficient"
    if bt:
        P = np.array(compute_ptdf(inst), dtype=float)
        A = P[bt, :].T
        for k in range(len(inst["lines"])):
            if k in pb:
                continue
            nrm = float(np.linalg.norm(P[k]))
            if nrm == 0.0:
                return "alternate-support-span"
            rn = P[k] / nrm
            x, *_ = np.linalg.lstsq(A, rn, rcond=None)
            if float(np.linalg.norm(rn - A @ x)) < TOL_SPAN:
                return "alternate-support-span"
    return _fd_reject(inst, sol)


def rejection_probe(cfg, k, seed_base=900_000):
    """Raw draws through the SAME acceptance predicate generation applies;
    k scales with --n so a quick pass stays quick."""
    counts = {name: 0 for name in REJECT_NAMES}
    accepted = 0
    full = dict(DEFAULT_GEN_CONFIG)
    full.update(cfg)
    for i in range(k):
        rng = random.Random(seed_base + i)
        verdict = classify_reject(build_instance(rng, **full))
        if verdict is None:
            accepted += 1
        else:
            counts[verdict] += 1
    return accepted / k, counts


# ------------------------------------------------------------- measurement

def _k_hat(inst, lmp_t, mu_t, bind_t):
    """Fit of the decay constant: a +$5 uniform shift passes every identity
    (shift-invariance), so lmp credit = exp(-k*5/scale) inverts to k."""
    lu = [v + 5.0 for v in lmp_t]
    a = answer_comp(make_answer(lu, [v - lu[0] for v in lu], bind_t, mu_t))
    acc = reward_lmp_accuracy(a, inst, lmp_true=lmp_t, mu_true=mu_t,
                              binding_true=bind_t)
    scale = max(5.0, 0.10 * lmp_t[0])
    return -math.log(max(acc, 1e-12)) * scale / 5.0


def measure_instance(inst):
    sol = solve_lmp(inst)
    assert sol is not None, "accepted instance did not solve"
    lmp_t = list(sol["lmp_usd_per_mwh"])
    mu_t = list(sol["mu_usd_per_mwh"])
    bind_t = sorted(sol["binding_lines"])
    off = [g["cost_cents_mwh"] / 100.0 for g in inst["gens"]]
    lo, hi = min(off), max(off)
    below = any(v < lo - 0.01 for v in lmp_t)
    above = any(v > hi + 0.01 for v in lmp_t)

    def tot(ans):
        return total(grade5(answer_comp(ans), inst, lmp_t, mu_t, bind_t))

    opt_ans = make_answer(round2(lmp_t), round2([v - lmp_t[0] for v in lmp_t]),
                          bind_t, round2(mu_t))
    g_opt = grade5(answer_comp(opt_ans), inst, lmp_t, mu_t, bind_t)
    return {
        "class": ("zero" if not bind_t else
                  "one" if len(bind_t) == 1 else "two-plus"),
        "oob": below or above,
        "below": below, "above": above,
        "negative": any(v < -0.01 for v in lmp_t),
        "spread": (max(lmp_t) - min(lmp_t)) if bind_t else 0.0,
        "ul": tot(uniform_lambda_baseline(inst)),
        "tb": tot(two_bus_baseline(inst, lmp_t, bind_t)),
        "zeros": tot(all_zeros_answer(inst)),
        "opt": total(g_opt),
        "opt_full_consistency": g_opt[1] == 1.0,   # gate-22 analogue
        "k_hat": _k_hat(inst, lmp_t, mu_t, bind_t),
    }


def measure_config(cfg, n, probe_k):
    rows = [measure_instance(generate_instance(s, **cfg)) for s in range(n)]
    oob = [r for r in rows if r["oob"]]
    cong = [r for r in rows if r["class"] != "zero"]
    per_class = {}
    for cls in ("zero", "one", "two-plus", "oob"):
        sub = oob if cls == "oob" else [r for r in rows if r["class"] == cls]
        per_class[cls] = ({"n": 0} if not sub else {
            "n": len(sub),
            "uniform_lambda": median(r["ul"] for r in sub),
            "two_bus_given_set": median(r["tb"] for r in sub),
            "all_zeros": median(r["zeros"] for r in sub),
            "optimal": median(r["opt"] for r in sub),
        })
    # The ship gate is measured on MEAN separation, not median.  The Tier-2
    # two-bus baseline is deliberately BIMODAL: it scores ~1.0 on in-band
    # instances (the clip is the identity) and ~0.21 on out-of-band instances
    # (the clipped price vector leaves the binding-row span, F4 closes the
    # gate — the designed kill).  Because out-of-band is < 50% of instances,
    # the MEDIAN two-bus instance is in-band at ~1.0, which reads a 0.000
    # two-bus -> optimal separation and hides the entire kill on the median.
    # The MEAN (~0.66) integrates over both modes, so it recovers the real
    # ~0.34 separation the out-of-band slice actually produces.  Mean is the
    # correct instrument for a bimodal baseline; the median ladder is still
    # printed for transparency and the per-class breakdown keeps the
    # separation visible on exactly the slice (out-of-band) where it lives.
    ladder = {
        "uniform_lambda": median(r["ul"] for r in rows),
        "two_bus_given_set": median(r["tb"] for r in rows),
        "all_zeros": median(r["zeros"] for r in rows),
        "optimal": median(r["opt"] for r in rows),
    }
    ladder_mean = {
        "uniform_lambda": mean(r["ul"] for r in rows),
        "two_bus_given_set": mean(r["tb"] for r in rows),
        "all_zeros": mean(r["zeros"] for r in rows),
        "optimal": mean(r["opt"] for r in rows),
    }
    accept_rate, rejects = rejection_probe(cfg, probe_k)
    return {
        "n": n,
        "class_mix": {cls: sum(r["class"] == cls for r in rows) / n
                      for cls in ("zero", "one", "two-plus")},
        "oob_fraction": len(oob) / n,
        "oob_sides": {s: (sum(r[s] for r in oob) / len(oob) if oob else 0.0)
                      for s in ("below", "above", "negative")},
        "ladder": ladder,
        "ladder_mean": ladder_mean,
        # median separations kept for transparency (they read ~0 on the
        # two-bus -> optimal rung by construction — the bimodal artifact)
        "separation_ul_to_tb_median": ladder["two_bus_given_set"] - ladder["uniform_lambda"],
        "separation_tb_to_opt_median": ladder["optimal"] - ladder["two_bus_given_set"],
        # SHIP GATE separations: mean, the correct instrument for a bimodal
        # baseline (the ~0.34 two-bus -> optimal kill lives here)
        "separation_ul_to_tb": ladder_mean["two_bus_given_set"] - ladder_mean["uniform_lambda"],
        "separation_tb_to_opt": ladder_mean["optimal"] - ladder_mean["two_bus_given_set"],
        "per_class": per_class,
        "spread_median_congested": median(r["spread"] for r in cong) if cong else 0.0,
        "k_hat_median": median(r["k_hat"] for r in rows),
        "rounded_truth_pass_rate": sum(r["opt_full_consistency"]
                                       and r["opt"] >= 0.95 for r in rows) / n,
        "optimal_min": min(r["opt"] for r in rows),
        "accept_rate": accept_rate,
        "rejects": rejects,
        "probe_k": probe_k,
    }


# ------------------------------------------------------------------- sweep

# Sweep knobs (§9): out-of-band is moved by the INTERACTION of
# congestion_bias/tight_frac (primary dial) and extra_edge_prob
# (multiplier); the two-plus class needs the n_bus draw weighted 7-10.
# Keys must match DEFAULT_GEN_CONFIG in the main module; unknown keys are
# remapped by unique bidirectional-substring match or the config is
# SKIPPED LOUDLY — the sweep never silently measures the default config.
# tight_frac is a BRACKETED (lo, hi) band -- build_instance draws
# rng.uniform(*band), so a scalar crashes mid-sweep (TypeError). The four
# tight_frac configs below are the spec Sec. 9 bracketed configs (tuples),
# NOT scalars. resolve_config's pre-flight now also checks value SHAPE against
# DEFAULT_GEN_CONFIG (tuple-vs-scalar mismatch -> SKIP LOUDLY) so this drift
# can never burn a sweep again.
SWEEP = [
    ("tight-limits",   {"tight_frac": (0.05, 0.30)}),
    ("loose-limits",   {"tight_frac": (0.09, 0.25)}),
    ("more-chords",    {"extra_edge_prob": 0.55}),
    ("chords+tight",   {"extra_edge_prob": 0.55, "tight_frac": (0.05, 0.30)}),
    ("interpolated",   {"extra_edge_prob": 0.40, "congestion_bias": 0.58,
                        "tight_frac": (0.09, 0.30)}),
    ("bias-high",      {"congestion_bias": 0.70}),
    ("big-buses",      {"n_bus_range": (7, 10)}),
    ("re-tier-gens",   {"n_gen_range": (4, 6)}),
]


def _shape_ok(default_val, v) -> bool:
    """FIX 4: value SHAPE must match DEFAULT_GEN_CONFIG -- a bracketed
    (lo, hi) knob (e.g. tight_frac, reactance_range, n_bus_range) needs a
    tuple/list, a scalar knob needs a scalar. A tuple-vs-scalar mismatch would
    crash build_instance at rng.uniform(*band); catch it in pre-flight and SKIP
    LOUDLY (same treatment as an unknown name) so shape drift never burns a
    sweep. A tuple must also match the reference length."""
    ref_seq = isinstance(default_val, (tuple, list))
    got_seq = isinstance(v, (tuple, list))
    if ref_seq != got_seq:
        return False
    if ref_seq and len(v) != len(default_val):
        return False
    return True


def resolve_config(cfg):
    """Map sweep knob names onto DEFAULT_GEN_CONFIG keys.  Exact match
    first; else a unique bidirectional-substring match with a printed
    note; else None -> the config is skipped loudly.  FIX 4: after the name
    resolves, the value SHAPE is checked against DEFAULT_GEN_CONFIG (tuple-vs-
    scalar / wrong-length mismatch -> SKIP LOUDLY, same as an unknown name)."""
    out = {}
    for k, v in cfg.items():
        if k in DEFAULT_GEN_CONFIG:
            key = k
        else:
            cands = [dk for dk in DEFAULT_GEN_CONFIG if k in dk or dk in k]
            if len(cands) == 1:
                print(f"  NOTE: knob '{k}' remapped to DEFAULT_GEN_CONFIG "
                      f"key '{cands[0]}'")
                key = cands[0]
            else:
                print(f"  SKIP: knob '{k}' not in DEFAULT_GEN_CONFIG "
                      f"(candidates: {cands or 'none'}) — rename to match the generator")
                return None
        if not _shape_ok(DEFAULT_GEN_CONFIG[key], v):
            print(f"  SKIP: knob '{key}' value {v!r} has the wrong SHAPE "
                  f"(default is {DEFAULT_GEN_CONFIG[key]!r}) — a bracketed "
                  f"(lo, hi) knob needs a tuple, a scalar knob needs a scalar")
            return None
        out[key] = v
    return out


def fmt(label, r):
    cm, lad, ladm = r["class_mix"], r["ladder"], r["ladder_mean"]
    return (f"{label:<18} | {cm['zero']*100:4.0f}/{cm['one']*100:3.0f}/"
            f"{cm['two-plus']*100:3.0f}% | {r['oob_fraction']*100:5.1f}% | "
            f"{lad['uniform_lambda']:5.3f} {lad['two_bus_given_set']:5.3f} "
            f"{lad['all_zeros']:5.3f} {lad['optimal']:5.3f} | "
            f"{ladm['uniform_lambda']:5.3f} {ladm['two_bus_given_set']:5.3f} "
            f"{ladm['all_zeros']:5.3f} {ladm['optimal']:5.3f} | "
            f"{r['separation_ul_to_tb']:6.3f} {r['separation_tb_to_opt']:6.3f} | "
            f"{r['accept_rate']*100:5.1f}% | {r['spread_median_congested']:5.1f} | "
            f"{r['k_hat_median']:5.3f}")


def flags(label, r):
    out = []
    if r["separation_ul_to_tb"] < 0.08:
        out.append(f"  FLAG {label}: SHIP GATE mean sep(uniform-lambda -> two-bus) "
                   f"{r['separation_ul_to_tb']:.3f} < 0.08")
    if r["separation_tb_to_opt"] < 0.08:
        out.append(f"  FLAG {label}: SHIP GATE mean sep(two-bus -> optimal) "
                   f"{r['separation_tb_to_opt']:.3f} < 0.08")
    if not 0.25 <= r["oob_fraction"] <= 0.35:
        out.append(f"  note {label}: out-of-band {r['oob_fraction']*100:.1f}% "
                   f"outside the 25-35% target (§9 fallback protocol applies)")
    if not 0.15 <= r["class_mix"]["zero"] <= 0.20:
        out.append(f"  note {label}: zero-binding class "
                   f"{r['class_mix']['zero']*100:.1f}% outside 15-20%")
    if r["class_mix"]["two-plus"] < 0.30:
        out.append(f"  note {label}: two-plus class "
                   f"{r['class_mix']['two-plus']*100:.1f}% under the ~30% target "
                   f"(§9: weight n_bus toward 7-10)")
    if r["rounded_truth_pass_rate"] < 1.0:
        out.append(f"  FLAG {label}: rounded-truth pass rate "
                   f"{r['rounded_truth_pass_rate']*100:.1f}% < 100% "
                   f"(gate-22 analogue; optimal_min {r['optimal_min']:.4f})")
    if r["accept_rate"] < 0.60:
        out.append(f"  note {label}: accept rate {r['accept_rate']*100:.1f}% "
                   f"(> ~40% rejection triggers the §9 constructive fallback)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int,
                    default=int(os.environ.get("N_INSTANCES", "200")))
    args = ap.parse_args()
    probe_k = max(30, min(args.n, 300))   # rejection probe scales with --n

    # pre-flight: resolve every sweep config before spending solver time
    runnable = [("default (shipped)", {}, {})]
    for label, cfg in SWEEP:
        resolved = resolve_config(cfg)
        if resolved is None:
            print(f"CONFIG SKIPPED: {label}")
        else:
            runnable.append((label, cfg, resolved))
    print(f"pre-flight: {len(runnable)}/{len(SWEEP) + 1} configs runnable\n")

    print("  mix    = zero-binding / one / two-plus class percentages")
    print("  oob    = % instances with some LMP outside the offer band")
    print("  median = MEDIAN total reward: uniform-lambda, two-bus-given-set,")
    print("           all-zeros, optimal (rounded truth through the real grader)")
    print("  mean   = MEAN total reward, same four rungs — the ship-gate instrument:")
    print("           two-bus is BIMODAL (~1.0 in-band / ~0.21 out-of-band), so its")
    print("           median sits at the in-band mode and hides the kill; the mean")
    print("           integrates both modes and recovers the real separation")
    print("  sep    = adjacent-rung MEAN separations (SHIP GATE: both >= 0.08)")
    print("  acc    = raw-draw accept rate | spread = congested nodal spread ($)")
    header = (f"{'config':<18} |  mix z/1/2+ |  oob  | "
              f" ul    tb  zeros  opt (median)| "
              f" ul    tb  zeros  opt (mean)  |"
              f"  sep1   sep2  |  acc  | sprd | k_hat")
    print(f"\n{header}\n{'-' * len(header)}")

    results, all_flags = {}, []
    for label, cfg, resolved in runnable:
        r = measure_config(resolved, args.n, probe_k)
        results[label] = {"config": {k: list(v) if isinstance(v, tuple) else v
                                     for k, v in cfg.items()},
                          "metrics": r}
        print(fmt(label, r), flush=True)
        pc = r["per_class"]
        detail = "   ".join(
            f"{cls}: n={pc[cls]['n']}" + (
                "" if pc[cls]["n"] == 0 else
                f" ul={pc[cls]['uniform_lambda']:.3f}"
                f" tb={pc[cls]['two_bus_given_set']:.3f}"
                f" opt={pc[cls]['optimal']:.3f}")
            for cls in ("zero", "one", "two-plus", "oob"))
        print(f"    per-class  {detail}", flush=True)
        rej = ", ".join(f"{name} {cnt}" for name, cnt in r["rejects"].items()
                        if cnt) or "none"
        print(f"    rejects ({probe_k} draws, accept {r['accept_rate']*100:.1f}%): "
              f"{rej}", flush=True)
        all_flags += flags(label, r)

    if all_flags:
        print()
        for f in all_flags:
            print(f)
    print("\nship gate (MEAN separations, the correct instrument for the "
          "bimodal two-bus baseline):\n  sep(uniform-lambda -> two-bus) >= 0.08 "
          "AND sep(two-bus -> optimal) >= 0.08 on the shipped config; "
          "targets: oob 25-35%, mix ~15-20/50/30, rounded-truth pass 100%")

    d = results["default (shipped)"]["metrics"]
    print(f"\nCEILING (gate 2, write into tests/test_validation.py): "
          f"{d['ladder']['uniform_lambda']:.3f}  "
          f"(uniform-lambda median, shipped config — measurement supersedes "
          f"the §2 prose expectation; record in CALIBRATION.md)")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "sweep_results.json")
    with open(out, "w") as f:
        json.dump({"n_per_config": args.n, "probe_k": probe_k,
                   "results": results}, f, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
