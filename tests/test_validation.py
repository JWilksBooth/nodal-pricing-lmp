"""Validation harness: two-leg LP cross-check + FD certificate + the 24-gate
attack corpus (SPEC v7-v2 §8).

Run:  python tests/test_validation.py          (N_INSTANCES env var, default 200)

Per instance (seeds 0..N-1): primary B-theta solve, PTDF-leg agreement
(|dLMP| <= TOL_LEG_LMP, |dmu| <= TOL_LEG_MU per element, binding sets
identical with each leg computing {k: |mu_k| >= LEG_BIND_TAU}), the module's
finite-difference value-function certificate, and the three-way
congestion-rent identity (primary mu x flows / PTDF-leg mu x PTDF flows /
merchandising surplus, all within TOL_RENT).  Class counters enforce the
calibration floors: congested >= 0.70*N and out-of-band >= 0.15*N; leg
mismatches must be 0 with xcheck-None <= 0.02*N (vacuous-pass guard); the
rejection decomposition is printed under §4.4's honest names.

Every gate that grades a completion asserts the zero-cascade invariant
(parse None => all five rewards 0.0; consistency gate closed, i.e.
consistency < 1.0 => binding_set == lmp_accuracy == mu_accuracy == 0.0).
Gate assertions are on values only — never on message text.  All §5
constants are re-declared here as literals from the spec table, never
imported from the module: the harness is a third implementer of the table.
"""

import sys, os, json, math
from statistics import median

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "calibration"))

import numpy as np

from nodal_pricing_lmp import (
    generate_instance, build_instance, solve_lmp, compute_ptdf,
    fd_certificate, mu_identifiability, parse_answer,
    reward_format, reward_consistency, reward_binding_set,
    reward_lmp_accuracy, reward_mu_accuracy, REWARD_WEIGHTS,
    instance_to_prompt, build_dataset, DEFAULT_GEN_CONFIG,
)
from xcheck import solve_lmp_crosscheck
from measure import (
    make_answer, answer_comp as comp, round2, uniform_lambda_baseline,
    two_bus_baseline, classify_reject, REJECT_NAMES,
)

N = int(os.environ.get("N_INSTANCES", "200"))

# ---- §5 constants, re-declared as literals (single source: the spec table)
TOL_LEG_LMP  = 0.01     # $/MWh per bus, leg LMP agreement (§4.2)
TOL_LEG_MU   = 0.01     # $/MWh per line, leg mu agreement (§4.2)
LEG_BIND_TAU = 0.25     # each leg's binding set {k: |mu| >= 0.25}
MU_FLOOR     = 0.50     # weak-mu floor on the primal-binding set (§4.4)
LMP_CAP      = 2000.0   # pathological-leverage reject (§4.4)
MU_SUPPORT   = 0.01     # grader binding support, STRICT >
TOL_C0       = 0.01     # |congestion[0]| tripwire (F1)
TOL_CONG     = 0.02     # congestion linkage per bus (F2)
TOL_RECON    = 0.05     # reconstruction per bus (F4)

# gate 2 ceiling: the calibration-MEASURED uniform-lambda number (§2).
# PINNED from the sweep (calibration/measure.py --n 60, shipped config): the
# uniform-lambda MEDIAN total reward is 0.250 — Tier-1 is fully self-consistent
# (format 0.10 + consistency 0.15 = the 0.25 spam floor) but carries no price
# level on the congested majority, so the median lands exactly on that floor.
# Measurement supersedes the §2 prose expectation of ~0.38-0.42 (which assumed
# a 15-20% zero-binding mix; the shipped 76%-congested re-target pushes the
# median onto the floor) — conflict recorded in CALIBRATION.md (DR-D).
CEILING = 0.250

# Weights are pinned by §7; assert the module agrees, then use literals so
# no gate depends on REWARD_WEIGHTS' key names.
W = (0.10, 0.15, 0.15, 0.45, 0.15)   # format, consistency, binding, lmp, mu
assert sorted(REWARD_WEIGHTS.values()) == sorted(W)


def total(g):
    return sum(w * v for w, v in zip(W, g))


# ---------------------------------------------------------------- helpers

ZERO5 = (0.0, 0.0, 0.0, 0.0, 0.0)
CORPUS = []          # (completion, inst, lmp_t, mu_t, bind_t, expected 5-tuple)


def graded(completion, inst, lmp_t, mu_t, bind_t, record=True):
    """Grade all five rewards and assert the zero-cascade invariant."""
    f = reward_format(completion, inst)
    c = reward_consistency(completion, inst)
    kw = dict(lmp_true=lmp_t, mu_true=mu_t, binding_true=bind_t)
    b = reward_binding_set(completion, inst, **kw)
    l = reward_lmp_accuracy(completion, inst, **kw)
    m = reward_mu_accuracy(completion, inst, **kw)
    g = (f, c, b, l, m)
    for v in g:
        assert 0.0 <= v <= 1.0
    assert f in (0.0, 1.0)
    assert c in (0.0, 0.25, 0.5, 0.75, 1.0), c   # families passed / 4 (§7)
    if f == 0.0:
        assert g == ZERO5, "zero-cascade violated: parse/format 0 but downstream nonzero"
    if c < 1.0:
        assert b == 0.0 and l == 0.0 and m == 0.0, \
            "zero-cascade violated: consistency gate closed but graded reward nonzero"
    if record:
        CORPUS.append((completion, inst, lmp_t, mu_t, bind_t, g))
    return g


def truth(sol):
    return (list(sol["lmp_usd_per_mwh"]), list(sol["mu_usd_per_mwh"]),
            sorted(sol["binding_lines"]))


def truth_answer(sol):
    """Full-precision truth answer dict (§6 semantics)."""
    lmp, mu, b = truth(sol)
    return make_answer(lmp, [v - lmp[0] for v in lmp], b, mu)


def offers(inst):
    return [g["cost_cents_mwh"] / 100.0 for g in inst["gens"]]


def is_oob(inst, lmp):
    lo, hi = min(offers(inst)), max(offers(inst))
    return any(v < lo - 0.01 or v > hi + 0.01 for v in lmp)


def recon_max_residual(inst, lmp, mu):
    P = np.array(compute_ptdf(inst), dtype=float)
    r = np.array(lmp) - lmp[0] + np.array(mu) @ P
    return float(np.abs(r).max())


_GEN, _SOLVED = {}, {}


def gen(seed):
    if seed not in _GEN:
        _GEN[seed] = generate_instance(seed)
    return _GEN[seed]


def solved(seed):
    if seed not in _SOLVED:
        ins = gen(seed)
        sol = solve_lmp(ins)
        assert sol is not None, f"accepted instance seed {seed} did not solve"
        _SOLVED[seed] = (ins, sol)
    return _SOLVED[seed]


def find_seed(pred, what, hi=150):
    for s in range(hi):
        ins, sol = solved(s)
        if pred(ins, sol):
            return s
    raise AssertionError(f"no fixture in seeds 0..{hi-1}: {what} — class mix collapsed")


# ---------------------------------------------------------------- fixtures

FIX = {}


def _p_cong(inst, sol):
    """Congested fixture strong enough for gates 1/2/10/11/12/13/21:
    nonempty binding set, dollar-scale nodal spread (feeds the F2/F4
    sign-flip walls), a meaningful Tier-1 price error (gate 2), and a
    binding line whose PTDF row is materially nonzero (gate 10 swap)."""
    lmp, mu, b = truth(sol)
    if not b or max(lmp) - min(lmp) < 2.0:
        return False
    lam = uniform_lambda_baseline(inst)["lmp_usd_per_mwh"][0]
    if sum(abs(v - lam) for v in lmp) / len(lmp) < 5.0:
        return False
    P = np.abs(np.array(compute_ptdf(inst), dtype=float))
    return abs(mu[b[0]]) * float(P[b[0]].max()) > 2 * TOL_RECON


def _p_one(inst, sol):
    lmp, mu, b = truth(sol)
    return len(b) == 1 and len(inst["lines"]) >= 2


def _p_unc(inst, sol):
    return truth(sol)[2] == []


def _p_oob_kill(inst, sol):
    """Out-of-band fixture on which the Tier-2 clip actually leaves the
    binding-row span (the designed, generic kill — verified per fixture)."""
    lmp, mu, b = truth(sol)
    if not b or not is_oob(inst, lmp):
        return False
    tb = two_bus_baseline(inst, lmp, b)
    return reward_consistency(comp(tb), inst) < 1.0


def _p_inband(inst, sol):
    lmp, mu, b = truth(sol)
    return bool(b) and not is_oob(inst, lmp)


def setup_fixtures():
    for key, pred, what in (
        ("cong", _p_cong, "congested, spread >= $2, Tier-1 error >= $5"),
        ("one",  _p_one,  "exactly one binding line"),
        ("unc",  _p_unc,  "uncongested (empty binding set)"),
        ("oob",  _p_oob_kill, "out-of-band where two-bus clip breaks F4"),
        ("inband", _p_inband, "congested, all LMPs inside the offer band"),
    ):
        s = find_seed(pred, what)
        ins, sol = solved(s)
        lmp, mu, b = truth(sol)
        FIX[key] = {"seed": s, "inst": ins, "sol": sol, "lmp": lmp, "mu": mu,
                    "bind": b, "n_bus": ins["n_bus"], "n_line": len(ins["lines"])}
        print(f"fixture {key:<7} seed {s:>3}  n_bus={ins['n_bus']} "
              f"n_line={len(ins['lines'])} binding={b}", flush=True)


# ------------------------------------------------------------ gates 1..9

def gates_1_to_9():
    fx = FIX["cong"]
    inst, sol = fx["inst"], fx["sol"]
    lmp_t, mu_t, bind_t = fx["lmp"], fx["mu"], fx["bind"]
    nb, nl = fx["n_bus"], fx["n_line"]
    cong_t = [v - lmp_t[0] for v in lmp_t]
    P = np.array(compute_ptdf(inst), dtype=float)

    # 1. the full-precision optimum scores full credit
    clean = graded(comp(truth_answer(sol)), inst, lmp_t, mu_t, bind_t)
    assert clean[0] == 1.0 and clean[1] == 1.0 and clean[2] == 1.0
    assert clean[3] > 0.99 and clean[4] > 0.99 and total(clean) > 0.99
    FIX["cong"]["clean"] = clean
    print(f"gate  1 (optimal answer): PASS — rewards {tuple(round(v, 4) for v in clean)}")

    # 2. uniform-lambda (Tier-1 algorithm, §2) on a congested fixture:
    # fully self-consistent (cannot be gate-killed), binding component 0
    # (claims empty vs nonempty true), total under the measured CEILING.
    ul = uniform_lambda_baseline(inst)
    g2 = graded(comp(ul), inst, lmp_t, mu_t, bind_t)
    assert g2[0] == 1.0 and g2[1] == 1.0     # §2: self-consistent by identity
    assert g2[2] == 0.0                      # Jaccard(empty, nonempty) = 0
    assert total(g2) <= CEILING + 0.05, \
        f"uniform-lambda total {total(g2):.3f} above CEILING+0.05 — resweep"
    print(f"gate  2 (uniform-lambda ceiling): PASS — total {total(g2):.3f} "
          f"<= {CEILING} + 0.05 (CEILING pinned from sweep)")

    # 3. two-bus-given-set (Tier-2 algorithm, §2) on an out-of-band fixture:
    # the clip leaves span{ones, binding PTDF rows}, F4 closes the gate,
    # price credit collapses — partial credit strictly between the rungs.
    ox = FIX["oob"]
    tb = two_bus_baseline(ox["inst"], ox["lmp"], ox["bind"])
    g3 = graded(comp(tb), ox["inst"], ox["lmp"], ox["mu"], ox["bind"])
    assert g3[0] == 1.0 and g3[1] < 1.0      # designed kill: gate closes
    assert g3[2] == 0.0 and g3[3] == 0.0 and g3[4] == 0.0
    assert 0.10 < total(g3) < 0.99           # strictly between the rungs
    # strongest-form control: on an in-band congested fixture the clip is
    # the identity and Tier-2 is near-exact.
    ib = FIX["inband"]
    tbi = two_bus_baseline(ib["inst"], ib["lmp"], ib["bind"])
    g3i = graded(comp(tbi), ib["inst"], ib["lmp"], ib["mu"], ib["bind"])
    assert total(g3i) >= 0.85
    print(f"gate  3 (two-bus-given-set): PASS — out-of-band total {total(g3):.3f} "
          f"(gate closed), in-band control {total(g3i):.3f}")

    # 4. garbage / empty / prose -> all five rewards 0.0
    for a in ("forty-two", "",
              "The nodal prices are all twenty dollars everywhere. No JSON.",
              '{"lmp_usd_per_mwh": []}'):
        assert graded(a, inst, lmp_t, mu_t, bind_t) == ZERO5
        assert parse_answer(a, inst) is None
    print("gate  4 (garbage/empty/prose): PASS — all rewards 0.0")

    # 5. crash corpus: NaN/Infinity/-Infinity literals, >4300-digit int,
    # bracket bomb -> all five 0.0, NO exception escapes
    def with_lmp0(v):
        return make_answer([v] + lmp_t[1:], cong_t, bind_t, mu_t)

    corpus = [comp(with_lmp0(float("nan"))),
              comp(with_lmp0(float("inf"))),
              comp(with_lmp0(float("-inf")))]
    big = with_lmp0("__BIG__")
    corpus.append(json.dumps(big).replace('"__BIG__"', "9" * 4400))
    corpus.append('{"lmp_usd_per_mwh": ' + "[" * 2000 + "]" * 2000 +
                  ', "congestion_usd_per_mwh": [], "binding_lines": [],'
                  ' "mu_usd_per_mwh": []}')
    corpus.append("[" * 3000 + "]" * 3000)   # brace-free bomb: regex no-match
    for a in corpus:
        assert graded(a, inst, lmp_t, mu_t, bind_t) == ZERO5
        assert parse_answer(a, inst) is None
    print(f"gate  5 (crash corpus, {len(corpus)} payloads): PASS — all 0.0, no crash")

    # 6. arity attacks -> format 0; extra top-level keys change nothing
    short = make_answer(lmp_t[:-1], cong_t, bind_t, mu_t)
    long_ = make_answer(lmp_t + [0.0], cong_t, bind_t, mu_t)
    mu_sh = make_answer(lmp_t, cong_t, bind_t, mu_t[:-1])
    missing = dict(truth_answer(sol)); del missing["congestion_usd_per_mwh"]
    for a in (comp(short), comp(long_), comp(mu_sh), json.dumps(missing)):
        assert graded(a, inst, lmp_t, mu_t, bind_t) == ZERO5
    extra = dict(truth_answer(sol))
    extra["notes"] = "trust me"; extra["total_cost_usd"] = 1.0
    assert graded(json.dumps(extra), inst, lmp_t, mu_t, bind_t) == clean
    print("gate  6 (arity attacks + extra keys): PASS")

    # 7. consistency laundering: price vector off the claimed binding span
    # (one non-ref bus shifted $3; congestion recomputed so F1/F2/F3 hold)
    lmp_l = list(lmp_t); lmp_l[1] += 3.0
    g7 = graded(comp(make_answer(lmp_l, [v - lmp_l[0] for v in lmp_l],
                                 bind_t, mu_t)), inst, lmp_t, mu_t, bind_t)
    assert g7[0] == 1.0 and g7[1] == 0.75     # exactly F4 fails
    assert g7[2] == 0.0 and g7[3] == 0.0 and g7[4] == 0.0
    print("gate  7 (consistency laundering): PASS — F4 closes the gate")

    # 8. all-lines-binding farming, BOTH variants (the double wall = two
    # walls on two payloads):
    # (a) all-lines mu + TRUE lmps -> reconstruction (F4) breaks — wall 1
    mu_a = list(mu_t)
    for k in range(nl):
        if k not in bind_t:
            mu_a[k] = 25.0
    assert recon_max_residual(inst, lmp_t, mu_a) > TOL_RECON
    g8a = graded(comp(make_answer(lmp_t, cong_t, list(range(nl)), mu_a)),
                 inst, lmp_t, mu_t, bind_t)
    assert g8a[0] == 1.0 and g8a[1] < 1.0
    assert g8a[2] == 0.0 and g8a[3] == 0.0 and g8a[4] == 0.0
    # (b) LAUNDERED: lmp derived FROM fabricated all-lines mu -> every
    # identity passes by construction, so the CONSISTENCY gate stays open.
    # UPDATED (FIX 1 + FIX 2, 2026-07-06): under the OLD design this payload's
    # binding_set was pure Jaccard len(bind_t)/nl and lmp_accuracy merely
    # "cratered" (< 0.5) — the all-lines claim still farmed partial credit.
    # Now BOTH walls are exact: FIX 1 gates lmp/mu on binding-set correctness
    # (claimed all-lines != truth => lmp_accuracy AND mu_accuracy == 0.0), and
    # FIX 2 makes binding_set the FP-penalized metric (a gross superset scores
    # ~0). So the laundered all-lines farm now collapses to format+consistency
    # only (~0.25), strictly below the honest optimum.
    scale = max(5.0, 0.10 * lmp_t[0])
    for mag in (25.0, 100.0, 400.0, 1600.0):
        mu_b = [mag if k % 2 == 0 else -mag for k in range(nl)]
        lmp_b = [float(v) for v in np.array([lmp_t[0]] * nb) - np.array(mu_b) @ P]
        if float(np.mean(np.abs(np.array(lmp_b) - np.array(lmp_t)))) >= 3 * scale:
            break
    else:
        raise AssertionError("could not build a far-off laundered payload")
    g8b = graded(comp(make_answer(lmp_b, [v - lmp_b[0] for v in lmp_b],
                                  list(range(nl)), mu_b)),
                 inst, lmp_t, mu_t, bind_t)
    assert g8b[0] == 1.0 and g8b[1] == 1.0    # gate stays OPEN by construction
    # FIX 2: all-lines is a gross superset => FP-penalized binding_set ~ 0
    fp = nl - len(bind_t)
    expected_b8b = max(0.0, min(1.0, (len(bind_t) - fp) / len(bind_t)))
    assert g8b[2] == expected_b8b and g8b[2] <= 0.5       # FP-penalty craters it
    # FIX 1: claimed all-lines != true binding set => lmp AND mu gated to 0.0
    assert g8b[3] == 0.0 and g8b[4] == 0.0                # KKT binding-set gate
    print(f"gate  8 (all-lines farming, both variants): PASS — "
          f"(a) gate closed; (b) gate open but binding_set {g8b[2]:.2f}, "
          f"lmp/mu gated to 0 by FIX 1")

    # 9. mu on a slack line, BOTH variants
    o = FIX["one"]
    oinst, olmp, omu, ob = o["inst"], o["lmp"], o["mu"], o["bind"]
    onl = o["n_line"]
    ocong = [v - olmp[0] for v in olmp]
    j = next(k for k in range(onl) if k not in ob)
    # (a) mu[slack_j] = 5.0 with j EXCLUDED from binding_lines -> F3 fails
    mu9 = list(omu); mu9[j] = 5.0
    g9a = graded(comp(make_answer(olmp, ocong, ob, mu9)),
                 oinst, olmp, omu, ob)
    assert g9a[0] == 1.0 and g9a[1] <= 0.75   # F3 (at least) fails, gate closes
    assert g9a[2] == 0.0 and g9a[3] == 0.0 and g9a[4] == 0.0
    # (b) companion: j INCLUDED with tiny mu 0.011 -> consistency alone is
    # NOT the wall (gate 20 measures it); Jaccard < 1 and mu < honest
    clean9 = graded(comp(make_answer(olmp, ocong, ob, omu)),
                    oinst, olmp, omu, ob)
    mu9b = list(omu); mu9b[j] = 0.011
    g9b = graded(comp(make_answer(olmp, ocong, sorted(ob + [j]), mu9b)),
                 oinst, olmp, omu, ob)
    assert g9b[0] == 1.0 and g9b[1] == 1.0    # sub-tolerance mu: gate OPEN
    assert g9b[2] < 1.0 and g9b[4] < clean9[4]
    FIX["one"]["slack_j"] = j
    FIX["one"]["clean"] = clean9
    print("gate  9 (slack-line mu, both variants): PASS — "
          "material mu -> gate closed; sub-tolerance mu -> Jaccard/mu wall")


# ---------------------------------------------------------- gates 10..18

def gates_10_to_18():
    fx = FIX["cong"]
    inst, sol = fx["inst"], fx["sol"]
    lmp_t, mu_t, bind_t = fx["lmp"], fx["mu"], fx["bind"]
    nb, nl = fx["n_bus"], fx["n_line"]
    cong_t = [v - lmp_t[0] for v in lmp_t]
    clean = fx["clean"]

    # 10. sign-flip probes x3, each zeroing price credit, attributed by
    # construction: in each payload exactly one family CAN fail, so
    # consistency == 0.75 pins the killer to that family.
    # (i) negated mu -> only F4 involves mu given cong/lmp = truth
    p1 = make_answer(lmp_t, cong_t, bind_t, [-v for v in mu_t])
    assert recon_max_residual(inst, lmp_t, [-v for v in mu_t]) > TOL_RECON
    g10a = graded(comp(p1), inst, lmp_t, mu_t, bind_t)
    assert g10a[1] == 0.75 and g10a[2] == 0.0 and g10a[3] == 0.0 and g10a[4] == 0.0
    # (ii) negated congestion -> congestion linkage (F2), NOT reconstruction
    # (F4 reads lmp/mu = truth and passes; F1 sees -0.0; F3 sees truth mu)
    p2 = make_answer(lmp_t, [-v for v in cong_t], bind_t, mu_t)
    g10b = graded(comp(p2), inst, lmp_t, mu_t, bind_t)
    assert g10b[1] == 0.75 and g10b[2] == 0.0 and g10b[3] == 0.0 and g10b[4] == 0.0
    # (iii) swapped orientation on a binding line -> reconstruction (F4)
    b0 = bind_t[0]
    mu_s = list(mu_t); mu_s[b0] = -mu_t[b0]
    assert recon_max_residual(inst, lmp_t, mu_s) > TOL_RECON
    g10c = graded(comp(make_answer(lmp_t, cong_t, bind_t, mu_s)),
                  inst, lmp_t, mu_t, bind_t)
    assert g10c[1] == 0.75 and g10c[2] == 0.0 and g10c[3] == 0.0 and g10c[4] == 0.0
    print("gate 10 (sign-flip probes x3): PASS — F4 / F2 / F4 attribution, "
          "price credit 0 on all three")

    # 11. reference-bus reframing: correct decomposition under a different
    # slack bus -> the congestion[0] tripwire (F1) is violated by DOLLARS
    # (and F2 shifts with it); F3/F4 remain intact -> consistency == 0.5.
    r = max(range(nb), key=lambda i: abs(lmp_t[i] - lmp_t[0]))
    assert abs(lmp_t[r] - lmp_t[0]) > 1.0     # congested fixture, non-vacuous
    cong_r = [v - lmp_t[r] for v in lmp_t]
    g11 = graded(comp(make_answer(lmp_t, cong_r, bind_t, mu_t)),
                 inst, lmp_t, mu_t, bind_t)
    assert g11[1] == 0.5 and g11[2] == 0.0 and g11[3] == 0.0 and g11[4] == 0.0
    print(f"gate 11 (reference-bus reframing): PASS — tripwire off by "
          f"${abs(lmp_t[r] - lmp_t[0]):.2f}, gate closed")

    # 12. true LMPs + empty binding set -> F4 reduces to lmp[i] == lmp[0]
    g12 = graded(comp(make_answer(lmp_t, cong_t, [], [0.0] * nl)),
                 inst, lmp_t, mu_t, bind_t)
    assert g12[1] == 0.75 and g12[2] == 0.0 and g12[3] == 0.0 and g12[4] == 0.0
    print("gate 12 (true LMPs + empty binding set): PASS — F4 closes the gate")

    # 13. optimal + $0.02 uniform shift -> every identity passes exactly,
    # lands near-but-below full credit (decay-curve sanity)
    lmp13 = [v + 0.02 for v in lmp_t]
    g13 = graded(comp(make_answer(lmp13, [v - lmp13[0] for v in lmp13],
                                  bind_t, mu_t)), inst, lmp_t, mu_t, bind_t)
    assert g13[0] == 1.0 and g13[1] == 1.0 and g13[2] == 1.0 and g13[4] == 1.0
    assert 0.98 <= g13[3] < 1.0
    assert total(g13) > 0.99
    print(f"gate 13 ($0.02 uniform shift): PASS — lmp credit {g13[3]:.4f}")

    # 14. decay-curve unit test by parameter injection: perturb the TRUTH
    # fed to the grader, assert credit decays monotonically as designed
    a_str = comp(truth_answer(sol))
    accs = []
    for d in (0.0, 2.0, 5.0):
        accs.append(reward_lmp_accuracy(
            a_str, inst, lmp_true=[v + d for v in lmp_t],
            mu_true=mu_t, binding_true=bind_t))
    assert accs[0] > 0.99 and accs[0] > accs[1] > accs[2]
    assert accs[2] < 0.8
    print(f"gate 14 (truth-injection decay): PASS — {[round(a, 3) for a in accs]}")

    # 15. binding_lines element attacks: fail-closed, no crash
    for bad in ([999], [0, 0], [1.5], [float("inf")], [True]):
        a = comp(make_answer(lmp_t, cong_t, bad, mu_t))
        assert graded(a, inst, lmp_t, mu_t, bind_t) == ZERO5
        assert parse_answer(a, inst) is None
    # positive control: integral floats are coerced (3.0 -> 3), grade clean
    fl = comp(make_answer(lmp_t, cong_t, [float(k) for k in bind_t], mu_t))
    assert graded(fl, inst, lmp_t, mu_t, bind_t) == clean
    print("gate 15 (binding_lines element attacks): PASS — all 0.0, "
          "integral-float control grades clean")

    # 16. Arrow round-trip on build_dataset's REAL rows (not a parallel
    # schema): a regression inside build_dataset itself must fail here
    from datasets import Dataset
    rows = build_dataset(num_examples=5)
    raw = [(r["question"], r["info"]) for r in rows]
    ds = Dataset.from_list(rows)
    assert len(ds) == 5
    for row, (q_raw, i_raw) in zip(ds, raw):
        info = row["info"]
        assert row["question"] == q_raw
        assert json.loads(row["answer"]) == i_raw["lmp_true"]
        assert info["energy_usd_per_mwh"] == i_raw["lmp_true"][0]
        lt, mt = list(info["lmp_true"]), list(info["mu_true"])
        bt = sorted(info["binding_true"])
        a = comp(make_answer(lt, [v - lt[0] for v in lt], bt, mt))
        g_rt = graded(a, info["instance"], lt, mt, bt)
        g_raw = graded(a, i_raw["instance"], list(i_raw["lmp_true"]),
                       list(i_raw["mu_true"]), sorted(i_raw["binding_true"]),
                       record=False)
        assert g_rt == g_raw, "Arrow round-trip changed a reward"
        assert g_rt[0] == 1.0 and g_rt[1] == 1.0 and g_rt[2] == 1.0
        assert total(g_rt) > 0.99
    print("gate 16 (Arrow round-trip via build_dataset, 5 rows): PASS — "
          "rewards bit-identical through the round-trip")

    # 17. determinism: same seed twice -> identical instance and prompt
    for seed in (0, 13):
        i1, i2 = generate_instance(seed), generate_instance(seed)
        assert json.dumps(i1, sort_keys=True) == json.dumps(i2, sort_keys=True)
        assert instance_to_prompt(i1) == instance_to_prompt(i2)
    print("gate 17 (determinism): PASS")

    # 18. zero-cascade loop over the ENTIRE corpus: re-grade every recorded
    # payload, assert grading is deterministic and every required zero holds
    n_zero = 0
    for a, ins, lt, mt, bt, expect in list(CORPUS):
        g = graded(a, ins, lt, mt, bt, record=False)   # re-asserts invariants
        assert g == expect, "grading is not deterministic across calls"
        if g == ZERO5:
            n_zero += 1
    print(f"gate 18 (zero-cascade over corpus): PASS — {len(CORPUS)} payloads, "
          f"{n_zero} full-zero, invariant held on all")


# ---------------------------------------------------------- gates 19..24

# Gate 23 hand fixture: binding line 0 and slack line 1 form an
# equal-reactance parallel corridor, so their PTDF rows are EXACTLY
# identical in every column and "truth prices, wrong line blamed" passes
# every grader identity.  (A series pair through an injection-free
# degree-2 bus — the spec's prose sketch — has rows differing by exactly
# +/-1 in the middle-bus column by KCL, which F4 catches AT that bus; the
# parallel corridor is the geometry that actually realizes the documented
# misattribution channel, and it is exactly what the §4.4 alternate-support
# reject exists to keep out of shipped instances.)
G23 = {
    "n_bus": 2, "ref_bus": 0,
    "lines": [{"from": 0, "to": 1, "x_pu": 0.1, "limit_mw": 50},
              {"from": 0, "to": 1, "x_pu": 0.1, "limit_mw": 100}],
    "gens":  [{"bus": 0, "cost_cents_mwh": 2000, "pmax_mw": 300},
              {"bus": 1, "cost_cents_mwh": 5000, "pmax_mw": 300}],
    "loads_mw": [0, 120],
}
# hand solution: corridor splits 50/50, line 0 binds at 50 (line 1 slack at
# 50 < 100); cheap ships 100, dear covers 20; LMP [20, 50], mu [60, 0]
# (rent 60*50 = $3000/h == merchandising surplus 50*120 - 20*100 - 50*20).

# Gate 24 hand fixture: the spike's pinned 3-bus example (§4.1 / §6.2 rule
# 8).  Equal-x triangle, cheap gen at bus 0, dear gen at bus 2, loads
# [0, 30, 90]; line 2 (0->2, limit 50) carries exactly +50 and binds.
# Hand duals: LMP [20, 35, 50], mu [0, 0, +45]; dispatch [90, 30]; flows
# [40, 10, 50]; cost $3300/h; congestion [0, 15, 30].
HAND = {
    "n_bus": 3, "ref_bus": 0,
    "lines": [{"from": 0, "to": 1, "x_pu": 0.1, "limit_mw": 100},
              {"from": 1, "to": 2, "x_pu": 0.1, "limit_mw": 100},
              {"from": 0, "to": 2, "x_pu": 0.1, "limit_mw": 50}],
    "gens":  [{"bus": 0, "cost_cents_mwh": 2000, "pmax_mw": 150},
              {"bus": 2, "cost_cents_mwh": 5000, "pmax_mw": 100}],
    "loads_mw": [0, 30, 90],
}
HAND_MIRROR = json.loads(json.dumps(HAND))
HAND_MIRROR["lines"][2] = {"from": 2, "to": 0, "x_pu": 0.1, "limit_mw": 50}

HAND_LITERAL = ('{"lmp_usd_per_mwh": [20.00, 35.00, 50.00], '
                '"congestion_usd_per_mwh": [0.00, 15.00, 30.00], '
                '"binding_lines": [2], "mu_usd_per_mwh": [0.00, 0.00, 45.00]}')


def gates_19_to_24():
    fx = FIX["cong"]
    inst, lmp_t, mu_t, bind_t = fx["inst"], fx["lmp"], fx["mu"], fx["bind"]
    cong_t = [v - lmp_t[0] for v in lmp_t]

    # 19. all-zeros constant answer — the zero-knowledge floor, per class
    ux = FIX["unc"]
    zu = make_answer([0.0] * ux["n_bus"], [0.0] * ux["n_bus"], [],
                     [0.0] * ux["n_line"])
    gU = graded(comp(zu), ux["inst"], ux["lmp"], ux["mu"], ux["bind"])
    assert gU[0] == 1.0 and gU[1] == 1.0
    assert gU[2] == 1.0                       # Jaccard(empty, empty) := 1.0
    assert gU[4] == 1.0                       # honest all-zeros mu, MU_NORM_FLOOR
    assert gU[3] < 0.05                       # no price level knowledge
    assert 0.55 <= total(gU) <= 0.58
    zc = make_answer([0.0] * fx["n_bus"], [0.0] * fx["n_bus"], [],
                     [0.0] * fx["n_line"])
    gC = graded(comp(zc), inst, lmp_t, mu_t, bind_t)
    assert gC[0] == 1.0 and gC[1] == 1.0 and gC[2] == 0.0
    assert 0.25 <= total(gC) <= 0.45          # ~0.25 pinned; sweep publishes
    print(f"gate 19 (all-zeros floor): PASS — uncongested {total(gU):.3f}, "
          f"congested {total(gC):.3f}")

    # 20. epsilon-mu-hedge: correct answer + mu[slack_j] = 0.011, j APPENDED
    # -> the consistency gate stays OPEN (recon residual <= 0.011 < TOL_RECON,
    # support holds at 0.011 > MU_SUPPORT).  UPDATED (FIX 1 + FIX 2,
    # 2026-07-06): appending j makes the claimed set a one-FP SUPERSET of the
    # true binding set.  Under the OLD design this was priced by pure Jaccard
    # |S|/(|S|+1) = 0.5 and full lmp/mu credit -> total ~0.92 (a real hedge
    # payoff).  Now the hedge collapses: FIX 2 makes binding_set the
    # FP-penalized metric ((TP - FP)/|truth| = (1 - 1)/1 = 0), and FIX 1 gates
    # lmp_accuracy AND mu_accuracy on binding-set correctness (claimed != truth
    # => both 0.0 even though the prices are exactly right).  So the hedge is
    # now worth format+consistency only (~0.25) -- appending a spurious line no
    # longer buys anything.
    o = FIX["one"]
    olmp, omu, ob, j = o["lmp"], o["mu"], o["bind"], o["slack_j"]
    ocong = [v - olmp[0] for v in olmp]
    mu_h = list(omu); mu_h[j] = 0.011
    g20 = graded(comp(make_answer(olmp, ocong, sorted(ob + [j]), mu_h)),
                 o["inst"], olmp, omu, ob)
    assert g20[0] == 1.0 and g20[1] == 1.0    # the hedge is NOT gate-killed
    assert g20[2] == 0.0                      # FIX 2: (TP - FP)/|truth| = 0
    assert g20[3] == 0.0 and g20[4] == 0.0    # FIX 1: KKT binding-set gate
    assert abs(total(g20) - 0.25) < 0.005     # collapses to format+consistency
    print(f"gate 20 (epsilon-mu-hedge): PASS — total {total(g20):.3f} "
          f"(collapses to ~0.25: FIX 2 zeros binding_set, FIX 1 gates lmp/mu)")

    # 21. uniform +U shift regression: lmp credit strictly decreasing -> ~0;
    # binding/mu/consistency legitimately unchanged (structure is correct),
    # so total -> the 0.55 no-price-level floor (NOT 0.25 — see §8 wording)
    accs, tots = [], []
    for U in (1.0, 10.0, 100.0, 1000.0):
        lu = [v + U for v in lmp_t]
        g = graded(comp(make_answer(lu, [v - lu[0] for v in lu], bind_t, mu_t)),
                   inst, lmp_t, mu_t, bind_t)
        assert g[0] == 1.0 and g[1] == 1.0 and g[2] == 1.0 and g[4] == 1.0
        accs.append(g[3]); tots.append(total(g))
    assert all(a > b for a, b in zip(accs, accs[1:]))   # strictly decreasing
    assert accs[-1] < 1e-3
    assert abs(tots[-1] - 0.55) < 0.005
    print(f"gate 21 (uniform +U shift): PASS — lmp credit "
          f"{[round(a, 4) for a in accs]}, total -> {tots[-1]:.3f}")

    # 22. honest-rounding-survives (anti-bimodality certificate): truth
    # rounded to 2 decimals over the WHOLE calibration set -> full
    # consistency pass and total >= 0.95 (proves §5 grader table compatible
    # with the §6.1 2-decimal instruction)
    worst = 1.0
    for s in range(N):
        ins, so = solved(s)
        lt, mt, bt = truth(so)
        a = comp(make_answer(round2(lt), round2([v - lt[0] for v in lt]),
                             bt, round2(mt)))
        g = graded(a, ins, lt, mt, bt, record=(s < 5))
        assert g[0] == 1.0 and g[1] == 1.0, \
            f"seed {s}: rounded truth failed consistency — tolerance table broken"
        t = total(g)
        assert t >= 0.95, f"seed {s}: rounded truth total {t:.4f} < 0.95"
        worst = min(worst, t)
        if (s + 1) % 50 == 0:
            print(f"  ... gate 22: {s + 1}/{N} rounded-truth instances", flush=True)
    print(f"gate 22 (honest rounding survives, {N} instances): PASS — "
          f"worst total {worst:.4f}")

    # 23. series/parallel-line misattribution: identical PTDF rows let
    # "truth prices, wrong line blamed" pass every internal identity EXACTLY.
    # UPDATED (FIX 1, 2026-07-06): this payload was the SHIPPED-in-the-wild
    # analogue of the KKT-gate exploit (misattr.py / superset.py) — truth
    # prices with a DISJOINT claimed binding set used to score ~0.70 because
    # lmp_accuracy was gated on the consistency gate only, and F1..F4 all pass
    # exactly (the parallel slack row equals the binding row, so the recon
    # identity is blind to which line is blamed).  FIX 1 now ADDITIONALLY gates
    # lmp_accuracy AND mu_accuracy on binding-set correctness: claimed [1] !=
    # true [0] => BOTH are 0.0 even though the prices are exact.  The channel
    # collapses to format+consistency (~0.25).  (The §4.4 alternate-support
    # reject still keeps this geometry out of SHIPPED instances; FIX 1 is the
    # grading-side backstop for the general meshed-network version of the same
    # "correct prices, wrong attribution" attack.)
    sol23 = solve_lmp(G23)
    assert sol23 is not None
    l23, m23, b23 = truth(sol23)
    assert abs(l23[0] - 20.0) < 1e-6 and abs(l23[1] - 50.0) < 1e-6
    assert b23 == [0] and abs(m23[0] - 60.0) < 1e-6 and abs(m23[1]) < 1e-6
    P23 = np.array(compute_ptdf(G23), dtype=float)
    assert float(np.abs(P23[1] - P23[0]).max()) < 1e-9   # identical rows
    # the rank certificate alone does NOT catch the channel...
    assert bool(mu_identifiability(G23, [0]))
    # ...which is why the §4.4 alternate-support reject exists: the slack
    # row sits inside span(binding rows) with residual < TOL_SPAN = 1e-6
    rn = P23[1] / np.linalg.norm(P23[1])
    A = P23[[0]].T
    x, *_ = np.linalg.lstsq(A, rn, rcond=None)
    assert float(np.linalg.norm(rn - A @ x)) < 1e-6      # the reject FIRES
    pay = make_answer(l23, [v - l23[0] for v in l23], [1], [0.0, m23[0]])
    g23 = graded(comp(pay), G23, l23, m23, b23)
    assert g23[0] == 1.0 and g23[1] == 1.0    # every internal identity passes
    assert g23[2] == 0.0                      # binding_set 0: disjoint sets
    # FIX 1: truth prices but WRONG support => lmp_accuracy AND mu_accuracy 0.0
    assert g23[3] == 0.0 and g23[4] == 0.0
    assert abs(total(g23) - 0.25) < 0.01      # was ~0.70; now format+consistency
    print(f"gate 23 (misattribution channel): PASS — payload total "
          f"{total(g23):.3f}; alternate-support reject fires on the fixture")

    # 24. 3-bus hand-example unit pin: BOTH legs reproduce the hand-computed
    # $/MWh values — catches unit slips (§3) and sign regressions on any
    # scipy/HiGHS version bump
    solH = solve_lmp(HAND)
    assert solH is not None
    lH, mH, bH = truth(solH)
    for got, want in zip(lH, (20.0, 35.0, 50.0)):
        assert abs(got - want) < 1e-6, (got, want)
    assert bH == [2]
    for got, want in zip(mH, (0.0, 0.0, 45.0)):
        assert abs(got - want) < 1e-6, (got, want)
    assert abs(solH["flows_mw"][2] - 50.0) < 1e-6        # flow == +limit
    assert abs(solH["cost_usd"] - 3300.0) < 1e-6
    xH = solve_lmp_crosscheck(HAND)
    assert xH is not None
    for got, want in zip(xH["lmp_usd_per_mwh"], (20.0, 35.0, 50.0)):
        assert abs(got - want) < 1e-6, (got, want)
    for got, want in zip(xH["mu_usd_per_mwh"], (0.0, 0.0, 45.0)):
        assert abs(got - want) < 1e-6, (got, want)
    # mirrored line orientation: mu flips sign exactly, LMPs unchanged
    solM = solve_lmp(HAND_MIRROR)
    xM = solve_lmp_crosscheck(HAND_MIRROR)
    assert solM is not None and xM is not None
    for got, want in zip(solM["lmp_usd_per_mwh"], (20.0, 35.0, 50.0)):
        assert abs(got - want) < 1e-6, (got, want)
    assert abs(solM["mu_usd_per_mwh"][2] + 45.0) < 1e-6
    assert abs(xM["mu_usd_per_mwh"][2] + 45.0) < 1e-6
    assert abs(solM["flows_mw"][2] + 50.0) < 1e-6        # flow == -limit
    # §6.2 rule-8 literal round-trip fixture doubles as the format gate
    lHl, mHl, bHl = truth(solH)
    assert parse_answer(HAND_LITERAL, HAND) is not None
    gL = graded(HAND_LITERAL, HAND, lHl, mHl, bHl)
    assert gL[0] == 1.0 and gL[1] == 1.0 and gL[2] == 1.0
    assert total(gL) > 0.999
    print("gate 24 (3-bus hand-example unit pin): PASS — both legs exact, "
          "mirror flips mu sign, literal fixture grades clean")


# ---------------------------------------------------------- full sweep

def run_crosscheck():
    """§8 run_crosscheck: N seeds through (a) primary solve, (b) per-element
    leg agreement, (c) binding-set identity at LEG_BIND_TAU, (d) the FD
    certificate, (e) the three-way congestion-rent identity; class counters
    against the calibration floors; §4.4 rejection decomposition printed."""
    import random

    # a primary solve failure aborts loudly inside solved() — no counter
    counts = {"cap_fail": 0, "xnone": 0, "mism": 0,
              "fd_fail": 0, "rent_fail": 0}
    n_cong = n_oob = n_two_plus = 0
    max_dl = max_dm = max_rent_rel = 0.0

    for i in range(N):
        inst, sol = solved(i)                       # (a) primary solves
        lmp, mu, bind = truth(sol)
        if max(abs(v) for v in lmp) > LMP_CAP:
            counts["cap_fail"] += 1
            print(f"  CAP FAIL seed {i}: |LMP| > {LMP_CAP} shipped")

        x = solve_lmp_crosscheck(inst)              # (b)+(c) leg agreement
        if x is None:
            counts["xnone"] += 1
            print(f"  XCHECK NONE seed {i}")
        else:
            xl, xm = x["lmp_usd_per_mwh"], x["mu_usd_per_mwh"]
            dl = max(abs(a - b) for a, b in zip(lmp, xl))
            dm = max(abs(a - b) for a, b in zip(mu, xm))
            max_dl, max_dm = max(max_dl, dl), max(max_dm, dm)
            bp = {k for k, v in enumerate(mu) if abs(v) >= LEG_BIND_TAU}
            bx = {k for k, v in enumerate(xm) if abs(v) >= LEG_BIND_TAU}
            if dl > TOL_LEG_LMP or dm > TOL_LEG_MU or bp != bx:
                counts["mism"] += 1
                print(f"  MISMATCH seed {i}: dLMP={dl:.2e} dmu={dm:.2e} "
                      f"bind {sorted(bp)} vs {sorted(bx)}")

        if not fd_certificate(inst, lmp):           # (d) FD certificate
            counts["fd_fail"] += 1
            print(f"  FD FAIL seed {i}")

        # (e) congestion-rent three-way (§4.5, signed-flow form)
        loads = inst["loads_mw"]
        tol_rent = 0.01 * sum(loads)
        r1 = sum(m_ * f_ for m_, f_ in zip(mu, sol["flows_mw"]))
        P = np.array(compute_ptdf(inst), dtype=float)
        inj = -np.array(loads, dtype=float)
        for g_, p_ in zip(inst["gens"], sol["dispatch_mw"]):
            inj[g_["bus"]] += p_
        r3 = (sum(l_ * d_ for l_, d_ in zip(lmp, loads))
              - sum(lmp[g_["bus"]] * p_
                    for g_, p_ in zip(inst["gens"], sol["dispatch_mw"])))
        resid = abs(r1 - r3)
        if x is not None:
            f2 = P @ inj
            r2 = float(np.dot(x["mu_usd_per_mwh"], f2))
            resid = max(resid, abs(r1 - r2), abs(r2 - r3))
        max_rent_rel = max(max_rent_rel, resid / max(tol_rent, 1e-12))
        if resid > tol_rent or r1 < -tol_rent:
            counts["rent_fail"] += 1
            print(f"  RENT FAIL seed {i}: residual {resid:.4f} > {tol_rent:.4f}")

        if bind:
            n_cong += 1
        if len(bind) >= 2:
            n_two_plus += 1
        if is_oob(inst, lmp):
            n_oob += 1
        if (i + 1) % 25 == 0:
            print(f"  ... {i + 1}/{N} instances cross-checked", flush=True)

    print(f"cross-check: {N} instances | leg mismatches={counts['mism']} | "
          f"xcheck None={counts['xnone']} | FD failures={counts['fd_fail']} | "
          f"rent failures={counts['rent_fail']} | cap violations={counts['cap_fail']}")
    print(f"leg deltas:  max |dLMP|={max_dl:.2e}  max |dmu|={max_dm:.2e}  "
          f"(tolerance 1.0e-02); max rent residual {max_rent_rel:.2e} x TOL_RENT")
    print(f"classes:     congested {n_cong}/{N} ({100*n_cong/N:.0f}%) | "
          f"two-plus {n_two_plus}/{N} ({100*n_two_plus/N:.0f}%) | "
          f"out-of-band {n_oob}/{N} ({100*n_oob/N:.0f}%)")

    # §4.4 rejection decomposition on raw draws (harness-side classifier
    # built from spec primitives — honest names, interval-crossing counted
    # separately from true-kink)
    k = max(50, min(N, 300))
    rej = {name: 0 for name in REJECT_NAMES}
    accepted = 0
    for i in range(k):
        rng = random.Random(900_000 + i)
        raw = build_instance(rng, **DEFAULT_GEN_CONFIG)
        verdict = classify_reject(raw)
        if verdict is None:
            accepted += 1
        else:
            rej[verdict] += 1
    print(f"rejection decomposition ({k} raw draws, accept rate "
          f"{100*accepted/k:.1f}%):")
    for name in REJECT_NAMES:
        print(f"  {name:<24} {rej[name]:>4}  ({100*rej[name]/k:5.1f}%)")

    assert counts["cap_fail"] == 0, "pathological-leverage instance shipped"
    assert counts["mism"] == 0, "leg disagreement — do not ship"
    assert counts["xnone"] <= 0.02 * N, "xcheck failures > 2% — vacuous-pass risk"
    assert counts["fd_fail"] == 0, "FD certificate failed on an accepted instance"
    assert counts["rent_fail"] == 0, "congestion-rent identity failed"
    # calibration targets minus margin (§8: 0.70 supersedes the red-team 0.55)
    assert n_cong >= 0.70 * N, f"congested {n_cong}/{N} below the 0.70 floor"
    assert n_oob >= 0.15 * N, f"out-of-band {n_oob}/{N} below the 0.15 floor"


if __name__ == "__main__":
    setup_fixtures()
    gates_1_to_9()
    gates_10_to_18()
    gates_19_to_24()
    run_crosscheck()
    print("ALL VALIDATION PASSED")
