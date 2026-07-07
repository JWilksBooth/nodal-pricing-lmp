"""Independent PTDF-space (shift-factor) cross-check for nodal-pricing-lmp.

Implements the SPEC v2 section 4.2 cross-check leg and the section 4.5
congestion-rent invariant. Written from the spec ONLY (section 10/12
independence discipline): shares no code with, and never read, the primary
B-theta module or any sibling solver.

Formulation (section 4.2):

    min c'p   s.t.   1'p = 1'd;   -F <= PTDF (G p - d) <= F;   0 <= p <= pmax

with c in $/MWh (integer cents/MWh converted at entry, section 3), d the
n_bus load vector (MW), F the line limit vector (MW), and G the
n_bus x n_gen 0/1 bus-incidence matrix (G[b, g] = 1 iff gen g sits at bus b).

PTDF definition and orientation: PTDF[k, i] = sensitivity of the from->to
flow on line k to +1 MW injected at bus i and withdrawn at reference bus 0;
PTDF[:, 0] identically zero. Construction: A = n_line x n_bus oriented
incidence (A[k, from] = +1, A[k, to] = -1); B_d = diag(1/x_pu);
B_red = A_red' B_d A_red with the reference column dropped;
PTDF[:, non-ref] = B_d A_red B_red^{-1}. Susceptance b_k = 1/x_pu directly --
no S_BASE (LMPs and mus are invariant to uniform susceptance scaling).

Dual extraction (sections 4.1/4.2, pinned empirically on scipy 1.10.0/HiGHS,
method='highs'; A_ub rows interleaved per line k: row 2k = (+flow_k <= F_k),
row 2k+1 = (-flow_k <= F_k)):

    lam       = res.eqlin.marginals[0]          # LMP at ref bus, + sign
    mu_plus   = -res.ineqlin.marginals[0::2]    # >= 0, dual of +flow_k <= F_k
    mu_minus  = -res.ineqlin.marginals[1::2]    # >= 0, dual of -flow_k <= F_k
    mu_signed = mu_plus - mu_minus              # > 0 iff binds from->to
    LMP_i     = lam - sum_k mu_signed[k] * PTDF[k, i]     # reconstruction

Congestion rent (section 4.5, signed-flow form; the v1 sum(mu*F) form was
sign-wrong for reverse-binding lines):

    rent = sum_k mu_k * flow_k    (BOTH factors signed from->to)
         = sum_k |mu_k| * F_k     (on the support, complementary slackness)
         = sum_i LMP_i d_i - sum_g LMP_bus(g) p_g   (merchandising surplus)

All prices $/MWh; rent $/h. numpy + scipy only. Raises AssertionError with a
clear message on solver non-success or on any internal identity failure
(section 13 hygiene: success is checked BEFORE any arithmetic on res.fun,
and no dual is ever compared with == 0.0).

Self-test: python xcheck.py  (runs the two hand-built smoke instances).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

__version__ = "0.1.0"

# ---------------------------------------------------------------------------
# Section 5 constants used by this leg (single source of truth is the spec
# table; only the ones the cross-check owns are re-declared here).
# ---------------------------------------------------------------------------
LEG_BIND_TAU = 0.25       # $/MWh  binding set: {k: |mu_k| >= LEG_BIND_TAU}
TOL_BIND_FLOW = 1e-6      # MW     primal-binding detection: |flow| >= F - tol
TOL_RENT_PER_MW = 0.01    # $/h per MW total load: TOL_RENT = 0.01 * total_load

# Internal identity slacks. HiGHS vertex duals on integer-quantized data are
# exact to ~1e-11..1e-13 (section 13.8), so 0.01 $/MWh carries ~10 orders of
# headroom; the MW slacks sit just above HiGHS primal feasibility tolerance.
_TOL_PRICE = 0.01         # $/MWh  KKT stationarity / complementary slackness
_TOL_MW = 1e-6            # MW     power balance / flow-limit feasibility
_TOL_DUAL_SIGN = 1e-7     # $/MWh  one-sided mus must be nonnegative to this


def _parse_instance(inst):
    """Validate the section 3 schema and return numpy views of the instance.

    Returns dict with n_bus, n_line, n_gen, d (MW), F (MW), x (p.u.),
    c (converted to $/MWh AT ENTRY, section 3 units boundary), pmax (MW),
    gen_bus (int array), frm/to (int arrays).
    """
    assert isinstance(inst, dict), "xcheck: inst must be a dict (section 3 schema)"
    for key in ("n_bus", "lines", "gens", "loads_mw"):
        assert key in inst, f"xcheck: inst missing required key {key!r}"
    n_bus = int(inst["n_bus"])
    assert n_bus >= 2, f"xcheck: n_bus must be >= 2, got {n_bus}"
    assert int(inst.get("ref_bus", 0)) == 0, (
        "xcheck: ref_bus is pinned to 0 by the spec (section 3), got "
        f"{inst.get('ref_bus')!r}")

    lines = inst["lines"]
    gens = inst["gens"]
    d = np.asarray(inst["loads_mw"], dtype=float)
    assert d.shape == (n_bus,), (
        f"xcheck: loads_mw length {d.shape} != n_bus {n_bus}")
    assert np.all(np.isfinite(d)), "xcheck: non-finite load"

    n_line = len(lines)
    n_gen = len(gens)
    assert n_line >= 1, "xcheck: instance has no lines"
    assert n_gen >= 1, "xcheck: instance has no generators"

    frm = np.empty(n_line, dtype=int)
    to = np.empty(n_line, dtype=int)
    x = np.empty(n_line, dtype=float)
    F = np.empty(n_line, dtype=float)
    for k, ln in enumerate(lines):
        frm[k] = int(ln["from"])
        to[k] = int(ln["to"])
        x[k] = float(ln["x_pu"])
        F[k] = float(ln["limit_mw"])
        assert 0 <= frm[k] < n_bus and 0 <= to[k] < n_bus, (
            f"xcheck: line {k} endpoint out of range")
        assert frm[k] != to[k], f"xcheck: line {k} is a self-loop"
        assert x[k] > 0.0, f"xcheck: line {k} has non-positive reactance"
        assert F[k] > 0.0, f"xcheck: line {k} has non-positive limit"

    gen_bus = np.empty(n_gen, dtype=int)
    c = np.empty(n_gen, dtype=float)
    pmax = np.empty(n_gen, dtype=float)
    for g, gn in enumerate(gens):
        gen_bus[g] = int(gn["bus"])
        assert 0 <= gen_bus[g] < n_bus, f"xcheck: gen {g} bus out of range"
        # Section 3 units boundary rule 2: cents exist ONLY in this field and
        # are converted to $/MWh AT ENTRY (exact -- cents are integers), so
        # every dual below is natively $/MWh.
        c[g] = float(gn["cost_cents_mwh"]) / 100.0
        pmax[g] = float(gn["pmax_mw"])
        assert pmax[g] >= 0.0, f"xcheck: gen {g} has negative pmax"

    return {
        "n_bus": n_bus, "n_line": n_line, "n_gen": n_gen,
        "d": d, "F": F, "x": x, "c": c, "pmax": pmax,
        "gen_bus": gen_bus, "frm": frm, "to": to,
    }


def _ptdf(parsed):
    """PTDF per section 4.2: PTDF[k, i] = d f_k(from->to) / d inj_i,
    withdrawal at reference bus 0; PTDF[:, 0] identically zero."""
    n_bus, n_line = parsed["n_bus"], parsed["n_line"]
    A = np.zeros((n_line, n_bus))
    A[np.arange(n_line), parsed["frm"]] = 1.0
    A[np.arange(n_line), parsed["to"]] = -1.0
    b_d = 1.0 / parsed["x"]                      # susceptance 1/x_pu, no S_BASE
    A_red = A[:, 1:]                             # drop reference column (bus 0)
    B_red = A_red.T @ (b_d[:, None] * A_red)     # reduced Laplacian
    ptdf = np.zeros((n_line, n_bus))
    try:
        # PTDF[:, non-ref] = B_d A_red B_red^{-1}; B_red symmetric, so solve
        # B_red X = (B_d A_red)' and transpose instead of forming the inverse.
        ptdf[:, 1:] = np.linalg.solve(B_red, (b_d[:, None] * A_red).T).T
    except np.linalg.LinAlgError:
        raise AssertionError(
            "xcheck: reduced Laplacian is singular -- network is not connected")
    return ptdf


def _gen_incidence(parsed):
    """G: n_bus x n_gen 0/1 bus-incidence, G[b, g] = 1 iff gen g sits at b."""
    G = np.zeros((parsed["n_bus"], parsed["n_gen"]))
    G[parsed["gen_bus"], np.arange(parsed["n_gen"])] = 1.0
    return G


def solve_lmp_crosscheck(inst):
    """Solve the section 4.2 PTDF-space LP and extract nodal prices.

    Returns {"lmp": [n_bus floats $/MWh],
             "mu_signed": [n_line floats $/MWh, > 0 iff binding from->to],
             "binding": [sorted line indices with |mu| >= LEG_BIND_TAU]}
    plus section-10 aliases (lmp_usd_per_mwh, mu_usd_per_mwh, binding_lines,
    cost_usd) and the primal quantities (dispatch_mw, flow_mw) that
    crosscheck_rent consumes.

    Raises AssertionError on solver non-success or any identity failure.
    """
    pz = _parse_instance(inst)
    n_line, n_gen = pz["n_line"], pz["n_gen"]
    d, F, c, pmax = pz["d"], pz["F"], pz["c"], pz["pmax"]

    ptdf = _ptdf(pz)
    G = _gen_incidence(pz)
    H = ptdf @ G                   # n_line x n_gen: d flow_k / d p_g
    hd = ptdf @ d                  # flow offset contributed by the loads

    # A_ub rows interleaved per line k (pinned dual-extraction precondition):
    #   row 2k   :  +flow_k <= F_k   ->   H[k] p <= F_k + hd_k
    #   row 2k+1 :  -flow_k <= F_k   ->  -H[k] p <= F_k - hd_k
    A_ub = np.empty((2 * n_line, n_gen))
    A_ub[0::2] = H
    A_ub[1::2] = -H
    b_ub = np.empty(2 * n_line)
    b_ub[0::2] = F + hd
    b_ub[1::2] = F - hd

    A_eq = np.ones((1, n_gen))
    b_eq = np.array([d.sum()])

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0.0, float(pm)) for pm in pmax], method="highs")

    # Section 13.3: check success BEFORE any arithmetic (res.fun is None on
    # infeasible solves and naive arithmetic raises TypeError).
    assert getattr(res, "success", False), (
        "xcheck: PTDF LP non-success (status="
        f"{getattr(res, 'status', '?')}): {getattr(res, 'message', '')}")

    p = np.asarray(res.x, dtype=float)
    flows = H @ p - hd

    # --- pinned dual extraction (sections 4.1/4.2) ---
    lam = float(res.eqlin.marginals[0])          # + sign: LMP at ref bus
    ineq = np.asarray(res.ineqlin.marginals, dtype=float)
    mu_plus = -ineq[0::2]                        # >= 0, dual of +flow <= F
    mu_minus = -ineq[1::2]                       # >= 0, dual of -flow <= F
    mu_signed = mu_plus - mu_minus
    lmp = lam - mu_signed @ ptdf                 # reconstruction identity

    # -------------------- internal identity assertions --------------------
    assert np.isfinite(lam) and np.all(np.isfinite(mu_signed)) \
        and np.all(np.isfinite(lmp)) and np.all(np.isfinite(p)), \
        "xcheck: non-finite value in solution/duals"

    # Reference column of PTDF is identically zero => lmp[0] == lam exactly.
    assert abs(lmp[0] - lam) <= 1e-12, (
        f"xcheck: reference-bus reconstruction broke: lmp[0]={lmp[0]!r} "
        f"vs lam={lam!r} (PTDF reference column must be zero)")

    # Dual sign identity (section 13.2): ineqlin.marginals are nonpositive,
    # so both one-sided mus must be nonnegative (tolerance, never == 0.0).
    assert mu_plus.min() >= -_TOL_DUAL_SIGN and mu_minus.min() >= -_TOL_DUAL_SIGN, (
        "xcheck: one-sided line dual came out negative "
        f"(min mu_plus={mu_plus.min()!r}, min mu_minus={mu_minus.min()!r})")

    # A line cannot bind in both directions at once.
    both = np.minimum(mu_plus, mu_minus)
    assert both.max() <= _TOL_PRICE, (
        f"xcheck: line {int(both.argmax())} carries material dual on BOTH "
        f"flow directions (mu_plus and mu_minus both > {_TOL_PRICE} $/MWh)")

    # Primal feasibility: power balance, flow limits, generator bounds.
    assert abs(p.sum() - d.sum()) <= max(_TOL_MW, 1e-9 * max(d.sum(), 1.0)), (
        f"xcheck: power balance violated: sum p={p.sum()!r} MW "
        f"vs sum d={d.sum()!r} MW")
    over = np.abs(flows) - F
    assert over.max() <= _TOL_MW, (
        f"xcheck: line {int(over.argmax())} flow exceeds its limit: "
        f"|{flows[int(over.argmax())]!r}| > {F[int(over.argmax())]!r} MW")
    assert p.min() >= -_TOL_MW and (p - pmax).max() <= _TOL_MW, (
        "xcheck: dispatch violates generator bounds")

    # Complementary slackness both ways at LEG_BIND_TAU / TOL_BIND_FLOW:
    # material mu => flow pinned at the signed limit; slack line => no mu.
    for k in range(n_line):
        if abs(mu_signed[k]) >= LEG_BIND_TAU:
            want = float(np.sign(mu_signed[k])) * F[k]
            assert abs(flows[k] - want) <= max(TOL_BIND_FLOW, 1e-9 * F[k]), (
                f"xcheck: complementary slackness broke on line {k}: "
                f"mu={mu_signed[k]!r} $/MWh but flow={flows[k]!r} MW "
                f"(expected {want!r} MW)")
        if F[k] - abs(flows[k]) > TOL_BIND_FLOW and abs(mu_signed[k]) > _TOL_PRICE:
            raise AssertionError(
                f"xcheck: line {k} is strictly inside its limit "
                f"(|{flows[k]!r}| < {F[k]!r} MW) yet carries mu="
                f"{mu_signed[k]!r} $/MWh")

    # KKT stationarity, convention-free (ties the reconstructed LMPs to the
    # primal dispatch without trusting any scipy bound-dual sign convention):
    # interior gen => priced at its offer; at pmax => LMP >= offer;
    # at 0 => LMP <= offer.
    for g in range(n_gen):
        price = lmp[pz["gen_bus"][g]]
        if _TOL_MW < p[g] < pmax[g] - _TOL_MW:
            assert abs(price - c[g]) <= _TOL_PRICE, (
                f"xcheck: marginal gen {g} (interior dispatch {p[g]!r} MW) "
                f"not priced at its offer: LMP={price!r} vs c={c[g]!r} $/MWh")
        elif p[g] >= pmax[g] - _TOL_MW and pmax[g] > _TOL_MW:
            assert price >= c[g] - _TOL_PRICE, (
                f"xcheck: gen {g} at pmax but LMP={price!r} < offer={c[g]!r}")
        elif p[g] <= _TOL_MW:
            assert price <= c[g] + _TOL_PRICE, (
                f"xcheck: gen {g} at zero output but LMP={price!r} > "
                f"offer={c[g]!r}")

    binding = sorted(int(k) for k in range(n_line)
                     if abs(mu_signed[k]) >= LEG_BIND_TAU)

    lmp_list = [float(v) for v in lmp]
    mu_list = [float(v) for v in mu_signed]
    return {
        # contract keys owned by the cross-check
        "lmp": lmp_list,
        "mu_signed": mu_list,
        "binding": binding,
        # section 10 aliases + primal quantities the rent identity consumes
        "lmp_usd_per_mwh": list(lmp_list),
        "mu_usd_per_mwh": list(mu_list),
        "binding_lines": list(binding),
        "dispatch_mw": [float(v) for v in p],
        "flow_mw": [float(v) for v in flows],
        "cost_usd": float(c @ p),
        "lam_usd_per_mwh": lam,
    }


def crosscheck_rent(inst, result):
    """Congestion rent in $/h from the PTDF leg's OWN quantities (section 4.5).

    rent := sum_k mu_k * flow_k with flows = PTDF (G p - d) recomputed here
    from the leg's dispatch. Asserts the signed-flow form agrees with BOTH
    the complementary-slackness form sum_k |mu_k| * F_k and the merchandising
    surplus sum_i LMP_i d_i - sum_g LMP_bus(g) p_g within
    TOL_RENT = 0.01 * total_load_mw $/h, and that rent is nonnegative.

    `result` must come from solve_lmp_crosscheck (needs mu_signed/lmp/
    dispatch_mw; section-10 alias keys accepted).
    """
    pz = _parse_instance(inst)
    mu = np.asarray(result.get("mu_signed", result.get("mu_usd_per_mwh")),
                    dtype=float)
    lmp = np.asarray(result.get("lmp", result.get("lmp_usd_per_mwh")),
                     dtype=float)
    assert mu.shape == (pz["n_line"],), "xcheck rent: mu arity mismatch"
    assert lmp.shape == (pz["n_bus"],), "xcheck rent: lmp arity mismatch"
    assert "dispatch_mw" in result, (
        "xcheck rent: result lacks dispatch_mw -- pass the dict returned by "
        "solve_lmp_crosscheck")
    p = np.asarray(result["dispatch_mw"], dtype=float)
    assert p.shape == (pz["n_gen"],), "xcheck rent: dispatch arity mismatch"

    d, F = pz["d"], pz["F"]
    flows = _ptdf(pz) @ (_gen_incidence(pz) @ p - d)   # this leg's own flows

    rent_flow = float(mu @ flows)                       # signed-flow form
    rent_cs = float(np.abs(mu) @ F)                     # compl.-slackness form
    rent_ms = float(lmp @ d - lmp[pz["gen_bus"]] @ p)   # merchandising surplus

    tol = max(TOL_RENT_PER_MW * float(d.sum()), 1e-9)   # $/h, scale-aware
    assert abs(rent_flow - rent_cs) <= tol, (
        f"xcheck rent: signed-flow form {rent_flow!r} $/h disagrees with "
        f"complementary-slackness form {rent_cs!r} $/h (tol {tol!r})")
    assert abs(rent_flow - rent_ms) <= tol, (
        f"xcheck rent: signed-flow form {rent_flow!r} $/h disagrees with "
        f"merchandising surplus {rent_ms!r} $/h (tol {tol!r})")
    assert rent_flow >= -tol, (
        f"xcheck rent: congestion rent came out negative: {rent_flow!r} $/h")
    return rent_flow


# ---------------------------------------------------------------------------
# Self-test: the two hand-built smoke instances (section 3 schema exactly).
# Run: python xcheck.py
# ---------------------------------------------------------------------------

def _hand_instance_3bus():
    """The spec's 3-bus hand example (sections 4.1/6.2 fixture values).

    Triangle 0-1-2, all x = 1.0. Cheap gen ($20) at bus 0, expensive ($50)
    at bus 2, 100 MW load at bus 2. Line 2 (0->2) limited to 40 MW.
    Injection P0 at bus 0 withdrawn at bus 2 splits 2/3 direct (line 2) and
    1/3 around (lines 0, 1), so line 2 binds at P0 = 60: dispatch (60, 40).
    Hand duals: LMP = [20, 35, 50], mu_signed = [0, 0, +45] (forward binding),
    rent = 45 * 40 = 1800 $/h.
    """
    return {
        "n_bus": 3, "ref_bus": 0,
        "lines": [
            {"from": 0, "to": 1, "x_pu": 1.0, "limit_mw": 100},
            {"from": 1, "to": 2, "x_pu": 1.0, "limit_mw": 100},
            {"from": 0, "to": 2, "x_pu": 1.0, "limit_mw": 40},
        ],
        "gens": [
            {"bus": 0, "cost_cents_mwh": 2000, "pmax_mw": 200},
            {"bus": 2, "cost_cents_mwh": 5000, "pmax_mw": 200},
        ],
        "loads_mw": [0, 0, 100],
    }


def _hand_instance_4bus_reverse():
    """4-bus meshed ring with the binding line congested in REVERSE (to->from).

    Ring 0-1-2-3-0, all x = 1.0. Cheap gen ($20) at bus 0, expensive ($50)
    at bus 2, 100 MW load at bus 2. Line 2 is ORIENTED 2->3 but power flows
    3->2 on it (the 0->3->2 delivery path), so it binds in the to->from
    direction: mu_signed[2] must be NEGATIVE.
    Hand solution: P0 splits half per path, line 2 flow = -P0/2, limit 30
    => P0 = 60, P2 = 40. PTDF row of line 2 (ref 0): [0, +1/4, +1/2, -1/4].
    LMP = [20, 35, 50, 5] (bus 3 prices BELOW the cheapest offer --
    counterflow), mu_signed = [0, 0, -60, 0],
    rent = (-60) * (-30) = 1800 $/h.
    """
    return {
        "n_bus": 4, "ref_bus": 0,
        "lines": [
            {"from": 0, "to": 1, "x_pu": 1.0, "limit_mw": 100},
            {"from": 1, "to": 2, "x_pu": 1.0, "limit_mw": 100},
            {"from": 2, "to": 3, "x_pu": 1.0, "limit_mw": 30},
            {"from": 3, "to": 0, "x_pu": 1.0, "limit_mw": 100},
        ],
        "gens": [
            {"bus": 0, "cost_cents_mwh": 2000, "pmax_mw": 300},
            {"bus": 2, "cost_cents_mwh": 5000, "pmax_mw": 300},
        ],
        "loads_mw": [0, 0, 100, 0],
    }


def _assert_close(name, got, want, tol):
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float)
    err = float(np.max(np.abs(got - want)))
    assert err <= tol, f"selftest: {name} off by {err} (got {got.tolist()}, want {want.tolist()})"
    return err


def _selftest():
    import time

    TOL_RECON = 0.05   # section 5 grader-side reconstruction tolerance, $/MWh
    HAND_TOL = 1e-7    # hand values are exact rationals; HiGHS ~1e-11

    print("xcheck.py self-test (spec v2 sections 4.2/4.5, scipy/HiGHS)")

    # ---- (a) 3-bus spec example: forward-binding line ----
    inst3 = _hand_instance_3bus()
    t0 = time.perf_counter()
    r3 = solve_lmp_crosscheck(inst3)
    dt3 = (time.perf_counter() - t0) * 1000.0
    e_lmp3 = _assert_close("3-bus lmp", r3["lmp"], [20.0, 35.0, 50.0], HAND_TOL)
    e_mu3 = _assert_close("3-bus mu_signed", r3["mu_signed"], [0.0, 0.0, 45.0], HAND_TOL)
    assert r3["binding"] == [2], f"selftest: 3-bus binding {r3['binding']} != [2]"
    # reconstruction identity residual against the section 5 tolerance
    ptdf3 = _ptdf(_parse_instance(inst3))
    recon3 = np.asarray(r3["lmp"]) - (r3["lmp"][0] - np.asarray(r3["mu_signed"]) @ ptdf3)
    assert float(np.max(np.abs(recon3))) <= TOL_RECON, "selftest: 3-bus reconstruction identity failed"
    t0 = time.perf_counter()
    rent3 = crosscheck_rent(inst3, r3)
    dtr3 = (time.perf_counter() - t0) * 1000.0
    assert abs(rent3 - 1800.0) <= TOL_RENT_PER_MW * 100.0, f"selftest: 3-bus rent {rent3} != 1800"
    print(f"  (a) 3-bus: lmp={r3['lmp']} mu={r3['mu_signed']} binding={r3['binding']}")
    print(f"      flows={r3['flow_mw']} dispatch={r3['dispatch_mw']}")
    print(f"      max|lmp err|={e_lmp3:.2e}  max|mu err|={e_mu3:.2e}  "
          f"max recon residual={float(np.max(np.abs(recon3))):.2e}")
    print(f"      rent={rent3:.6f} $/h (hand: 45*40=1800)  "
          f"solve={dt3:.2f} ms  rent-check={dtr3:.2f} ms")

    # ---- (b) 4-bus meshed, REVERSE (to->from) binding: mu must be negative ----
    inst4 = _hand_instance_4bus_reverse()
    t0 = time.perf_counter()
    r4 = solve_lmp_crosscheck(inst4)
    dt4 = (time.perf_counter() - t0) * 1000.0
    e_lmp4 = _assert_close("4-bus lmp", r4["lmp"], [20.0, 35.0, 50.0, 5.0], HAND_TOL)
    e_mu4 = _assert_close("4-bus mu_signed", r4["mu_signed"], [0.0, 0.0, -60.0, 0.0], HAND_TOL)
    assert r4["binding"] == [2], f"selftest: 4-bus binding {r4['binding']} != [2]"
    assert r4["mu_signed"][2] < 0.0, "selftest: reverse-binding mu is not negative"
    assert r4["flow_mw"][2] < 0.0 and abs(r4["flow_mw"][2] + 30.0) <= 1e-7, \
        "selftest: line 2 flow is not pinned at -30 MW"
    ptdf4 = _ptdf(_parse_instance(inst4))
    recon4 = np.asarray(r4["lmp"]) - (r4["lmp"][0] - np.asarray(r4["mu_signed"]) @ ptdf4)
    assert float(np.max(np.abs(recon4))) <= TOL_RECON, "selftest: 4-bus reconstruction identity failed"
    t0 = time.perf_counter()
    rent4 = crosscheck_rent(inst4, r4)
    dtr4 = (time.perf_counter() - t0) * 1000.0
    rent4_manual = sum(m * f for m, f in zip(r4["mu_signed"], r4["flow_mw"]))
    assert abs(rent4 - rent4_manual) <= 1e-9, "selftest: rent != sum(mu_k * signed_flow_k)"
    assert abs(rent4 - 1800.0) <= TOL_RENT_PER_MW * 100.0, f"selftest: 4-bus rent {rent4} != 1800"
    print(f"  (b) 4-bus reverse: lmp={r4['lmp']} mu={r4['mu_signed']} binding={r4['binding']}")
    print(f"      flows={r4['flow_mw']} dispatch={r4['dispatch_mw']}")
    print(f"      max|lmp err|={e_lmp4:.2e}  max|mu err|={e_mu4:.2e}  "
          f"max recon residual={float(np.max(np.abs(recon4))):.2e}")
    print(f"      rent={rent4:.6f} $/h == sum(mu*flow)={rent4_manual:.6f} "
          f"(hand: (-60)*(-30)=1800)  solve={dt4:.2f} ms  rent-check={dtr4:.2f} ms")
    print("  bus 3 LMP $5/MWh < cheapest offer $20/MWh: out-of-band counterflow "
          "pricing, as designed")
    print("SELFTEST PASS")


if __name__ == "__main__":
    _selftest()
