# Calibration

How the instance distribution and the reward ladder were measured and chosen,
and the decision records behind every non-obvious constant. This is the
difference between *inheriting* generator parameters and *authoring* them:
every number that governs difficulty is measured here against the metric that
governs it, and any change is proven to preserve the three-legged ground truth
before adoption.

Reproduce any number:

```bash
python calibration/measure.py --n 200            # difficulty sweep + ship gate (writes sweep_results.json)
N_INSTANCES=200 python tests/test_validation.py  # two-leg cross-check + FD certificate + 24 attack gates
```

The cross-check needs **only scipy** — there is no validation-only extra to
install (contrast the dcopf sibling's `pandapower`; see DR-2 below). That is a
deliberate selling point, not an accident of the build.

## The metrics that matter

- **Reward-ladder separation** — the total-reward gap between adjacent
  baseline rungs (uniform-λ < two-bus-given-set < optimal), graded through the
  real reward stack. **Ship gate: mean separation ≥ 0.08 on both rungs.** This
  is what guarantees the ladder discriminates naive from skilled play.
- **Class mix** — zero-binding / one / two-plus binding lines. Targets
  ~15–20% / ~50% / ~30%; the two-plus class is the multi-marginal difficulty.
- **Out-of-band fraction** — instances with some LMP outside the offer band,
  with a below-cheapest / above-priciest / negative side decomposition (the
  tiered stack is asymmetric, so the side matters and is published).
- **Accept rate** — fraction of raw draws surviving the acceptance pipeline;
  high rejection would bias the accepted sample. No survivor-bias claim without
  this number.
- **Congested nodal spread** — `max LMP − min LMP` on congested instances;
  target \$25–60/MWh band.
- **Rounded-truth pass rate** — the anti-bimodality certificate (gate 22): the
  true duals rounded to the prompt's 2 decimals must still score ≥ 0.95. Must
  be 100%.

## Sweep (n = 60 per config, 2026-07-06; full table in `sweep_results.json`)

Median and mean total reward per rung, graded through the real stack. **Sep1 /
sep2 are MEAN separations** (uniform-λ → two-bus, two-bus → optimal) — the
ship-gate instrument (DR-C).

| config | mix z/1/2+ | oob | median ul/tb/opt | mean ul/tb/opt | sep1 | sep2 | acc |
|---|---|---|---|---|---|---|---|
| **default (SHIPPED)** | **22/48/30%** | **43.3%** | 0.25 / 1.00 / 1.00 | 0.41 / 0.66 / 1.00 | **0.246** | **0.341** | 51.7% |
| tight-limits | 28/57/15% | 43.3% | 0.25 / 1.00 / 1.00 | 0.46 / 0.66 / 1.00 | 0.196 | 0.341 | 65.0% |
| loose-limits | 45/40/15% | 28.3% | 0.25 / 1.00 / 1.00 | 0.59 / 0.78 / 1.00 | 0.189 | 0.223 | 75.0% |
| more-chords | 27/43/30% | 41.7% | 0.25 / 1.00 / 1.00 | 0.45 / 0.67 / 1.00 | 0.222 | 0.328 | 61.7% |
| chords+tight | 45/42/13% | 28.3% | 0.25 / 1.00 / 1.00 | 0.59 / 0.78 / 1.00 | 0.189 | 0.223 | 70.0% |
| interpolated | 65/32/3% | 23.3% | 1.00 / 1.00 / 1.00 | 0.74 / 0.82 / 1.00 | 0.079 | 0.184 | 81.7% |
| bias-high | 25/60/15% | 41.7% | 0.25 / 1.00 / 1.00 | 0.44 / 0.67 / 1.00 | 0.234 | 0.328 | 61.7% |
| big-buses | 23/57/20% | 43.3% | 0.25 / 1.00 / 1.00 | 0.43 / 0.66 / 1.00 | 0.234 | 0.341 | 51.7% |
| re-tier-gens | 33/42/25% | 38.3% | 0.25 / 1.00 / 1.00 | 0.50 / 0.70 / 1.00 | 0.198 | 0.302 | 70.0% |

All configs: rounded-truth pass rate 100%, congested nodal spread \$38–53/MWh,
`k_hat` 0.693 (= ln 2, the pinned `K_LMP`), zero leg mismatches / FD failures /
rent failures on the N=200 validation run.

Reading: the two-bus baseline's **median** is a useless ship-gate instrument —
it reads 1.00 on almost every config because the median instance is in-band,
so the median sep(two-bus → optimal) is ~0.000 everywhere (visible in
`sweep_results.json` as `separation_tb_to_opt_median`). The **mean** is the
correct instrument (DR-C): it integrates the bimodal baseline's ~1.0 in-band
and ~0.21 out-of-band modes and recovers the real ~0.34 kill. The `default`
config is the only one that clears both mean-separation floors *and* holds the
best two-plus mix at 30% — the multi-marginal class that is the hardest to
reach (the spike warned it needs more buses; the shipped generator weights the
bus draw high on congested classes). `interpolated` collapses to a 65%
zero-binding mix where even the mean sep1 falls under 0.08 — rejected.

## Shipped configuration (v0.1.0)

`DEFAULT_GEN_CONFIG` = the sweep's **default** config — chosen for the best
two-plus mix (30%) among configs that pass both mean-separation ship gates.
Class mix 22/48/30% (zero/one/two-plus), out-of-band 43.3%, congested nodal
spread \$43.7/MWh.

Validation on dataset seeds 0–199 (N=200): **0/200** B-θ-vs-PTDF leg LMP
disagreements and **0/200** μ disagreements (worst |ΔLMP| 1.3e-12, |Δμ|
5.9e-12 against a 1e-2 tolerance); **0/200** finite-difference certificate
failures; **0/200** congestion-rent three-way identity failures; 0 cap
violations; 152/200 congested (76%), 55/200 two-plus (28%), 89/200 out-of-band
(44%). Rejection decomposition over 200 raw draws (52% accept): 42%
primal-infeasible (the dominant cost, as in the dcopf sibling), 4.5%
alternate-support-span, 1% fd-interval-crossing, 0.5% weak-μ, and zero
pathological-leverage / μ-rank-deficient / fd-true-kink / leg-mismatch. All 24
attack gates green.

## Decision records

Records 1–16 are pinned in SPEC v2 §14; records A–E were made during
finalization (2026-07-06). Where a session record reverses or supersedes a
spec record it says so.

### Session decision records (2026-07-06)

- **DR-A — KKT-gate exploit and fix (reverses spec DR-3 / §7).** The spec
  originally gated `lmp_accuracy` and `mu_accuracy` on the consistency gate
  **only** — not on binding-set correctness — reasoning that Jaccard already
  prices binding errors and reconstruction (F4) ties μ to the claimed LMPs, so
  double-gating would price the same mistake twice. An adversarial payload
  broke that: on a series/parallel corridor with identical PTDF rows, an answer
  carrying the **true prices** but a **disjoint (wrong) binding set** —
  "correct prices, wrong attribution" — passes F1–F4 *exactly* (the parallel
  slack row equals the binding row, so the reconstruction identity is blind to
  which line is blamed) and farmed **~0.70**. The fix gates `lmp_accuracy` and
  `mu_accuracy` on binding-set correctness: claimed set ≠ true set ⇒ both 0.0
  even when the prices are exact. Rationale: the model derives *everything*
  from the same LP, so "correct prices with wrong attribution" is not a
  coherent dual solution a solver would ever emit — it only arises from gaming.
  This is not double-pricing an honest mistake; it is closing a laundering
  channel. Measured farm-kill: the exploit payload drops from **0.70 → 0.25**
  (gate 23). The epsilon-μ hedge (gate 20) collapses the same way (0.92 →
  0.25). Binding_set was also made false-positive-penalized so a gross superset
  scores ~0 (gate 8b).

- **DR-B — ReDoS fix.** The parser's anchor regex was hardened against
  catastrophic backtracking on adversarial input: the brace-free
  `\{[^{}]*"lmp_usd_per_mwh"[^{}]*\}` character-class form has no nested
  quantifier to blow up, and the bracket-bomb / deep-nesting payloads (gate 5)
  confirm the parser returns `None` in bounded time rather than hanging. The
  exception ladder catches `(ValueError, RecursionError, TypeError)` so no
  crafted payload escapes as an unhandled grader exception.

- **DR-C — mean-vs-median ship gate (bimodal-baseline rationale).** The ship
  gate measures **mean** total-reward separation between rungs, not median. The
  Tier-2 two-bus baseline is deliberately bimodal: it scores ~1.0 on in-band
  instances (the band-clip is the identity) and ~0.21 on out-of-band instances
  (the clipped price vector leaves the binding-row span, F4 closes the gate —
  the designed kill). Because out-of-band is < 50% of instances, the *median*
  two-bus instance is in-band at ~1.0, which reads a spurious 0.000
  two-bus → optimal separation and hides the entire kill. The mean integrates
  over both modes and recovers the real ~0.34 separation. `measure.py` prints
  **both** the median and mean ladders for transparency, keeps the per-class
  breakdown (the separation lives on the out-of-band slice — that stays
  visible), and the ship-gate flags/summary read the mean. Shipped config: mean
  sep(uniform-λ → two-bus) = 0.246, mean sep(two-bus → optimal) = 0.341 — both
  clear 0.08.

- **DR-D — out-of-band lands ~43%, not the §9 25–35% target (fallback
  applies).** SPEC §9 targeted 25–35% out-of-band; the shipped 76%-congested
  re-target overshoots to 43.3%. This is arithmetically unreachable at the high
  congested rate: among congested instances out-of-band is 48–63% everywhere,
  so pushing congestion to 76% (needed for the two-plus class) drags
  out-of-band up with it. Per the §9 pre-committed fallback (spec DR-13), the
  response is to **ship the measured fraction, documented** — the README says
  44%, not 25–35% — and match the Tier-2 kill claim to it. The side
  decomposition is published: overwhelmingly above-priciest (~92%) with a
  below-cheapest / negative tail (~8–12%). The same fallback pins the gate-2
  CEILING to the **measured** uniform-λ median (0.250), superseding the §2
  prose expectation of ~0.38–0.42 (which assumed the 15–20% zero-binding mix;
  at 76% congested the Tier-1 median lands on the 0.25 spam floor).

- **DR-E — alternate-support generation reject (~4.5% of draws).** Generation
  rejects any raw draw where some non-binding line's PTDF row lies within
  `TOL_SPAN = 1e-6` of the span of the binding rows (normalized residual). This
  closes the series-line misattribution channel *at the source* — the geometry
  that DR-A's grading gate is the backstop for. It fires on ~4.5% of raw draws
  (measured), well inside the rejection budget, and the alternative (accepting
  the documented ≤0.70 misattribution farm and relying on the grader alone) is
  strictly worse. Cheap insurance: one extra rank-style check per instance,
  inside the LP budget, and the spike's ~zero rank-certificate rejects show the
  geometry is rare.

- **DR-F — frontier probe run; no re-tier triggered; binding-gate is the
  discriminator.** The pre-committed protocol (SPEC §2) said: run a frontier
  probe, and if Opus clears 0.9 on the multi-binding subset, re-tier harder
  (more buses / three binding lines). Result (Opus 4.8, 30 examples, 16k
  tokens, 2026-07-06): mean 0.267 overall; **15/30 truncated** (Opus solves
  the DC power flow by hand and exhausts the budget — output mean 10.1k
  tokens); on the 15 completed rollouts mean 0.535 with a real 0.21→1.0
  spread (6 exact / 6 right-structure-wrong-binding at 0.21 / 3 consistent-
  but-wrong at 0.25). Opus does **not** clear 0.9 on any subset, so **no
  re-tier**. The probe's second finding governs `K`: the binding-set-
  correctness gate (DR-A) is the dominant discriminator — when Opus gets the
  binding set right it gets the prices right too, so `K_LMP`/`K_MU` are barely
  exercised and stay at their analytically-pinned values (ln 2 / 5.0). A
  denser `K` sweep would only move the correct-binding-imperfect-price
  regime, which the frontier rarely reaches. Reproduce: the harness in the
  README `vf-eval` line; the 15/30 truncation says a cleaner published
  baseline would use a higher token budget, noted for any re-baseline.

### Spec decision records (SPEC v2 §14, carried)

1. **IPM dual-comparison detector demoted** — scipy exposes no crossover
   control, so a vertex-vs-vertex dual comparison would be vacuous.
2. **Pandapower cross-check dropped** — no clean nodal duals, and dropping it
   is what makes the dependency story scipy-only. This is why the independence
   phrasing is "two independently *formulated* LPs solved by the same engine,
   cross-checked by a solver-agnostic finite-difference certificate" and never
   "two/three independent implementations."
3. ~~mu_accuracy gated on the consistency gate only, not on binding
   correctness.~~ **Reversed by DR-A** — now gated on binding-set correctness
   too, to close the correct-prices-wrong-attribution channel.
4. **MU_NORM_FLOOR = \$5.00** over the alternative \$1.00 — it is the same
   constant as the LMP scale floor (one fewer), and the \$0.50 generation
   weak-μ floor makes anything ≥ \$1 safe.
5. **PTDF recomputed at every grading call, never stored in info** — trivial at
   n_bus ≤ 10, keeps the grader independent of generation-time state, and dodges
   the nested-list Arrow column.
6. **Alternate-support span reject at generation** rather than accepting the
   documented ≤0.70 misattribution farm — see DR-E for the measured cost.
7. **Units: cents → \$ conversion at solver entry** (not solve-in-cents +
   divide-duals) so every dual is natively \$/MWh and no threshold can be 100×
   off. Cents exist only inside `inst["gens"][i]["cost_cents_mwh"]`.
8. **Fractional consistency retained with a pinned 4-family denominator** (over
   a binary proposal); the resulting work-free 0.25 spam floor (format +
   consistency) is *published* as a ladder row, not hidden.
9. **Loads stay integer MW** — the FD probe perturbs internally by ±0.5 MW while
   the published instance data stays all-integer.
10. **p_min dropped deliberately: pmin == 0 by design** — stated in the schema
    and the prompt, so the port removes the dcopf sibling's `p_min` on purpose.
11. **Zero-binding class re-targeted ~15–20%** (from ~30%); the measured sweep
    value supersedes and lands in gate 2's CEILING (see DR-D).
12. **Tier-2 pinned as band-clip + true binding set + least-squares μ** — it
    self-launders as hard as possible, and is killed only by the out-of-band
    span break (the designed mechanism, not a weak baseline).
13. **Out-of-band fallback pre-committed** — publish the measured fraction and
    re-tier if unreachable (invoked as DR-D).
14. **Re-tier protocol pre-committed** — a frontier baseline clearing 0.9 on the
    multi-binding subset triggers more buses / 3 binding lines / `n_gen_range
    (4,6)`, mechanically. Not tripped (the frontier probe has not run).
15. **Parser style: bimanual** (arity checks in the parser, single shared gate)
    over the dcopf-lenient parse-then-check-in-format style.
16. **Repo name kept** despite the redundancy nit (nodal pricing = LMP); already
    pinned in house records, and redundancy is harmless for search.

## Stylizations stated, not hidden

1. **Lossless DC network** — no marginal-loss LMP component (identically zero
   and omitted). Real ISO LMPs are three-part (energy + congestion + loss); this
   environment isolates the congestion component, which is where the dual-space
   skill lives.
2. **Reference pinned to bus 0** — components will not match any ISO's
   distributed-slack convention; the pin is for verifiability (the
   `congestion[0] == 0` tripwire).
3. **`LMP_CAP = \$2,000/MWh` is a numerical filter, not a market price cap** —
   real ISO LMPs exceed offer caps via penalty factors and scarcity adders;
   with offers topping out ~\$130 here, \$2,000 only catches pathology, and it
   is named "pathological-leverage reject" everywhere it is published.
4. **Congestion oversampled** — a real N-1-planned grid is mostly uncongested;
   a realistic sample would not exercise the skill.
5. **`K_LMP` / `K_MU` provisional** — pinned analytically to the published
   ladder rows, not yet swept against frontier behavior; a mid-build frontier
   probe (designed, not run) will finalize them, and this is stated in the
   README rather than presented as measured.
