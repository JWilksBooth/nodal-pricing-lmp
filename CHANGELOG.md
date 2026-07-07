# Changelog

## 0.1.0 — 2026-07-06

Initial release.

- Locational marginal pricing (LMP) as a dual-space reasoning task on a
  congested lossless DC network: nodal LMPs, the energy/congestion
  decomposition against reference bus 0, the binding-line set, and signed line
  shadow prices. The model sees instance data only — never the solved dispatch.
- Three-legged ground truth: primary B-θ angle-space LP and an independently
  formulated PTDF injection-space LP (both scipy/HiGHS), cross-checked by a
  solver-agnostic finite-difference value-function certificate. 0/200 leg LMP
  and μ disagreements; 0/200 FD-certificate and congestion-rent failures on
  every dataset seed. The cross-check needs only scipy — no validation-only
  extra.
- Five-part weighted rubric (format 0.10 / consistency 0.15 / binding_set 0.15
  / lmp_accuracy 0.45 / mu_accuracy 0.15) with a single shared parse gate and a
  KKT-consistency hard gate; format-invalid answers zero-cascade across all
  five rewards.
- 24 regression-tested attack gates, including the correct-prices-wrong-
  attribution laundering channel (gated to ~0.25) and its generation-side
  alternate-support reject.
- Difficulty calibrated by sweep: reward-ladder mean separation (the ship gate,
  measured on the mean because the two-bus baseline is bimodal), class mix, and
  the out-of-band counterflow fraction. See CALIBRATION.md for the shipped
  config and decision records.
