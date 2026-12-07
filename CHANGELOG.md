# Changelog

## Revision (December 2026) — server version

### Added
- `pv_fuzzy_brier.py` (notebook section 22): Brier score of the fuzzy memberships with climatology,
  uniform and crisp references, cluster-bootstrap intervals, Murphy decomposition and reliability
  diagrams (top label and one-vs-rest).
- `pv_absorption_fix.py` (section 23, protocol P21): remedies for residual absorption — neighbour
  ratio, weather-regime (clearness index × hour) normalisation and a separately trained masked
  network; detectors N4, N34, M and M4 compared with S0/S4 at the S0 alarm budget, pre-specified
  paired comparisons with Holm correction.
- `pv_eta_slowfast.py` (section 24, P20): retrained unbounded slow–fast efficiency head
  (station slow factor with breaks, monthly fleet term, fast factor), re-estimation with the network
  frozen, step-recovery and overgeneration-absorption checks, sensitivity to knots and penalties.
- `pv_ablation_components.py` (section 25, P22): 2 × 2 design graph × physics term, graph without
  physical prior, shuffled graph and α_ph ∈ {10, 100}, five seeds each with own frozen checkpoints.
- `server/` and `tools/build_server_notebooks.py`: multi-GPU orchestration (17 notebooks, 183 jobs,
  90 trainings, resume, status); hidden size 64 for all networks.
- `pv_fig_layout.py`: automatic figure layout (1 × 2 → 2 × 1, legends moved off the data).
- Tests for sections 22–25, the server orchestrator, figure layout and the seed audit.

### Changed
- Five training seeds `{0, 1, 42, 77, 4700}` in every semi-synthetic protocol (previously two in
  part of the protocols); P15/P16 multimodal models trained once per seed with the same five seeds.
- Modal scenario generator (`pv_semisynth_modal_gen.py`): the meter-fault strength is drawn from its
  own range and the obstruction strength is no longer overwritten; the generator stops if a labelled
  strength lies outside its range. Results of P15/P16 before this fix are not comparable.
- Figures are written only as PNG (`pv_png_only.py`).

### Not changed
- The frozen detection model of section 5 and the modules of sections 1–21; the new analyses only
  read their results. Weight hashes are checked before and after every protocol.
