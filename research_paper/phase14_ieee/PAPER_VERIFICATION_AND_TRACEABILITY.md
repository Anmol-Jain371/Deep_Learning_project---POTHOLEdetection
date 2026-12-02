# Phase 14 IEEE Manuscript — Source Traceability & Verification Report

## 1. Deliverable Inventory
- Master Manuscript: `research_paper/phase14_ieee/RoadVision_IEEE_Research_Paper.tex` (`IEEEtran` conference format aligned to reference template)
- Compiled PDF Output: `research_paper/phase14_ieee/RoadVision_IEEE_Research_Paper.pdf`
- Modular Sections (`research_paper/phase14_ieee/sections/`):
  - `00_abstract_and_keywords.tex`
  - `01_introduction.tex` (`Fig. 1`: unwatermarked dashcam pothole scene from `raw_survey.mp4`)
  - `02_related_work.tex`
  - `03_proposed_work.tex` (`A. System Architecture` + `Fig. 2`; `B. Vectorized Adaptive MSAC/RANSAC and Cavity Extraction` + `Fig. 3` flowchart + Eqs. 1–5; `C. Causal Budget-Aware Scheduling and Validity Caching` + `Fig. 4` flowchart + Eqs. 6–8)
  - `04_results_and_discussion.tex` (`Tables I–IV`, `Fig. 5` qualitative `be7d6bb9` frames, `Fig. 6` & `Fig. 7` Phase 13B ablations)
  - `05_conclusion.tex`
  - `06_future_work.tex`
- Literature Survey & Citations (`research_paper/phase14_ieee/literature/`):
  - `references.bib` (18 verified peer-reviewed / official references, `18/18` cited in text)
  - `LITERATURE_SURVEY_MATRIX.csv` (1:1 comparison matrix)
- Figures (`research_paper/phase14_ieee/figures/`):
  - `fig_tpl_1_dashcam_scene.png`, `fig_tpl_2_arch_column.png`, `fig_tpl_3_msac_flowchart.png`, `fig_tpl_4_scheduler_flowchart.png`, `fig_tpl_qualitative_v2.png`
  - Phase 13B empirical plots: `fig1_detection_comparison.png/.svg`, `fig2_ref_plane_ablation.png/.svg`, `fig3_depth_resolution_ablation.png/.svg`, `fig4_scheduler_tradeoff.png/.svg`

---

## 2. Claim-to-Source & Evidence Traceability

| Paper Section / Element | Source Code / Evidence File | Gate Category (`PAPER_CLAIMS_REGISTER.md`) |
| :--- | :--- | :--- |
| V2 Relative-Only & Null Contract | `roadvision_v2/pipeline.py`, `roadvision_v2/schemas.py` | Category A |
| `dataset_unified` & `Pothole440` Audits (`328` `dHash<=6`, `40/40` empty GT) | `runs/evaluation/phase13b/phase13b_full_20261127_141045_379088/aggregate_metrics.json` | Category A & E |
| YOLOv8n vs YOLOv8s Detection Benchmark (`Table I`, `Fig. 6`) | `.../tables/detection_comparison.csv`, `aggregate_metrics.json` | Category C (Exploratory Only) |
| Stratified-Quadrant Annulus & Batched MSAC/RANSAC (`Eqs. 1-4`, `Table II`, `Fig. 3`, `Fig. 6`) | `experiments/optimized_relative_depth.py`, `.../result_geometry.json`, `.../reference_plane_ablation.csv` | Category B (Synthetic Validation) |
| Elliptical-Core Cavity & Polarity/IQR Gates (`Eq. 5`) | `experiments/core_aware_cavity_extraction.py`, `.../result_depth_cavity.json` | Category C (Exploratory) |
| Depth Backbone & Resolution Scaling (`Table III`, `Fig. 7`) | `.../result_depth_cavity.json`, `.../depth_resolution_ablation.csv` | Category A & C |
| Causal Scheduler `E_budget_aware` & EMA (`Eqs. 6-7`, `Table IV`, `Fig. 4`, `Fig. 7`) | `experiments/adaptive_depth_scheduler.py`, `experiments/track_depth_cache.py`, `.../result_scheduler_temporal.json` | Category B & C |
| Phase 9 Quality Composite (`Eq. 8`, `784` obs) & Qualitative `be7d6bb9` (`Fig. 5`) | `roadvision_v2/quality/assessment.py`, `.../result_quality_geo_maint.json`, `artifacts_v2/be7d6bb9...` | Category C & D |
| Negative Controls & Known Open Gaps (`Sec. VI`) | `.../result_quality_geo_maint.json`, `reports/PHASE13B_CORRECTIONS/logs/` | Category B & E |
