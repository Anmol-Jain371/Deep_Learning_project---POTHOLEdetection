# Phase 14 IEEE Manuscript — Source Traceability & Verification Report

## 1. Deliverable Inventory
- Master Manuscript: `research_paper/phase14_ieee/RoadVision_IEEE_Research_Paper.tex` (`IEEEtran` journal class)
- Modular Sections (`research_paper/phase14_ieee/sections/`):
  - `00_abstract_and_keywords.tex`
  - `01_introduction.tex`
  - `02_related_work.tex`
  - `03_methodology.tex`
  - `04_system_architecture.tex`
  - `05_algorithms_and_math.tex`
  - `06_results_and_discussion.tex`
  - `07_limitations_and_conclusion.tex`
- Literature Survey & Citations (`research_paper/phase14_ieee/literature/`):
  - `references.bib` (18 verified peer-reviewed / official references, `18/18` cited in text)
  - `LITERATURE_SURVEY_MATRIX.csv` (structured comparison matrix aligned 1:1 with `references.bib`)
- Publication Figures (`research_paper/phase14_ieee/figures/`):
  - `fig0_system_architecture.png` / `.pdf` (generated architecture & cache-contract diagram)
  - `fig1_detection_comparison.png` / `.svg` (copied from Phase 13B run `phase13b_full_20261127_141045_379088`)
  - `fig2_ref_plane_ablation.png` / `.svg` (Phase 13B synthetic reference-plane ablation)
  - `fig3_depth_resolution_ablation.png` / `.svg` (Phase 13B depth model & resolution scaling)
  - `fig4_scheduler_tradeoff.png` / `.svg` (Phase 13B scheduler trade-off)

---

## 2. Claim-to-Source & Evidence Traceability

| Paper Section / Element | Source Code / Evidence File | Gate Category (`PAPER_CLAIMS_REGISTER.md`) |
| :--- | :--- | :--- |
| V2 Relative-Only & Null Contract | `roadvision_v2/pipeline.py`, `roadvision_v2/schemas.py` | Category A |
| Operating Modes (`live`, `balanced`, `survey`) | `config/roadvision_v2.yaml`, `roadvision_v2/config.py` | Category A & D |
| YOLOv8n + Pure-IoU ByteTrack (`fuse_score: False`) | `road_tracker.yaml`, `config/roadvision_v2.yaml` | Category A |
| `dataset_unified` & `Pothole440` Audits (`328` `dHash<=6`, `40/40` empty GT) | `runs/evaluation/phase13b/phase13b_full_20261127_141045_379088/aggregate_metrics.json` | Category A & E |
| YOLOv8n vs YOLOv8s Detection Benchmark (`Table I`, `Fig. 2`) | `runs/evaluation/phase13b/.../tables/detection_comparison.csv`, `aggregate_metrics.json` | Category C (Exploratory Only) |
| Stratified-Quadrant Annulus & Batched MSAC/RANSAC (`Eqs. 1-4`, `Table II`, `Fig. 3`) | `experiments/optimized_relative_depth.py`, `.../result_geometry.json`, `.../reference_plane_ablation.csv` | Category B (Synthetic Validation) |
| Elliptical-Core Cavity & Polarity/IQR Gates (`Eqs. 5-7`) | `experiments/core_aware_cavity_extraction.py`, `.../result_depth_cavity.json` | Category C (Exploratory) |
| Depth Backbone & Resolution Scaling (`Table III`, `Fig. 4`) | `.../result_depth_cavity.json`, `.../depth_resolution_ablation.csv` | Category A & C |
| Causal Scheduler `E_budget_aware` (`Eq. 8`, `Alg. 1`, `Table IV`, `Fig. 5`) | `experiments/adaptive_depth_scheduler.py`, `.../result_scheduler_temporal.json`, `.../scheduler_ablation.csv` | Category C (Frozen 150f Clip) |
| Continuous-Time EMA & Five-State Lifecycle (`Eq. 9`, Step Trace) | `experiments/track_depth_cache.py`, `.../result_scheduler_temporal.json` | Category B (Synthetic Validation) |
| Phase 9 Quality Composite & Monotonicity (`Eq. 10`, `784` obs) | `roadvision_v2/quality/assessment.py`, `.../result_quality_geo_maint.json` | Category C & Limitation Logged |
| Phase 10-12 2.5D Grids, GPS Sync/Cluster, Review Triage | `roadvision_v2/geometry/surface.py`, `roadvision_v2/geospatial/`, `roadvision_v2/maintenance/analytics.py` | Category B & D |
| Async API, Bounded Queue, GPU Lock, Dashboard | `roadvision_api_v2/routes.py`, `job_manager.py`, `roadvision-dashboard/src/App.jsx` | Category D |
| Negative Controls & Known Defects (`8/8` controls) | `.../result_quality_geo_maint.json`, `reports/PHASE13B_CORRECTIONS/logs/` | Category B & E |

---

## 3. Compliance & Syntax Verification Status
- **Category F Prohibitions Enforced:** Zero claims of `84.7% mAP50`, `92.4% Precision`, metric cm/volume/asphalt estimates, `0.56 cm MAE`, lossless plane-fitting speedups, or calibrated quality probabilities.
- **Automated LaTeX Audit:** Verified zero stray Markdown backticks, balanced braces/environments, escaped `_` and `%` inside `\texttt{}` and prose, `18/18` matching BibTeX citations, `0` undefined `\ref{}` labels, and `100%` existing `\includegraphics{}` targets.
- **PDF Compilation Note:** Local `pdflatex`/`xelatex`/`tectonic` binaries are not installed in this Windows environment; compile on Overleaf or any TeX Live / MiKTeX distribution via standard `pdflatex` $\to$ `bibtex` $\to$ `pdflatex` $\times 2$.
