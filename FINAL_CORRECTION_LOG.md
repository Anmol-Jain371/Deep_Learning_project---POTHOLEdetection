# Phase 15 Manuscript Correction Log

**Manuscript Title:** *RoadVision AI: Budget-Aware Monocular Pothole Assessment Using Robust Surface Estimation and Validity-Aware Temporal Inference*
**Base Manuscript:** ChatGPT-generated 10-page IEEE manuscript (`RoadVision_IEEE_Research_Paper_(1).pdf`), faithfully reconstructed in pure editable `IEEEtran` LaTeX without substituting the older Antigravity draft (`research_paper/phase14_ieee/`).
**Date:** 2026-12-02

---

## Itemized Corrections Executed

### Task 1 — Canonical Run Alignment (`133421_443198` $\to$ `141045_379088`)
1. Verified `RoadVision_Phase13B_Final_Evidence.zip` (`PACKAGE_MANIFEST.json`, 49 files, matching SHA-256 hashes) and `runs/evaluation/phase13b/phase13b_full_20261127_141045_379088/` against `phase13b_full_20261127_133421_443198`.
2. Adopted `phase13b_full_20261127_141045_379088` as the single canonical manuscript run across Abstract, Sections VI-A through VI-G, Tables IV–VIII, Figs. 3–6, Section VII (Conclusion), `figures/generate_phase15_plots.py`, and `MANUSCRIPT_CLAIM_TRACEABILITY.csv`.
3. Removed the inaccurate claim that the alternate run was "unavailable"; explicitly explained why `133421_443198` is excluded from mixed tables (`Section VI-A` and `RUN_SELECTION_AND_PROVENANCE.md`).
4. Maintained strict separation between detector-only latency/$\text{FPS}_{\text{det}}$, synthetic region-extraction timing, frozen-stream simulated $\text{FPS}_{\text{sim}}$, and unmeasured live end-to-end throughput.

### Task 2 — Algorithm & Figure Numbering Fixes
1. Eliminated the numbering collision where Section V-E referenced "Algorithm 3", the float header displayed `Algorithm 1`, and the bottom caption displayed `Fig. 3. Frame-processing pseudocode`.
2. Converted the pseudocode into a genuine `algorithm` + `algorithmic` (`IEEEtran`-compatible) environment (`\label{alg:frame_step}`), updated all prose cross-references to `Algorithm~\ref{alg:frame_step}` (`Algorithm 1`), and removed the redundant figure caption.
3. Independently numbered figures `Fig. 1` through `Fig. 6` using LaTeX `\ref{fig:...}` labels (no hardcoded figure numbers).

### Task 3 — Numerical-Precision Terminology Fix
1. Updated Table VI's caption from `DEPTH-MODEL ABLATION (17 FRAMES, 42 BOXES; FP16 AUTOCAST)` to explicitly state both precision regimes: `Depth-Model Ablation (17 Frames, 42 Boxes; Experimental FP16 Autocast [FP16-AC] and FP32; 141045_379088)`.
2. Explicitly distinguished the three precision configurations across Section III-B and Section VI-D: experimental `fp16_autocast` (`FP16-AC`), experimental `fp32`, and deployed runtime `balanced`-mode explicit half-precision weights (`fp16_weights`).

### Task 4 — Mathematical & Implementation Fidelity Corrections
1. **Adaptive Depth Scheduling (Section V-C, Eq. (15)):** Explicitly stated that an empty candidate set ($\mathcal{T}_t = \emptyset$) immediately returns $u_t = 0$ (`NO_CANDIDATES`) before per-track checks, so `CAMERA_CHANGE` and `SCENE_CHANGE` trigger depth consideration only when $|\mathcal{T}_t| > 0$. Documented that `starvation_due` ($s_t$) is raised unconditionally by `NEW_TRACK` and `MEASUREMENT_EXPIRED`, and by `INVALID_RETRY`/`PERIODIC_REFRESH` upon reaching `starvation_override_sec = 0.40 s`.
2. **Optimized Robust Plane Estimation (Section V-A, Eqs. (6)–(8)):** Documented the minimum six-inlier condition ($C_{k^*} \ge 6$) guarding Eq. (8)'s adaptive iteration bound update, documented two-stage refinement (`>= 6` inliers) and the rank-deficient refinement fallback that reverts to OLS while setting `plane_degenerate = True` (causing gate rejection), and preserved the exact truncated absolute-residual tie-breaker $\sum_j \min(e_{kj}, \theta)$ rather than squared-residual MSAC.
3. **Elliptical Cavity Extraction (Section V-B, Eqs. (9)–(10)):** Explicitly added Eq. (9) defining local center coordinates $c_x = (w-1)/2$ and $c_y = (h-1)/2$ for $x \in [0, w-1], y \in [0, h-1]$ alongside semi-axes $r_x = \max(1.0, 0.45w)$ and $r_y = \max(1.0, 0.45h)$.
4. **Measurement-Quality Assessment (Section V-E, Eqs. (19)–(20)):** Clarified that Eq. (20) specifies the continuous fresh index $Q_{\text{cont}}$ prior to gating/cache constraints; documented the $E \ge 0.50$ coverage floor (`min_component_coverage_for_index`), missing `q_geom` rejection, `INVALID` / `INSUFFICIENT_EVIDENCE` `None` gating, `CACHED_VALID` parent-quality freshness cap, and heuristic non-probabilistic interpretation.

### Task 5 — Vector System Architecture Figure Overhaul (`Fig. 1`) & Schematic Polish (`Fig. 2`)
1. Authored a clean editable TikZ source ([figures/fig1_architecture.tex](file:///d:/DeepLearning/Deep_Learning_project---POTHOLEdetection/research_paper/phase15_ieee/figures/fig1_architecture.tex)) compiled to vector PDF ([figures/fig1_architecture.pdf](file:///d:/DeepLearning/Deep_Learning_project---POTHOLEdetection/research_paper/phase15_ieee/figures/fig1_architecture.pdf)) eliminating the overlapping `Inspection outputs` border crossing and `skip` arrow collision, ensuring clean arrowheads and distinct `run (u_t=1)` vs. `skip (u_t=0)` + dashed `track state feedback` branches.
2. Authored vector TikZ source ([figures/fig2_annulus_core.tex](file:///d:/DeepLearning/Deep_Learning_project---POTHOLEdetection/research_paper/phase15_ieee/figures/fig2_annulus_core.tex)) $\to$ [figures/fig2_annulus_core.pdf](file:///d:/DeepLearning/Deep_Learning_project---POTHOLEdetection/research_paper/phase15_ieee/figures/fig2_annulus_core.pdf) with non-overlapping margin callouts ($m_x$, $m_y$).
3. Re-plotted quantitative vector figures `fig3`–`fig6` from canonical `141045_379088` data via [figures/generate_phase15_plots.py](file:///d:/DeepLearning/Deep_Learning_project---POTHOLEdetection/research_paper/phase15_ieee/figures/generate_phase15_plots.py) with clean point-label spacing on `fig4_depth_tradeoff.pdf`.

### Task 6 — Bibliography Verification & Formatting Fixes (`references.bib`)
1. Verified all 24 references against official publication records (zero fabricated entries).
2. Fixed Reference `[22]` (ByteTrack) missing DOI underscore $\to$ `10.1007/978-3-031-20047-2_1` (HTTP-verified redirect to SpringerLink chapter).
3. Fixed Reference `[24]` (Poggi et al.) broken CVF OpenAccess underscores via `\url{...}` (`HTTP 200 OK`) and added official IEEE DOI `10.1109/CVPR42600.2020.00329`.
4. Added official DOI metadata `10.1109/TCYB.2021.3060461` plus volume/issue/pages (`vol. 52, no. 7, pp. 5799-5808, 2022`) to Reference `[5]` (Fan et al.) and verified Reference `[21]` (`10.1109/CVPR.2019.00137` -> AdaFrame).

### Tasks 7–9 — Limitations, Layout, and Clean Compilation
1. Preserved full transparent disclosure of all frozen-repo limitations, unpatched test import error, failed maintenance flags, zero-image fixed-threshold matcher, near-duplicates, lack of metric depth GT, and simulated scheduling caveats (Section VI-G).
2. Fixed Table I, Table III, Table VI, and Table VII column widths and Eq. (15) spacing so `pdflatex` + `bibtex` + `2x pdflatex` compiles with **0 errors, 0 undefined citations/references, 0 Overfull hboxes**, across 11 balanced IEEE two-column pages with placeholder author block retained per Task 9.
