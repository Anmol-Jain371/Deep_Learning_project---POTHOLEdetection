# Run Selection and Provenance Verification

**Project:** RoadVision AI (Frozen Codebase Audit)
**Date:** 2026-12-02
**Canonical Run Selected:** `phase13b_full_20261127_141045_379088`
**Archive Source:** `RoadVision_Phase13B_Final_Evidence.zip`

---

## 1. Selection Decision and Criterion

Following the Phase 15 protocol, both completed full-mode evaluation directories under `runs/evaluation/phase13b/` were audited against their execution logs, configuration snapshots, source-code SHA-256 digests, and archive manifests:

- **Candidate A (Earlier Full Run):** `phase13b_full_20261127_133421_443198` (started `2026-11-27T08:04:40.488347+00:00`, completed `08:06:10Z`; archived separately in `RoadVision_Phase13B_Run_Evidence_phase13b_full_20261127_133421_443198.zip`).
- **Candidate B (Latest Full Run / Official Archive):** `phase13b_full_20261127_141045_379088` (started `2026-11-27T08:41:09.169942+00:00`, completed `08:42:59Z`; packaged in `RoadVision_Phase13B_Final_Evidence.zip` with verified `PACKAGE_MANIFEST.json` SHA-256 entries across all 49 files).

**Decision:** **`phase13b_full_20261127_141045_379088`** is adopted as the single canonical evidence source for the manuscript. It is complete across all six evaluation modules (`full_evaluation_exit_code: 0`), fully traceable, packaged in the official final evidence archive (`RoadVision_Phase13B_Final_Evidence.zip`), and represents the latest intended full evaluation run. Results from `133421_443198` are strictly excluded from the manuscript tables and plots so runtime measurements across separate executions are never pooled. Notably, `141045_379088` was **not** chosen for favorable metrics—its single-call region extraction speedup (`3.49x`, `2.407 ms`) and depth call reduction (`45.33%`, 82 calls) are slightly more conservative than `133421_443198` (`3.51x` at `1.719 ms`; `48.67%` at 77 calls), while yielding higher fresh-valid replay coverage (`37.28%` vs. `34.70%`) and lower simulated mean/P95 replay latencies (`52.08 / 89.64 ms` vs. `58.26 / 118.45 ms`).

---

## 2. Protocol, Code, and Environment Equivalence Check

| Attribute | `phase13b_full_20261127_133421_443198` | `phase13b_full_20261127_141045_379088` | Match? |
| :--- | :--- | :--- | :--- |
| Mode & Seed | `full`, `seed: 42`, `phase13_eval_v1` | `full`, `seed: 42`, `phase13_eval_v1` | Identical |
| OS & Python | Windows 11 (`10.0.26300-SP0`), `3.12.10` | Windows 11 (`10.0.26300-SP0`), `3.12.10` | Identical |
| DL Stack | PyTorch `2.6.0+cu124`, CUDA `12.4`, Ultralytics `8.4.211` | PyTorch `2.6.0+cu124`, CUDA `12.4`, Ultralytics `8.4.211` | Identical |
| GPU Hardware | NVIDIA GeForce RTX 2050 (`4 GB` VRAM) | NVIDIA GeForce RTX 2050 (`4 GB` VRAM) | Identical |
| `yolov8n_100e_sgd` SHA-256 | `ddd6a5be27ac21f3ef17ffe17fbac5ea901cf2a7f7706956c5e551a669490343` (`3,138,003` params) | Identical | Identical |
| `yolov8s_100e` SHA-256 | `038863b8542ceb8d9e4d3e9eb28612abed64ada940921f3db7c0b8742281309c` (`11,135,987` params) | Identical | Identical |
| `yolov8n_seg` SHA-256 | `73f525322681468322dd129589279b016eeeab1197879a8876e3071e8e0d6d6d` (`7,026,861` B) | Identical | Identical |
| Source Code Hashes (`_source.json`) | 12 audited `.py`/`.yaml` SHA-256 hashes | Exact same 12 SHA-256 hashes | Identical |
| Modules Completed | All 6 (`COMPLETED`, exit code `0`) | All 6 (`COMPLETED`, exit code `0`) | Identical |
| Frontend Lint / Build | Exit `0` / Exit `0` | Exit `0` / Exit `0` | Identical |
| Python Unit Tests | Exit `1` (`test_phase13b_corrections` import `TypeError`) | Exit `1` (`test_phase13b_corrections` import `TypeError`) | Identical |

---

## 3. Side-by-Side Comparison of Quantitative Outputs

### Invariant Across Both Runs
- **Dataset audit:** `1,294` train (`1,292` nonempty, `2,798` boxes), `153` val (`311` boxes), `153` test (`322` boxes), `35` external clip (`76` boxes); `0` SHA-256 duplicates; `328` dHash pairs `<= 6` (`15 <= 2`); `40` empty `0`-byte label files in `evaluation/ground_truth_labels/`.
- **Detector AP metrics:** `YOLOv8n` AP50 `0.3933 / 0.5002 / 0.2573`, AP50-95 `0.1256 / 0.1882 / 0.0767`, peak VRAM `92.21 MB`; `YOLOv8s` AP50 `0.3692 / 0.4662 / 0.3038`, AP50-95 `0.1294 / 0.1747 / 0.0844`, peak VRAM `352.98 MB`; fixed-threshold matcher `images_evaluated = 0`.
- **Geometry validity & RMSE:** `77.78%` legacy concordance (`0.0%` rej), `100.0%` OLS/RANSAC/Optimized concordance & rejection; RMSE `0.00063` (OLS), `0.000285` (RANSAC), `0.000396` (Optimized); outlier RMSE `0.001065` / `0.000029` / `0.000131`.
- **Depth valid coverage, Spearman & VRAM:** `12/42` (`28.57%`) MiDaS, `21/42` (`50.00%`) DAv2-266, `25/42` (`59.52%`) DAv2-336 FP16-AC (`0.9992` Spearman), `26/42` (`61.90%`) DAv2-336 FP32, `28/42` (`66.67%`) DAv2-392 and DAv2-518; P440 `N=15` IoU `0.5977` / Dice `0.6763`.
- **Quality & Negative Controls:** `784` obs (`408/164/177/35` deployed, `361/211/177/35` missing penalty, `249/323/177/35` conservative; `max_d_minus_c_index = 0.0`); `8/8` negative controls passed; `2` maintenance flags (`synthetic_gps_cross_trip_boost_blocked`, `report_matches_candidate_count`) `false`.

### Run-Specific Timing & Replay Differences (Updated in Manuscript to `141045_379088`)

| Benchmark | Metric | Prior PDF (`133421_443198`) | Canonical (`141045_379088`) |
| :--- | :--- | :---: | :---: |
| Detector | YOLOv8n latency / FPS | `13.48 ms` / `74.19` | `13.487 ms` / `74.14` |
| Detector | YOLOv8s latency / FPS | `18.948 ms` / `52.78` | `20.459 ms` / `48.88` |
| Geometry | Legacy mean / p95 (ms) | `0.381` / `0.521` | `0.500` / `0.849` |
| Geometry | OLS mean / p95 (ms) | `1.728` / `2.395` | `2.279` / `4.117` |
| Geometry | RANSAC mean / p95 (ms) | `6.029` / `7.548` | `8.397` / `14.025` |
| Geometry | Optimized mean / p95 (ms) | `1.719` / `2.370` | `2.407` / `4.433` |
| Geometry | Speedup D vs. C (mean / med) | `3.507x` (`3.51x`) | `3.489x` (`3.49x`) / `3.586x` |
| Depth | MiDaS 256 FP32 / FP16 mean (ms) | `19.455` / `20.147` | `26.946` / `20.661` |
| Depth | DAv2 266 / 336-16 / 336-32 / 392 / 518 mean (ms) | `25.588` / `48.446` / `60.354` / `69.002` / `146.791` | `25.642` / `47.954` / `60.181` / `68.457` / `147.015` |
| Cavity | `full_box` / `rect_trim_20` / `elliptical_core` mean (ms) | `8.549` / `9.253` / `10.549` | `5.146` / `4.668` / `8.102` |
| Scheduler | `A_always_on` mean / p95 / FPS$_{\text{sim}}$ | `93.97` / `113.52` / `10.64` | `83.52` / `94.46` / `11.97` |
| Scheduler | `B_candidate_gated` FPS$_{\text{sim}}$ | `11.01` | `12.42` |
| Scheduler | `C_fixed_interval` FPS$_{\text{sim}}$ | `23.64` | `27.13` |
| Scheduler | `D_track_aware` FPS$_{\text{sim}}$ | `14.76` | `17.06` |
| Scheduler | `E_budget_aware` calls / red. % | `77` / `48.67%` | `82` / `45.33%` |
| Scheduler | `E_budget_aware` fresh / cached / not-eval | `161` (`34.70%`) / `172` / `5` | `173` (`37.28%`) / `156` / `18` |
| Scheduler | `E_budget_aware` avail % / age (s) | `71.77%` / `0.0464` | `70.91%` / `0.0366` |
| Scheduler | `E_budget_aware` mean / p95 / FPS$_{\text{sim}}$ | `58.26` / `118.45` / `17.17` | `52.08` / `89.64` / `19.20` |
