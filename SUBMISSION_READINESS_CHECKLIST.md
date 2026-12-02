# Submission Readiness Checklist

**Manuscript:** *RoadVision AI: Budget-Aware Monocular Pothole Assessment Using Robust Surface Estimation and Validity-Aware Temporal Inference*
**Canonical Evidence Run:** `phase13b_full_20261127_141045_379088`
**Package Target:** `RoadVision_IEEE_Manuscript_Final.zip`

---

## Pre-Submission Technical Checks (Completed)

- [x] **Canonical run consistency:** Single run (`phase13b_full_20261127_141045_379088`) used across Abstract, Text, Tables IV–VIII, Figs. 3–6, Conclusion, and `MANUSCRIPT_CLAIM_TRACEABILITY.csv`.
- [x] **No pooled runs or legacy myths:** Excluded earlier `133421_443198` timings and rejected legacy unverified claims (`84.7% mAP50`, centimetre depth, volume kg/L).
- [x] **Algorithm & Figure numbering:** Independent `Algorithm 1` float (`algorithm` + `algorithmic`), zero `Fig. 3` / `Algorithm 3` collisions, clean sequential `Fig. 1`–`Fig. 6` and `TABLE I`–`TABLE VIII` labels.
- [x] **Precision mode fidelity:** Explicit separation of experimental `fp16_autocast`, experimental `fp32`, and deployed `balanced` `fp16_weights` in Table VI and prose.
- [x] **Mathematical code alignment:** `T_t = empty` shortcut (`NO_CANDIDATES`), `starvation_due` semantics, `C_{k*} >= 6` early-stop guard, `plane_degenerate` fallback, truncated absolute-residual tie-breaker, `c_x=(w-1)/2, c_y=(h-1)/2`, and quality `None`/coverage/cache constraints accurately formalized.
- [x] **Vector graphics & layout:** Vector PDFs (`Fig. 1`–`Fig. 6`), non-overlapping connectors in `Fig. 1` and labels in `Fig. 2`/`Fig. 4`, 0 Overfull `\hbox` overflows, 11 balanced IEEE two-column pages inspected page by page.
- [x] **Bibliography verification:** All 24 entries `[1]`–`[24]` verified against real publication metadata; Ref `[22]` DOI underscore (`_1`), Ref `[24]` CVF URL underscores, and Ref `[5]` DOI (`10.1109/TCYB.2021.3060461`) fixed and resolved cleanly through `bibtex` (`IEEEtran.bst`).
- [x] **Scientific restraint & limitations:** Frozen-repo bugs (`detection_evaluation.py` zero images, `test_phase13b_corrections.py` `TypeError`, 2 failed maintenance checks), `328` `dHash <= 6` pairs, non-metric relative outputs, heuristic quality index, and simulated replay scope explicitly disclosed.
- [x] **Clean LaTeX build:** Compiled cleanly with `pdflatex` + `bibtex` + `2x pdflatex` (0 errors, 0 undefined citations/references).
- [x] **Constraints honored:** Zero application code edits, zero model retraining, zero Phase 13B re-runs, zero evidence archive modifications.

---

## Remaining User Actions Prior to Venue Submission

- [ ] **Author Metadata:** Replace `\author{Author names and affiliations to be confirmed}` in `RoadVision_IEEE_Research_Paper_Final.tex` with actual author names, affiliations, ORCIDs, and contact emails (or format per double-blind conference instructions).
- [ ] **Venue Page Limit Check:** If submitting to an 8-page or 10-page strict conference track (current manuscript spans 11 pages in `IEEEtran` journal format with full vector diagrams and 24 detailed references), tighten vertical float spacing or convert `[journal]` to `[conference]` / trim minor prose if required by the target CFP.
- [ ] **Repository Release Hygiene (Optional Post-Freeze Work):** If releasing the accompanying project repository publicly alongside the paper, resolve the three disclosed software defects in a dedicated engineering release, confirm licensing/redistribution rights for trained weights/RDD2022 imagery, and fill `evaluation/ground_truth_labels/` with independent manually annotated test labels.
