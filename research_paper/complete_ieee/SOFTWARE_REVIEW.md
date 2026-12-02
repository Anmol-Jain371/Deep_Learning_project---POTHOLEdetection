# Source-level verification accompanying the manuscript

Review date: 2 December 2026. This record describes the source inspected in the same project session. It is separate from the frozen Phase 13B model benchmark and does not repair or replace its results.

## Findings

1. **Exported track generation and history isolation:** `roadvision_v2/pipeline.py` uses `_frame_generation` for detections, while `TrackDepthCache` creates independent per-track generations. A mocked-detector reproduction with an actual cache and scheduler yielded cache generations `[1, 2]`, exported generations `[0, 0]`, and one merged two-observation history after a one-second gap. This is a metadata/history isolation defect; it does not show that the internal cache failed to reset numerical state.

2. **CPU half-precision path:** the DAv2 loader applies `.half()` for `fp16_weights` without guarding the CPU path. The adapter disables CUDA autocast on CPU and supplies FP32 input. A tiny convolutional stand-in using the actual adapter prediction path reproduced an input/weight dtype error and no returned map. This is a lightweight path reproduction, not a pretrained-model CPU speed or accuracy test.

3. **Fixed-operating-point evaluator paths:** `_resolve_split_image_paths('dataset_unified/data.yaml', split)` returned zero paths for both `val` and `test`, due to a duplicated relative dataset prefix. The canonical zero-count precision/recall block is excluded from paper results. Completed library AP integration is reported separately.

4. **Latency-feedback discrepancy:** the integrated pipeline updates scheduler latency only after depth execution using elapsed depth-call time. The canonical replay updates on every frame using total simulated frame cost. The paper does not present replay FPS as measured integrated application throughput or identical runtime policy behaviour.

5. **Regression discovery failure:** the review's complete discovery run had 197 successful tests and one additional module import error. `test_phase13b_corrections.py` invokes an existing Flask object as a factory; it also references an undefined `client`. Its intended tests remain unexecuted. A separate initial API failure under a long Windows sandbox temporary path passed when a shorter temporary directory was used. The shorter-path full run had zero assertion failures and the same one discovery error.

6. **Maintenance check contracts:** the archived report-count assertion reads `review_candidates`, but the report exposes `track_candidates`. The synthetic GPS fixture omits `has_gps`, for which the unavailable cross-trip component is `None`, while the assertion requires `0.0`. Neither false flag alone proves an operational synthetic-GPS priority boost or missing exported candidates.

7. **Long-track aggregation:** complete histories are retained, scanned for temporal statistics, and aggregated again for each observation. This creates a cumulative at-least-quadratic scanning concern for long persistent tracks. No new long-duration performance numbers are claimed.

## Verification scope

- Python: 197 tests passed; one additional discovery-error entry; no skips on the shorter-path run.
- Frontend production build: succeeded.
- Frontend lint: completed with warnings.
- Both selected detector checkpoint hashes matched the canonical environment record.
- Current split counts matched the frozen dataset audit.
- Forty independent evaluation label templates remained zero-byte files.
- No model training, full benchmark reruns, or application-code repairs were performed.

The portable source archive does not contain the full application or model weights. The optional reproduction helper requires the existing project checkout and its dependencies.
