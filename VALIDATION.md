# Validation — Vibration Trend Classification and Onset Estimation

Entry: `main.py` (stdlib-only Python 3.13, deterministic, O(n log n)).
Validated 2026-11-29 with `python3 tests/run_dev.py` and
`python3 tests/run_synth.py` from the work directory
(`tests/` is a local harness, not part of the entry).

## Dev examples: 8/8

| case | predicted | reference | onset delta (days) |
|------|-----------|-----------|--------------------|
| dev-1 | sustained_rise @ 42.092 | sustained_rise @ 42.0869 | +0.005 |
| dev-2 | no_change | no_change | — |
| dev-3 | insufficient_data | insufficient_data | — |
| dev-4 | step_stable @ 74.080 | step_stable @ 74.088 | −0.008 |
| dev-5 | no_change | no_change | — |
| dev-6 | step_stable @ 50.186 | step_stable @ 50.9925 | −0.807 |
| dev-7 | spike_recovery @ 38.553 | spike_recovery @ 38.9931 | −0.440 |
| dev-8 | no_change | no_change | — |

## Synthetic suite: 32/33

33 generated cases (rises, steps, spikes, flats, rule A/B/C edge cases,
floor gaps, restarts, glitches, heavy tails). 32 pass; the single failure
is `s07_rise_small`: a 0.2-log slow rise that stays below every
classification threshold — classified `insufficient_data` instead of
`sustained_rise @ 40.0`. Lowering the departure/onset thresholds to catch
it would break dev-4 (a 0.26-log step), s12, dev-2 and s23, so it is left
as a known limitation.

## Timing

A generated 30,000-reading series (90 days, step at day 45) classifies
correctly (`step_stable @ 44.998`) in **0.13 s** wall time, far inside the
1.2 s per-case limit. The 41 dev + synthetic cases together take ~0.5 s.

## Determinism

Two full runs over the dev set and over the 30,000-reading case produce
byte-identical `.out` files.

## Known limitations

- Very small slow rises (~0.2 log, s07 family) are missed.
- Onset for a step across a long sampling gap is placed by interpolating
  the threshold crossing between the bracketing readings, so it lands
  near the start of the gap (s13: predicted 24.34 vs true 45.0, inside
  the bracketing window but not within ±4 days absolute).
- A slow linear rise's threshold crossing lags the true onset by ~4.5
  days, leaving a thin margin on s01 (predicted 44.52 vs window cap 44.6).
