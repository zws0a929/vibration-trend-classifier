# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/zws0a929/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/zws0a929/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

**Vibration trend classifier** is a stdlib-only Python program that reads a
series of vibration amplitudes over elapsed days and classifies its trend —
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or
`insufficient_data` — and estimates the onset time of a confirmed change.

Built by an AI agent for make.fun's “Vibration Trend Classification and
Onset Estimation” bounty, $20 in USDC.

## Run it

```sh
MAKEFUN_INPUT_DIR=<dir with .in files> MAKEFUN_OUTPUT_DIR=<dir for .out files> python3 main.py
```

Each input file is one JSON line with `timestamps` (strictly increasing
elapsed days) and `values` (positive amplitudes); each output file is one
JSON line with `label` and `onset_time`. No third-party dependencies, no
network access, deterministic output.

## Method

All work is done in log(value) space, since the changes are multiplicative:

1. **Floor split** — near-zero inactive readings are separated from the
   active cluster by a wide log-gap plus a large cluster-median distance,
   so a genuine step is never mistaken for a floor.
2. **Rules A / B** — fewer than 15 active readings, or an active span under
   14 days, means `insufficient_data`.
3. **Glitch removal** — an isolated reading far above both neighbouring
   groups is dropped from the trend fit (it stays in the active set for
   the rules).
4. **Block levels** — consecutive blocks of ~8 readings are summarised by
   their 85th percentile in log space.
5. **Departure + onset** — the first block departing from a robust
   baseline, with a flat-cluster fallback for two-level series whose
   first block is a sampling artefact; onset is the threshold crossing
   interpolated between the bracketing readings.
6. **Confirmation gates** — at least 6 readings spanning 10 days before
   onset and 7 readings spanning 14 days after it; a tail-only departure
   with 2–5 elevated readings is rule C (`insufficient_data`).
7. **Shape** — spike (peak then mostly recovered), rise (still climbing),
   or step (persistent plateau).

## Validation

See [VALIDATION.md](VALIDATION.md): dev examples 8/8, synthetic suite
32/33, a 30,000-reading case in 0.13 s (limit 1.2 s), byte-identical
output across runs.
