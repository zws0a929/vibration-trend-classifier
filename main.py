"""Vibration trend classification and onset estimation.

Reads one JSON line per case from $MAKEFUN_INPUT_DIR/<id>.in with keys
"timestamps" (strictly increasing elapsed days) and "values" (positive
amplitudes), and writes one JSON line per case to
$MAKEFUN_OUTPUT_DIR/<id>.out with keys "label" and "onset_time".

Labels
------
sustained_rise   baseline keeps rising through the end of the series
step_stable      baseline moves to a persistent higher plateau
spike_recovery   a genuine multi-reading elevation that peaks and then
                 recovers (fully or mostly) toward the earlier baseline
no_change        baseline essentially unchanged; temporary effects alone
                 never count as a change
insufficient_data
                 rules A / B / C (see classify_series)

Method (all work is done in log(value) space, because the changes are
multiplicative and the noise is roughly multiplicative too):

1.  Floor split.  Inactive periods log near-zero "floor" readings while
    the machine is off.  The floor cluster is separated from the active
    cluster by a large gap in sorted log-values.  A split is accepted
    only when the gap is wide (>= 1.5 in log, about 4.5x) AND the two
    cluster medians are far apart (>= 8x).  The double condition matters:
    a genuine step of up to ~4x (the largest seen in the dev examples)
    must never be mistaken for a floor, while every dev floor sits at
    least 10x below its active level.  Readings below the split are
    inactive and are excluded from the active set used for rules A/B
    and for all trend work.
2.  Rules A and B on the active set (glitches included, as the rules
    require): fewer than 15 active readings, or an active span under
    14 days, means insufficient_data regardless of shape.
3.  Glitch removal.  An isolated reading far above (or below) BOTH of
    its neighbouring groups is a sensor glitch and is dropped from the
    trend fit.  Requiring both sides to agree protects genuine
    transitions: the first reading of a step is high only against its
    left neighbours, not its right ones.  Glitches stay in the active
    set for rules A/B and for timestamps.
4.  Block levels.  The cleaned active readings are grouped into
    consecutive blocks of ~8 readings and each block is summarised by
    its 85th percentile in log space.  The high quantile (rather than
    the median) tracks the machine's operating level when readings
    alternate between two recurring operating levels, and it is
    unaffected by a minority of floor-like or low readings inside a
    block.  Blocks are count-based, never time-based, so long sampling
    gaps and bursts of dense sampling cannot fake a change.
5.  Departure.  A baseline level L0 is taken as a low quantile of the
    first few block levels (robust to a restart transient inflating
    the very first block).  The departure is the first block whose
    level exceeds L0 by 0.15 in log (~16%) with at least one of the
    next few blocks also elevated, so a brief transient cannot
    trigger it.
6.  Onset.  The baseline is re-estimated from the blocks just before
    the departure, then the first elevated reading is the first one
    above that baseline by 0.10 in log whose following three readings
    also sit above it (median).  The median-of-three guard rejects
    single noisy readings.  Onset is when the level crossed that
    threshold, estimated by linear interpolation between the
    bracketing readings' values: for a step the first reading sits
    far above the threshold, so the crossing is placed just after the
    previous reading, while a reading barely above the threshold
    puts it just before that reading.  The interpolated onset may
    fall inside a sampling gap, as the brief allows.
7.  Confirmation gates.  A departure is only a change if at least 6
    readings strictly before onset span at least 10 days and at least
    7 readings at or after onset span at least 14 days.  A tail-only
    departure with 2-5 elevated readings and a tail span under 7 days
    is rule C: insufficient_data.  Unconfirmed tail departures in
    general are insufficient_data; a mid-series bump that never
    confirms is no_change.
8.  Shape.  From the post-departure block levels: a peak far above
    both the pre level and the end level, with the end level mostly
    recovered toward the pre level, is a spike; an end level still
    clearly above the pre level is a step or a rise, split by whether
    the level is still climbing in the last half of the post-onset
    span (slope test) or has climbed further since the early
    post-onset level (two-stage rises).

Everything is deterministic, O(n log n), and uses only the standard
library.  No file outside the input directory is read, nothing is
written except the .out files, and /output is never deleted.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Tunable thresholds.  Each one is justified against the dev examples in the
# comments where it is used; see also tests/VALIDATION.md.
# ---------------------------------------------------------------------------

MIN_ACTIVE_READINGS = 15      # rule A
MIN_ACTIVE_SPAN_DAYS = 14.0   # rule B
MIN_PRE_ONSET_READINGS = 6    # confirmed-change gate
MIN_PRE_ONSET_SPAN_DAYS = 10.0
MIN_POST_ONSET_READINGS = 7   # confirmed-change gate
MIN_POST_ONSET_SPAN_DAYS = 14.0
RULE_C_MAX_TAIL_READINGS = 5  # rule C: 2-5 elevated tail readings
RULE_C_MIN_TAIL_READINGS = 2
RULE_C_MAX_TAIL_SPAN_DAYS = 7.0

FLOOR_GAP_LOG = 1.5           # min log-gap for a floor split (~4.5x)
FLOOR_MEDIAN_RATIO_LOG = 2.08  # min log distance of cluster medians (~8x)
FLOOR_MIN_ABOVE_FRACTION = 0.15  # readings that must sit above the gap

GLITCH_LOG = 0.9              # a reading this far (log) from both
                              # neighbouring medians is an isolated glitch

BLOCK_SIZE = 8                # readings per level block
BLOCK_QUANTILE = 0.85         # high quantile used as a block's level
BASELINE_QUANTILE = 0.25      # low quantile of early blocks -> L0
DEPARTURE_LOG = 0.15          # block level above L0 counts as departed
PERSIST_LOG = 0.10            # a following block this far above L0
                              # confirms the departure persists
ONSET_LOG = 0.10              # reading above refined baseline by this
                              # much counts as elevated
WEAK_DEPARTURE_LOG = 0.18     # peak must exceed baseline by this much
                              # or the departure is just noise
SPIKE_MIN_PEAK_LOG = 0.30      # spike peak must clear baseline by this
SPIKE_MIN_DROP_LOG = 0.25     # spike peak must exceed end level by this
SPIKE_MIN_RECOVERY = 0.5      # fraction of (peak - pre) recovered
SPIKE_MAX_END_ABOVE_PRE = 0.45  # recovered level must sit within this
                              # of the pre level (log)
SPIKE_CORE_MIN_COUNT = 2      # a spike's core elevation (readings above
SPIKE_CORE_MIN_SPAN_DAYS = 1.5  # the halfway level) must hold at least
                              # this many readings over this many days,
                              # which is what separates a genuine
                              # multi-day spike from a brief restart
                              # transient that merely looks spiky
FLAT_CLUSTER_SPREAD_LOG = 0.25  # the early blocks after the first count
                              # as a flat cluster (a candidate baseline)
                              # when their spread is at most this much;
                              # a genuine early rise climbs far more
                              # than this over the same blocks
RISE_EARLY_POST_LOG = 0.20    # end level above early-post level -> rise
RISE_REF_LOG = 0.15           # end level above the level a quarter of
                              # the way through the post-onset span
                              # -> rise (catches slowing rises whose
                              # late creep is too small for the slope
                              # test alone)
RISE_SLOPE_LOG = 0.10         # slope * span over last half -> rise


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def median(xs):
    """Median of a non-empty sequence of floats."""
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def quantile(xs, q):
    """Linearly interpolated q-quantile (0 <= q <= 1) of a sequence."""
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _valid_pair(timestamps, values):
    """Keep only (t, v) pairs that are finite with v > 0, in time order.

    The spec guarantees valid input; this is only a safety net so a
    single bad element can never crash the entry.
    """
    pairs = []
    for t, v in zip(timestamps, values):
        try:
            tf = float(t)
            vf = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(tf) and math.isfinite(vf) and vf > 0.0:
            pairs.append((tf, vf))
    pairs.sort(key=lambda p: p[0])
    return pairs


# ---------------------------------------------------------------------------
# Floor / inactive separation
# ---------------------------------------------------------------------------

def floor_threshold(values):
    """Return the value separating floor readings from active ones.

    Finds the widest gap between consecutive sorted log-values, subject
    to at least two readings below the gap and at least 15% of readings
    above it, then requires the gap to be wide (>= 1.5 log) and the two
    cluster medians to be far apart (>= 2.08 log, about 8x).  Returns
    None when no such split exists, meaning every reading is active.

    The median-ratio condition is what keeps a genuine step from being
    mistaken for a floor: dev steps are at most ~4x, while every dev
    floor sits at least 10x below its active level.
    """
    n = len(values)
    if n < 4:
        return None
    logs = sorted(math.log(v) for v in values)
    min_above = max(3, int(FLOOR_MIN_ABOVE_FRACTION * n))
    best_gap = 0.0
    best_i = -1
    for i in range(n - 1):
        if i + 1 < 2:
            continue
        if n - i - 1 < min_above:
            continue
        gap = logs[i + 1] - logs[i]
        if gap > best_gap:
            best_gap = gap
            best_i = i
    if best_i < 0 or best_gap < FLOOR_GAP_LOG:
        return None
    lower = logs[:best_i + 1]
    upper = logs[best_i + 1:]
    if median(upper) - median(lower) < FLOOR_MEDIAN_RATIO_LOG:
        return None
    # Geometric mean of the two values bracketing the gap.
    return math.exp(0.5 * (logs[best_i] + logs[best_i + 1]))


# ---------------------------------------------------------------------------
# Glitch removal
# ---------------------------------------------------------------------------

def find_glitches(log_values):
    """Indices of isolated high sensor glitches in a log-value series.

    A reading is a glitch when it sits far (GLITCH_LOG in log space)
    above the highest neighbour on BOTH sides of it, using up to three
    neighbours per side.  Comparing against the highest neighbour on
    each side (rather than the neighbour median) is what keeps this
    safe for series that alternate between two recurring operating
    levels: a high-level reading usually has a high neighbour on at
    least one side, so it is never mistaken for a spike, while a lone
    glitch towers over every neighbour on both sides.  It also
    protects genuine transitions: the first reading of a step agrees
    with the high readings that follow it, and the last reading of a
    spike agrees with the high readings that precede it.  Near the ends
    of the series only the available side is used.

    Only high glitches are removed.  A lone low reading is harmless
    if kept: it cannot fake an upward departure, it cannot move a
    block's high quantile, and the low readings of a two-level series
    are a genuine operating level, not glitches -- dropping them
    would corrupt the block structure.
    """
    n = len(log_values)
    drop = set()
    for i in range(n):
        left = log_values[max(0, i - 3):i]
        right = log_values[i + 1:i + 4]
        y = log_values[i]
        if left and right:
            if (y - max(left) > GLITCH_LOG
                    and y - max(right) > GLITCH_LOG):
                drop.add(i)
        elif left:
            if y - max(left) > GLITCH_LOG:
                drop.add(i)
        elif right:
            if y - max(right) > GLITCH_LOG:
                drop.add(i)
    return drop


# ---------------------------------------------------------------------------
# Block levels
# ---------------------------------------------------------------------------

def block_levels(times, log_values):
    """Summarise consecutive blocks of readings by a high quantile.

    Returns (levels, start_times, block_size).  Blocks hold BLOCK_SIZE
    readings (fewer when the series is short, so that at least four
    blocks exist).  The 85th percentile of a block's log-values tracks
    the machine's operating level even when readings alternate between
    two recurring operating levels or a block holds a few low readings;
    a median would swing with the mix of levels inside the block.
    """
    n = len(times)
    if n >= 32:
        size = BLOCK_SIZE
    else:
        size = max(4, n // 4)
    levels = []
    starts = []
    for j in range(0, n, size):
        chunk = log_values[j:j + size]
        levels.append(quantile(chunk, BLOCK_QUANTILE))
        starts.append(times[j])
    return levels, starts, size


def baseline_level(levels):
    """Baseline log-level from the first few block levels.

    Three situations have to be told apart, and a single quantile
    cannot do it:

    * An early change: the first block (or two) sits at the old level
      and every later early block sits much higher, a sustained jump
      in time order.  Then the baseline is the first block's level
      (one pre-change block) or a low quantile of the first five (two
      pre-change blocks).  The jump must be moderate (< 2 log, about
      7x): a far larger jump from the first block is a floor-like
      start that the floor split should have removed, not a step.
    * Outlier low blocks: the early levels jump around, e.g. a
      two-level series whose first blocks sometimes read the low
      level.  Then a low quantile would take the low level as the
      baseline and every later high block would look like a departure,
      so the median is used instead.
    * Normal: the early levels are tight, and the low quantile and
      the median agree; the low quantile is used because it also
      dilutes a restart transient inflating the first block.

    Returns the baseline level.
    """
    early = levels[:min(5, len(levels))]
    if not early:
        return float("nan")
    if len(early) == 1:
        return early[0]
    low_q = quantile(early, BASELINE_QUANTILE)
    med = median(early)
    # Early change at the first block: everything after it is much
    # higher, by a step-like (not floor-like) amount.
    if all(x - early[0] > DEPARTURE_LOG and x - early[0] < 2.0
           for x in early[1:]):
        return early[0]
    # Early change at the second or third block: the later early
    # blocks are all much higher than the first two.
    if len(early) >= 4 and all(
            x - early[0] > DEPARTURE_LOG for x in early[2:]):
        return low_q
    # Outlier low blocks: the median sits far above the low quantile.
    if med - low_q > 0.3:
        return med
    return low_q


# ---------------------------------------------------------------------------
# Departure detection
# ---------------------------------------------------------------------------

def _flat_cluster_baseline(levels):
    """Alternative baseline when the first block may be a low outlier.

    Returns the median of the early blocks after the first, or None.

    The "early change at the first block" pattern in baseline_level()
    (every later early block well above the first) is ambiguous: it
    also arises when the first block merely reads low.  That happens
    for a series alternating between two operating levels: a block's
    85th percentile depends on how many high-level readings happened
    to fall in it, so one block can sit well below the true operating
    level while its neighbours sit at it (dev-7: the first block's
    level is -1.71 while blocks 1-5 sit at about -1.3, and the real
    change is a spike at block 6).  The two cases are told apart by
    what the later early blocks do: a genuine early change keeps
    climbing (a rise) or is the only change in the series (a step),
    while a low-outlier first block is followed by a flat cluster
    that is itself departed from later.  So this returns a baseline
    only when the later early blocks form a flat cluster; the caller
    then looks for a departure from that cluster level, and falls
    back to the first block's level when no such departure exists.
    """
    early = levels[:min(5, len(levels))]
    if len(early) < 3:
        return None
    # Same pattern as baseline_level()'s first-block branch.
    if not all(x - early[0] > DEPARTURE_LOG and x - early[0] < 2.0
               for x in early[1:]):
        return None
    cluster = early[1:]
    if max(cluster) - min(cluster) > FLAT_CLUSTER_SPREAD_LOG:
        # The later early blocks keep climbing: the first block is a
        # genuine pre-change level, not an outlier.
        return None
    return median(cluster)


def _first_departure(levels, l0, start):
    """First block at or after `start` departing from l0, or None.

    A block counts as departed when it exceeds the baseline by
    DEPARTURE_LOG.  Persistence is required in the usual case: at
    least one of the next three blocks must also sit above the
    baseline, which rejects a brief transient.  Two exceptions stand
    on their own: a strong jump (>= 0.30 log, about 35%) in a single
    block, which is how a short spike presents, and a departure in
    the last block, which rule C and the confirmation gates judge.
    A block that is neither persistent nor strong is a transient and
    the search continues past it.
    """
    nblocks = len(levels)
    for k in range(max(start, 0), nblocks):
        if levels[k] <= l0 + DEPARTURE_LOG:
            continue
        following = levels[k + 1:min(nblocks, k + 4)]
        if not following:
            return k
        if any(x > l0 + PERSIST_LOG for x in following):
            return k
        if levels[k] - l0 >= 0.30:
            # A strong single-block elevation: a short spike.  The
            # shape classifier and its core-span guard decide whether
            # it is a spike or merely a transient.
            return k
        # Otherwise this block was a brief transient: keep looking.
    return None


def find_departure(levels, start=2):
    """Find the first block at or after `start` that departs.

    The baseline normally comes from baseline_level().  When the
    first block may instead be a low outlier (see
    _flat_cluster_baseline), a departure from the flat cluster of
    later early blocks is tried first: that is the real change when
    the first block only read low, while a genuine early step has no
    departure from its own post-change level and so falls back to
    the first block's level.  The caller classifies each candidate
    and resumes the search past a candidate that turns out to be a
    transient, so a transient can never hide a later genuine change.
    Returns (block_index, L0) or (None, L0) when nothing departs.
    """
    nblocks = len(levels)
    if nblocks < 3:
        return None, float("nan")
    l0 = baseline_level(levels)
    alt = _flat_cluster_baseline(levels)
    if alt is not None:
        dep_alt = _first_departure(levels, alt, max(start, 2))
        if dep_alt is not None:
            return dep_alt, alt
    dep = _first_departure(levels, l0, start)
    return dep, l0


def refined_baseline(levels, dep, l0):
    """Re-estimate the baseline from the blocks just before departure.

    Uses the pre-departure blocks that still sit at baseline (at most
    L0 + PERSIST_LOG), so a block already climbing into the departure
    cannot inflate it.  When those blocks themselves trend, the median
    would sit part-way up the climb: if they rise by more than 0.2 log
    from first to last, the earliest block is the least risen and is
    used; if they fall by more than 0.2 (a decaying transient), the
    latest is the most settled.  Otherwise the median is used.  Falls
    back to L0 when no pre-departure block sits at baseline.
    """
    pre = [levels[j] for j in range(max(0, dep - 3), dep)
           if levels[j] <= l0 + PERSIST_LOG]
    if not pre:
        return l0
    if len(pre) >= 2 and pre[-1] - pre[0] > 0.2:
        return pre[0]
    if len(pre) >= 2 and pre[0] - pre[-1] > 0.2:
        return pre[-1]
    return median(pre)


def find_first_elevated(times, log_values, start_idx, threshold):
    """First reading that is elevated and stays elevated.

    Scans forward from start_idx for the first index j with
    log_value[j] > threshold whose next reading is also above
    threshold and whose following readings (up to five, within seven
    days) have a median above threshold as well.  The two guards
    reject single noisy readings that happen to poke above the line:
    a lone high reading is followed by a return to baseline, while a
    genuine departure is followed by more elevated readings.  The
    seven-day window keeps short spikes detectable across a sampling
    gap, where the readings after the spike are days away and back at
    baseline.  Returns None when no such reading exists.
    """
    n = len(times)
    for j in range(start_idx, n - 1):
        if log_values[j] <= threshold:
            continue
        if log_values[j + 1] <= threshold:
            continue
        following = []
        for k in range(j + 1, min(n, j + 6)):
            if times[k] - times[j] <= 7.0:
                following.append(log_values[k])
        if not following:
            # A long sampling gap right after this reading: the next
            # reading is the only evidence available, and the
            # two-consecutive-elevated check above already guards it.
            following = [log_values[j + 1]]
        if median(following) > threshold:
            return j
    return None


# ---------------------------------------------------------------------------
# Confirmation gates and rule C
# ---------------------------------------------------------------------------

def tail_rule_c(active_times, onset, first_elevated_idx, clean_times,
                clean_logs, base_log):
    """True when rule C applies: a tail-only departure too small to judge.

    Counts the elevated active readings at/after the first elevated one
    (glitches already removed from the cleaned series) and measures the
    tail span from the onset midpoint to the last active timestamp,
    which comes from the full active set including glitches, as the
    rule requires.  Applies only for 2-5 elevated tail readings with a
    tail span under 7 days.
    """
    elevated = 0
    for j in range(first_elevated_idx, len(clean_logs)):
        if clean_logs[j] > base_log + ONSET_LOG:
            elevated += 1
    if elevated < RULE_C_MIN_TAIL_READINGS:
        return False
    if elevated > RULE_C_MAX_TAIL_READINGS:
        return False
    tail_span = active_times[-1] - onset
    return tail_span < RULE_C_MAX_TAIL_SPAN_DAYS




# ---------------------------------------------------------------------------
# Shape classification
# ---------------------------------------------------------------------------

def classify_shape(post_levels, post_starts, onset, end_time, pre_log,
                   clean_times=None, clean_logs=None):
    """Decide spike_recovery / sustained_rise / step_stable / no_change.

    post_levels are the block levels from the departing block onward.
    A weak departure (peak barely above the pre level) is noise, not a
    change.  A spike peaks far above the pre level and then falls back
    so that the end level has recovered at least half the way toward
    the pre level, the level after the peak stays recovered, and the
    core of the elevation -- readings above the halfway level between
    pre and peak -- holds at least two readings over at least a day
    and a half, which is what separates a genuine multi-day spike
    from a brief restart transient that merely looks spiky.  A
    remaining departure is a rise when the level is still climbing --
    it ends clearly above its early post-onset level, or above the
    level a quarter of the way through the post-onset span (two-stage
    and slowing rises), or its slope over the last half of the
    post-onset span is still positive -- and a step otherwise.
    """
    if not post_levels:
        return "no_change"
    peak = max(post_levels)
    peak_i = post_levels.index(peak)
    after_peak = post_levels[peak_i + 1:]
    if after_peak:
        # The recovered level is measured after the peak, never from
        # the peak block itself: with only two post blocks, the median
        # of the last two would average the spike into its own end.
        end_level = (median(after_peak[-2:])
                     if len(after_peak) >= 2 else after_peak[-1])
    else:
        end_level = (median(post_levels[-2:])
                     if len(post_levels) >= 2 else post_levels[-1])
    if peak - pre_log < WEAK_DEPARTURE_LOG:
        return "no_change"

    # Spike: peak high, end mostly recovered, recovery sustained, and
    # the core elevation genuinely multi-day.
    if peak - pre_log >= SPIKE_MIN_PEAK_LOG and peak - end_level >= SPIKE_MIN_DROP_LOG:
        recovered = (peak - end_level) / (peak - pre_log)
        after_med = median(after_peak) if after_peak else end_level
        core_ok = True
        if clean_times is not None and clean_logs is not None:
            core_thr = pre_log + 0.5 * (peak - pre_log)
            half_end = onset + 0.5 * (end_time - onset)
            core = [t for t, y in zip(clean_times, clean_logs)
                    if onset <= t <= half_end and y > core_thr]
            core_ok = (len(core) >= SPIKE_CORE_MIN_COUNT
                       and core[-1] - core[0] >= SPIKE_CORE_MIN_SPAN_DAYS)
        if (recovered >= SPIKE_MIN_RECOVERY
                and after_med - pre_log <= SPIKE_MAX_END_ABOVE_PRE
                and core_ok):
            return "spike_recovery"

    if end_level - pre_log < WEAK_DEPARTURE_LOG:
        # Rose and then fell all the way back without meeting the spike
        # shape (too small a peak, or too little recovery): a transient
        # bump, not a change.
        return "no_change"

    # Rise or step.
    rising = False
    if len(post_levels) >= 4:
        early_post = median(post_levels[1:3])
        if end_level - early_post >= RISE_EARLY_POST_LOG:
            rising = True
    # Level over the first half of the post-onset span: a rise that
    # has slowed still ends above where it was shortly after the
    # transition, while a step is already flat by then.  The median
    # over the first half (rather than a single block) keeps one
    # low-mix block in a two-level series from faking a rise.
    half_t = onset + 0.5 * (end_time - onset)
    first_half = [lv for t, lv in zip(post_starts, post_levels)
                  if t < half_t]
    if first_half and end_level - median(first_half) >= RISE_REF_LOG:
        rising = True
    xs = [t for t, lv in zip(post_starts, post_levels) if t >= half_t]
    ys = [lv for t, lv in zip(post_starts, post_levels) if t >= half_t]
    if len(xs) >= 2:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        var = sum((x - mx) ** 2 for x in xs)
        if var > 0:
            slope = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                     / var)
            if slope * (xs[-1] - xs[0]) >= RISE_SLOPE_LOG:
                rising = True
    return "sustained_rise" if rising else "step_stable"


# ---------------------------------------------------------------------------
# Full classification of one series
# ---------------------------------------------------------------------------

def classify_series(timestamps, values):
    """Return (label, onset_time) for one input series.

    onset_time is a float within the input time range for a change and
    None otherwise.  The pipeline is: floor split, rules A/B, glitch
    removal, block levels, then a loop over departure candidates.  A
    candidate that classifies as a change is returned; a candidate
    that turns out to be a transient or a weak bump is skipped and
    the search resumes past it, so a temporary effect can never hide
    a later genuine change; a candidate that fails the confirmation
    gates at the tail of the series is insufficient_data.
    """
    pairs = _valid_pair(timestamps, values)
    if len(pairs) < 4:
        return "insufficient_data", None
    times = [p[0] for p in pairs]
    vals = [p[1] for p in pairs]
    logs = [math.log(v) for v in vals]

    # --- floor split: define the active set -------------------------------
    thr = floor_threshold(vals)
    active = [(t, v, y) for t, v, y in zip(times, vals, logs)
              if thr is None or v > thr]
    if len(active) < MIN_ACTIVE_READINGS:
        return "insufficient_data", None
    active_times = [a[0] for a in active]
    if active_times[-1] - active_times[0] < MIN_ACTIVE_SPAN_DAYS:
        return "insufficient_data", None

    # --- glitch removal (trend fit only) ----------------------------------
    active_logs = [a[2] for a in active]
    drop = find_glitches(active_logs)
    clean = [a for i, a in enumerate(active) if i not in drop]
    if len(clean) < 10:
        # The series is mostly glitches: nothing judgeable remains.
        return "insufficient_data", None
    clean_times = [a[0] for a in clean]
    clean_logs = [a[2] for a in clean]

    # --- block levels ------------------------------------------------------
    levels, starts, block_size = block_levels(clean_times, clean_logs)

    # --- loop over departure candidates ------------------------------------
    search_from = 2
    while True:
        dep, l0 = find_departure(levels, search_from)
        if dep is None:
            return "no_change", None
        pre_log = refined_baseline(levels, dep, l0)

        # Onset: first sustained elevated reading.
        scan_from = max(0, (dep - 1) * block_size)
        threshold = pre_log + ONSET_LOG
        first = find_first_elevated(clean_times, clean_logs, scan_from,
                                    threshold)
        if first is None or first == 0:
            # No sustained elevation after this block: skip past it.
            search_from = dep + 1
            if search_from >= len(levels):
                return "no_change", None
            continue
        # Onset: when the level crossed the threshold, estimated by
        # linear interpolation between the two bracketing readings'
        # values (see the module docstring, step 6).  The fraction is
        # clamped to [0, 1]: the previous reading can itself sit above
        # the threshold when it failed the sustained-elevation guards,
        # in which case the crossing is placed at that reading.
        y_prev = clean_logs[first - 1]
        y_first = clean_logs[first]
        if y_first > y_prev:
            frac = (threshold - y_prev) / (y_first - y_prev)
            frac = min(max(frac, 0.0), 1.0)
        else:
            frac = 0.5
        onset = clean_times[first - 1] + frac * (
            clean_times[first] - clean_times[first - 1])
        if not (times[0] <= onset <= times[-1]):
            onset = min(max(onset, times[0]), times[-1])

        # Rule C: tail-only departure with 2-5 elevated readings.
        if tail_rule_c(active_times, onset, first, clean_times,
                       clean_logs, pre_log):
            return "insufficient_data", None

        # Confirmation gates.
        before = [t for t in active_times if t < onset]
        after = [t for t in active_times if t >= onset]
        pre_ok = (len(before) >= MIN_PRE_ONSET_READINGS
                  and before[-1] - before[0] >= MIN_PRE_ONSET_SPAN_DAYS)
        if not pre_ok:
            # Too little series before this onset to establish a
            # baseline; a later departure may have enough.
            search_from = dep + 1
            if search_from >= len(levels):
                return "insufficient_data", None
            continue
        post_ok = (len(after) >= MIN_POST_ONSET_READINGS
                   and after[-1] - after[0] >= MIN_POST_ONSET_SPAN_DAYS)
        if not post_ok:
            # A departure at the very end that cannot be confirmed.
            return "insufficient_data", None

        # Shape.
        post_levels = levels[dep:]
        post_starts = starts[dep:]
        label = classify_shape(post_levels, post_starts, onset,
                               clean_times[-1], pre_log,
                               clean_times, clean_logs)
        if label != "no_change":
            return label, onset
        # A transient bump or a weak departure: resume the search past
        # the elevated region so a later genuine change is still found.
        resume = None
        for j in range(dep + 1, len(levels)):
            if levels[j] <= l0 + PERSIST_LOG:
                resume = j
                break
        search_from = resume if resume is not None else dep + 1
        if search_from >= len(levels):
            return "no_change", None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def process_file(in_path, out_path):
    """Classify one .in file and write its .out file.

    The output is written with open() to the fixed output filename;
    the output directory is created if needed and never deleted.
    Any failure to read or parse the input still produces a valid
    output line (insufficient_data) rather than crashing the entry.
    """
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            line = fh.readline()
        data = json.loads(line)
        label, onset = classify_series(data.get("timestamps", []),
                                       data.get("values", []))
    except Exception:
        label, onset = "insufficient_data", None
    result = {"label": label, "onset_time": onset}
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(result) + "\n")
    return result


def main(argv=None):
    """Process every .in file in the input directory.

    The grader mounts a single case, but processing the whole
    directory also works for local validation runs.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(argv) >= 2:
        input_dir, output_dir = argv[0], argv[1]
    elif len(argv) == 1:
        input_dir = argv[0]
    names = []
    try:
        names = sorted(os.listdir(input_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(os.path.join(input_dir, name),
                     os.path.join(output_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
