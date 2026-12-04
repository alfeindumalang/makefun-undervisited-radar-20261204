#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits
within 30 days of the snapshot.

How it works
------------
Each eligible game (under 25,000 total visits) gets a breakout probability
from an ensemble of two small models fitted on the 12 public practice
snapshots (leave-one-case-out: 11 of 12 practice cases pass at bar 0.4):

1. A logistic regression on 16 snapshot features (recent level vs. the
   daily rate the game still needs, log-linear trend of daily visits,
   recent 7-day growth, favourite rate, session length, age, how much
   history it has, one-day-spike detectors, total visits, recent
   acceleration, and two week-level platform features).
2. A ridge regression that predicts the game's average daily visits over
   the next 30 days from the same features; its predicted coverage
   (predicted 30-day visits / visits still needed) is mapped to a
   probability with a fitted logistic calibration.

The final probability is 0.3 * logistic + 0.7 * gain-model. Games are
ranked by that probability, and the list length is chosen to maximise the
expected nDCG score (shorter lists on quiet weeks, up to 10 on viral
weeks). A week-level gate detects weeks where nothing is likely to break
out (platform median trend and share of rising games both weak) and
answers with an empty list, which is the only passing answer then.

Spike handling: a game carried by a single day's spike is discounted
through the spike ratios (last day vs. median of earlier days, max day
vs. median day) and through the median-of-last-3 level, which a lone
spike cannot inflate. Steady growers with a rising 14-day trend and
good favourite/session signals rank highest.

Standard library only, deterministic, no network, no randomness.
Reads the snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out when those directories exist (the grader's layout);
otherwise reads stdin and writes stdout.
"""

import json
import math
import os
import sys

# --- fitted constants (from the 12 public practice snapshots) ----------------
# Feature order:
#  0 log(last3/need)  1 log(last/need)  2 log(med7/need)  3 slope (shrunk)
#  4 slope7 (shrunk)  5 growth7  6 fav rate  7 session/20  8 log(age)
#  9 data-days/14  10 log(spike_last)  11 log(spike_max)  12 log(visits)
# 13 last3/med7  14 week median slope * 100  15 week fraction rising
LOGREG_W = [-0.23488, 1.466065, -0.060711, 1.501326, -0.294644, -0.282839,
            0.404486, 0.302605, -0.551577, 0.13517, 0.167666, -0.937173,
            0.419314, -0.109203, 0.381257, 0.414667]
LOGREG_B = -5.627501
FEAT_MU = [-3.50798, -3.349094, -3.992134, 0.015529, 0.01483, 0.857124,
           0.052467, 0.694935, 3.572775, 0.852258, 0.152166, 0.661079,
           8.059432, 40.060986, 0.467672, 0.632258]
FEAT_SD = [1.733531, 1.64493, 1.991047, 0.079106, 0.138454, 2.5104,
           0.029847, 0.387407, 1.581743, 0.287697, 0.66673, 0.746049,
           1.316321, 209.286168, 1.92788, 0.145566]
# Ridge weights for log(avg daily visits over the next 30 days); last entry
# is the intercept. Same feature standardisation as the logistic model.
GAIN_W = [0.003945, 1.425522, 0.047832, 0.802723, -0.183009, -0.185348,
          0.063419, 0.064972, -0.26417, 0.126612, -0.189613, -0.401848,
          0.022749, -0.028204, 0.106203, 0.003467, 4.607006]
CAL_A = 0.25
CAL_B = 2.0
BLEND_LOGREG = 0.3
BLEND_GAIN = 0.7
# Week gate: a week scores below this combined platform index only in the
# practice weeks where nothing broke out.
GATE_THRESHOLD = -0.6
TARGET_VISITS = 100000
MAX_PICKS = 10
ELIGIBLE_BELOW = 25000


def median(values):
    """Median like numpy's: average of the two middle values for even n."""
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return (vals[mid - 1] + vals[mid]) / 2.0


def log_slope(daily):
    """Slope of log(daily visits) against day index over nonzero days.

    Returns (slope, n_nonzero). A slope from fewer than 3 nonzero days
    is meaningless, so it returns 0.0 then.
    """
    xs = []
    ys = []
    for i, v in enumerate(daily):
        if v > 0:
            xs.append(float(i))
            ys.append(math.log(v))
    if len(xs) < 3:
        return 0.0, len(xs)
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0, len(xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den, len(xs)


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def game_features(game, week_med_slope, week_frac_rising):
    """The 16 features, in the exact order the fitted models expect."""
    dv = game.get("daily_visits") or []
    n = len(dv)
    tot = game.get("visits", 0) or 0
    nz = [v for v in dv if v > 0]
    nnz = len(nz)
    if n >= 3:
        last3 = float(sorted(dv[-3:])[1])
    elif n:
        last3 = float(dv[-1])
    else:
        last3 = 0.0
    last = float(dv[-1]) if n else 0.0
    med7 = median(dv[-7:]) if n >= 7 else median(dv)
    med_nz = median(nz) if nz else 0.0
    slope, _ = log_slope(dv)
    slope7, _ = log_slope(dv[-7:])
    shrink = min(nnz / 7.0, 1.0)
    if n >= 7:
        r7 = sum(dv[-7:]) / 7.0
    else:
        r7 = sum(dv) / max(n, 1)
    if n >= 14:
        p7 = sum(dv[-14:-7]) / 7.0
    elif n > 7:
        p7 = sum(dv[:-7]) / max(n - 7, 1)
    else:
        p7 = r7
    growth7 = (r7 - p7) / p7 if p7 > 0 else 0.0
    fav = game.get("favorites", 0) / tot if tot else 0.0
    sess = float(game.get("avg_session_min", 0) or 0)
    age = game.get("days_since_release", 1) or 1
    need = (TARGET_VISITS - tot) / 30.0
    prev_nz = [v for v in dv[:-1] if v > 0]
    pmed = median(prev_nz) if prev_nz else 0.0
    spike_last = (last / pmed) if pmed > 0 else 1.0
    spike_max = (max(dv) / med_nz) if med_nz > 0 else 1.0
    return [
        math.log(max(last3, 1.0) / max(need, 1.0)),
        math.log(max(last, 1.0) / max(need, 1.0)),
        math.log(max(med7, 1.0) / max(need, 1.0)),
        slope * shrink,
        slope7 * shrink,
        growth7,
        fav,
        sess / 20.0,
        math.log(max(age, 1)),
        nnz / 14.0,
        math.log(min(spike_last, 20.0)),
        math.log(min(spike_max, 20.0)),
        math.log(max(tot, 1)),
        last3 / max(med7, 1.0),
        week_med_slope * 100.0,
        week_frac_rising,
    ]


def week_features(games):
    """Platform-level signals: median log-slope and share of rising games
    over the eligible games. No-breakout weeks are slow on both."""
    elig = [g for g in games if (g.get("visits", 0) or 0) < ELIGIBLE_BELOW]
    if not elig:
        return 0.0, 0.0
    rising = 0
    for g in elig:
        dv = g.get("daily_visits") or []
        if sum(dv[-7:]) > sum(dv[:7]):
            rising += 1
    frac_rising = rising / len(elig)
    slopes = []
    for g in elig:
        s, nnz = log_slope(g.get("daily_visits") or [])
        if nnz >= 7:
            slopes.append(s)
    med_slope = median(slopes) if slopes else 0.0
    return med_slope, frac_rising


def breakout_probability(feats, need):
    """Ensemble probability that this game reaches 100,000 visits."""
    z = [(f - m) / s for f, m, s in zip(feats, FEAT_MU, FEAT_SD)]
    logit = LOGREG_B + sum(w * zi for w, zi in zip(LOGREG_W, z))
    p_logreg = sigmoid(logit)
    pred_log_gain = sum(w * zi for w, zi in zip(GAIN_W[:16], z)) + GAIN_W[16]
    cover = math.exp(pred_log_gain) / max(need, 1.0)
    p_gain = sigmoid(CAL_A + CAL_B * math.log(max(cover, 1e-6)))
    return BLEND_LOGREG * p_logreg + BLEND_GAIN * p_gain


def choose_list_length(probs):
    """List length (0..10) maximising expected nDCG under the probabilities.

    Expected numerator for k picks: sum of p_i * discount_i over the top k.
    Denominator: discounts summed to max(k, expected breakout count).
    The empty list's expected score is the probability that nothing breaks
    out at all, prod(1 - p_i) under the independence approximation --
    not a hard cutoff on the expected count, which would overstate the
    empty list on snapshots with one or two middling candidates.
    """
    disc = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
    est_nb = sum(probs)
    best_k = 0
    best_exp = 1.0
    for p in probs:
        best_exp *= (1.0 - p)
    for k in range(1, MAX_PICKS + 1):
        num = sum(p * d for p, d in zip(probs[:k], disc[:k]))
        m = max(k, min(int(round(est_nb)), MAX_PICKS))
        den = sum(disc[:m])
        exp = num / den if den > 0 else 0.0
        if exp > best_exp:
            best_exp = exp
            best_k = k
    return best_k


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    elig = [g for g in games if (g.get("visits", 0) or 0) < ELIGIBLE_BELOW]
    if not elig:
        return []
    med_slope, frac_rising = week_features(games)
    if 100.0 * med_slope + frac_rising < GATE_THRESHOLD:
        return []
    scored = []
    for g in elig:
        tot = g.get("visits", 0) or 0
        need = (TARGET_VISITS - tot) / 30.0
        feats = game_features(g, med_slope, frac_rising)
        scored.append((breakout_probability(feats, need), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    probs = [p for p, _ in scored]
    k = choose_list_length(probs)
    return [gid for _, gid in scored[:k]]


def main():
    in_path = None
    out_path = None
    try:
        names = sorted(os.listdir("/input"))
    except OSError:
        names = []
    if names:
        in_path = os.path.join("/input", names[0])
        stem = names[0]
        if stem.endswith(".in"):
            stem = stem[:-3]
        out_path = os.path.join("/output", stem + ".out")
    if in_path is not None:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
    else:
        snapshot = json.load(sys.stdin)
    ranked = rank_snapshot(snapshot)
    text = json.dumps({"ranked": ranked})
    if out_path is not None:
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    else:
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
