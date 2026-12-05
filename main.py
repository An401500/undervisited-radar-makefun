#!/usr/bin/env python3
"""Undervisited Radar — rank the next Roblox breakout.

For each test case the program reads a snapshot of game records from
/input/<id>.in and writes a ranked shortlist of game ids to
/output/<id>.out: the eligible games (total visits under 25,000) it
expects to pass 100,000 visits within the 30 days after the snapshot,
likeliest first, at most 10 of them.

The model is a logistic regression over robust trend features, fitted
on the 12 public practice snapshots (2,325 eligible games, 68
breakouts).  Its weights are the constants below; the program itself
is a pure function of the snapshot: no randomness, no clock, no
network, standard library only.

Signals it leans on:
  * robust level and growth — medians of recent days and of the two
    halves of the active window, so a single spike day cannot carry
    the estimate the way a last-day sort would;
  * spike-cleaned projection — days above 3.5x the median of the
    other days are clipped before growth is compounded 30 days out,
    shrunk by a staying-power factor built from the favorites share
    and the average session length;
  * new-launch handling — games with at most 5 active days get their
    own indicator plus interactions, because a 3-day-old breakout is
    told apart from a dud launch mostly by favorites and sessions;
  * within-snapshot percentiles of level, growth and projection;
  * a platform-drift gate: when the whole platform's daily visits
    (last 3 days vs first 3, all games) drift under 1.09 the week is
    read as one where nothing breaks out, and the answer is empty.
"""

import bisect
import json
import math
import os
import sys

ELIGIBLE_UNDER = 25000
MAX_PICKS = 10
DRIFT_EMPTY_BELOW = 1.09   # platform drift under this -> empty list
DRIFT_HOT_FROM = 1.45      # platform drift from this -> looser gate
PICK_THRESHOLD = 0.12      # model probability needed to list a game
PICK_THRESHOLD_HOT = 0.05  # ... in a hot (viral) week

# Logistic-regression weights fitted on the practice snapshots.
INTERCEPT = -9.849681
WEIGHTS = {
    "level_log": 0.333263,
    "growth_log": 1.517828,
    "half_log": 1.358820,
    "peak_pos": 1.324191,
    "mono": 0.770379,
    "spike_log": -1.402030,
    "fav": 7.786286,
    "sess": 0.001209,
    "quality": 1.884631,
    "proj_log": 0.122204,
    "is_new": -0.263863,
    "new_x_fav": 4.708670,
    "new_x_level": -0.002392,
    "log_visits": 0.209085,
    "log_days": -0.104614,
    "recent_share": 0.114258,
    "pct_level": 2.893515,
    "pct_growth": -2.905900,
    "pct_proj": -1.136561,
}
FEATURE_ORDER = [
    "level_log", "growth_log", "half_log", "peak_pos", "mono",
    "spike_log", "fav", "sess", "quality", "proj_log", "is_new",
    "new_x_fav", "new_x_level", "log_visits", "log_days",
    "recent_share", "pct_level", "pct_growth", "pct_proj",
]


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    mid = n // 2
    return float(xs[mid]) if n % 2 else 0.5 * (xs[mid - 1] + xs[mid])


def active_days(game):
    """The daily counts since release: the trailing window the game
    has existed for (leading zeros are pre-release days)."""
    daily = game["daily_visits"]
    n = min(len(daily), max(int(game["days_since_release"]), 1))
    return daily[len(daily) - n:]


def game_features(game):
    act = active_days(game)
    n = len(act)
    visits = game["visits"]
    fav = game["favorites"] / max(visits, 1)
    sess = float(game["avg_session_min"])

    level = median(act[-4:]) if n else 0.0
    half = max(n // 2, 1)
    med_first = median(act[:half]) if n >= 2 else float(act[0])
    med_second = median(act[n - half:]) if n >= 2 else float(act[0])
    half_log = math.log((med_second + 1.0) / (med_first + 1.0))
    growth_log = math.log((median(act[-3:]) + 1.0) / (median(act[:3]) + 1.0))
    peak_pos = act.index(max(act)) / max(n - 1, 1) if n > 1 else 1.0
    if n > 1:
        mono = sum(1 for i in range(n - 1) if act[i + 1] >= act[i]) / (n - 1)
    else:
        mono = 0.5
    spike_log = math.log(max(act) / max(median(act), 1.0))

    # Spike-cleaned projection: clip any day that towers over the
    # median of the remaining days, read the cleaned growth per day,
    # shrink it by staying power, compound it 30 days out.
    cleaned = []
    for i, x in enumerate(act):
        others = act[:i] + act[i + 1:]
        cap = 3.5 * median(others) if others else float(x)
        cleaned.append(min(float(x), cap))
    ch = max(len(cleaned) // 2, 1)
    c_first = median(cleaned[:ch]) if len(cleaned) >= 2 else cleaned[0]
    c_second = median(cleaned[len(cleaned) - ch:]) if len(cleaned) >= 2 else cleaned[0]
    span = max(len(cleaned) - ch, 1)
    daily_growth = ((c_second + 1.0) / (c_first + 1.0)) ** (1.0 / span)
    quality = min(1.0, 0.5 * (fav / 0.08) + 0.5 * (sess / 12.0))
    quality = max(quality, 0.15)
    growth_eff = 1.0 + (daily_growth - 1.0) * quality
    base = median(cleaned[-3:])
    if growth_eff > 1.0001:
        added = base * (growth_eff ** 30 - 1.0) / (growth_eff - 1.0)
    else:
        added = base * 30.0
    proj_log = math.log(max(visits + added, 1.0) / 100000.0)

    is_new = 1.0 if n <= 5 else 0.0
    level_log = math.log1p(level)
    return {
        "level_log": level_log,
        "growth_log": growth_log,
        "half_log": half_log,
        "peak_pos": peak_pos,
        "mono": mono,
        "spike_log": spike_log,
        "fav": fav,
        "sess": sess,
        "quality": quality,
        "proj_log": proj_log,
        "is_new": is_new,
        "new_x_fav": is_new * fav,
        "new_x_level": is_new * level_log,
        "log_visits": math.log1p(visits),
        "log_days": math.log(max(int(game["days_since_release"]), 1)),
        "recent_share": sum(act[-3:]) / max(sum(act), 1),
    }


def add_percentiles(rows):
    """rows: list of (id, features).  Adds each game's percentile of
    level, growth and projection among the snapshot's eligible games."""
    for key, out in (("level_log", "pct_level"),
                     ("growth_log", "pct_growth"),
                     ("proj_log", "pct_proj")):
        vals = sorted(f[key] for _, f in rows)
        m = len(vals)
        for _, f in rows:
            f[out] = bisect.bisect_right(vals, f[key]) / m if m else 0.5


def platform_drift(games):
    """Whole-platform daily visits, last 3 days vs first 3 days,
    counting every game (the week's kind shows in this drift)."""
    width = max((len(g["daily_visits"]) for g in games), default=0)
    if width == 0:
        return 1.0
    totals = [0.0] * width
    for g in games:
        for i, x in enumerate(g["daily_visits"]):
            totals[i] += x
    return sum(totals[-3:]) / max(sum(totals[:3]), 1.0)


def probability(feats):
    z = INTERCEPT
    for name in FEATURE_ORDER:
        z += WEIGHTS[name] * feats[name]
    z = max(min(z, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift < DRIFT_EMPTY_BELOW:
        return []
    rows = []
    for g in games:
        if g["visits"] < ELIGIBLE_UNDER:
            rows.append((g["id"], game_features(g)))
    add_percentiles(rows)
    threshold = PICK_THRESHOLD_HOT if drift >= DRIFT_HOT_FROM else PICK_THRESHOLD
    scored = [(probability(f), gid) for gid, f in rows]
    scored = [s for s in scored if s[0] >= threshold]
    scored.sort(key=lambda s: (-s[0], s[1]))
    return [gid for _, gid in scored[:MAX_PICKS]]


def run_case(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank_snapshot(snapshot)
    except Exception:
        picks = []
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")


def main():
    in_dir = os.environ.get("RADAR_INPUT_DIR", "/input")
    out_dir = os.environ.get("RADAR_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if name.endswith(".in"):
            run_case(os.path.join(in_dir, name),
                     os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
