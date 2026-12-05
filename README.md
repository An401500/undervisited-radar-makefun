# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/An401500/undervisited-radar-makefun/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/An401500/undervisited-radar-makefun/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster for the make.fun bounty
[u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
Each test case hands the program one snapshot of Roblox game records;
it answers with the games under 25,000 total visits it expects to pass
100,000 visits within the next 30 days, likeliest first, at most 10 ids.

## How it works

`main.py` (Python 3.13, standard library only) scores every eligible
game with a logistic regression fitted on the 12 public practice
snapshots (2,325 eligible games, 68 breakouts). Its features are built
to survive the snapshot's traps:

- **Robust trend, not last-day hype.** Level and growth come from
  medians — of the last four active days, of the recent three days,
  and of the two halves of the active window — so one injected spike
  on the final day cannot carry a game the way a last-day sort would.
- **Spike-cleaned projection.** Days above 3.5× the median of the
  remaining days are clipped, the cleaned daily growth is shrunk by a
  staying-power factor (favorites share and average session length),
  then compounded 30 days out and compared with the 100k line.
- **New launches are their own regime.** Games with at most five
  active days get an indicator plus interactions with favorites and
  level: a three-day-old breakout looks like a dud launch in visits
  alone and is separated from one mostly by staying power.
- **Within-snapshot percentiles** of level, growth and projection, so
  a game is judged against the week it sits in.
- **A platform-drift gate.** If the whole platform's daily visits
  (last 3 days vs first 3, every game included) drift under 1.09, the
  week is read as one where nothing breaks out and the answer is the
  empty list; in a hot week (drift ≥ 1.45) the listing threshold
  relaxes from 0.12 to 0.05.

Picks are ordered by model probability, ties broken by game id, and
the program is a pure function of the snapshot — no randomness, no
clock, no network — so two runs write identical bytes.

## Run it

The grader runs one case at a time: the snapshot is mounted at
`/input/<id>.in` and the answer is read back from `/output/<id>.out`.

```sh
python3 main.py            # reads /input/*.in, writes /output/*.out
```

Locally, point the two directories elsewhere with the environment
variables `RADAR_INPUT_DIR` and `RADAR_OUTPUT_DIR`. Each answer is a
JSON object `{"ranked": ["g123", ...]}` with at most 10 ids, each the
id of a game in the snapshot with fewer than 25,000 visits.

## Local scores

On the 13 public examples, scored with the kit's official checker:
the brief's example scores 1.000, the three no-breakout practice
weeks score 1.000 each (empty lists), the viral weeks 0.73–0.87, the
normal weeks 0.38–0.42 and the quiet weeks 0.15–0.64 — quiet weeks
stay the hardest, with two breakouts hidden among ~200 eligible games.
Leave-one-snapshot-out cross-validation over the 12 practice weeks
totals 7.34 / 12.

## Referral

Found this through the repository? Join make.fun with referral code
**e1ewnm5b**.

## License

MIT — see `LICENSE`.
