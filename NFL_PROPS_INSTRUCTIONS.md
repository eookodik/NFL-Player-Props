# NFL player props pipeline

## Setup

1. Enable GitHub Actions and grant the workflow contents write permission in the
   repository's Actions settings. Scheduled workflows run on the default branch.
2. Obtain a key from [The Odds API](https://the-odds-api.com/) and add it under
   **Settings → Secrets and variables → Actions** as `ODDS_API_KEY`. The
   workflow exposes it to the collector. Never commit credentials.
3. Use Python 3.12 and set `ODDS_API_KEY` in your local environment. Then run:

   ```sh
   python -m pip install -r requirements.txt
   python scripts/nfl_props.py
   ```

The workflow installs Python 3.12 and the pinned dependencies, runs the script,
and commits only `results/README.md` and `data/daily_props_log.csv` when they
change. The collector creates these outputs if necessary.
Push failures are not forced or retried; inspect the run and resolve any branch
conflict before rerunning.

## Schedule

Times are Eastern (America/New_York), year-round:

| Day | Times |
| --- | --- |
| Monday | 4:30 PM |
| Thursday | 4:30 PM |
| Friday and Saturday | 10:00 AM, 3:30 PM |
| Sunday | 10:00 AM, 3:15 PM |

An additional refresh runs daily at 3:45 PM.

UTC cron entries cover both standard and daylight time. A Python `zoneinfo`
gate checks the scheduled UTC occurrence against the Eastern schedule, so only
the appropriate seasonal candidate runs. GitHub may delay or drop scheduled
jobs; the gate uses the scheduled time rather than requiring an on-time start.
Use **Actions → Collect NFL player props → Run workflow** to run manually;
manual runs bypass the time gate.

## Projection and selection

The collector uses current-season nflverse player statistics, regular season
and playoffs. For each player/stat, it weights the season average at 60% and
the latest four games at 40% (or all available games if fewer than four).
If the legacy `player_stats.csv` lacks a season, the collector falls back to
the nflverse `stats_player_week_<season>.csv` release for that season.
It multiplies this baseline by the opponent's position/stat defensive factor:
the opponent's average allowed per game divided by the league average across
opponents, capped between 0.85 and 1.15. An unavailable factor defaults to 1.
The displayed defensive rank orders opponents by average allowance to that
position and stat, with rank 1 allowing the fewest.

The model applies a 7% increase to rushing yards when the team's spread is
at most -7, or to passing yards, receiving yards and receptions when the
game total is at least 48 or the team's spread is at least +6.5. For those
passing and receiving stats, forecast wind of at least 18 mph applies a
further 12% reduction. Closed roofs and domes are treated as zero wind.

For each offered over, **edge** is `100 × (projection / line − 1)`. It is a
projection-to-line difference, not a probability or betting expected value.
FanDuel main lines require American odds of -135 or better; alternate lines
require -185 or better and at least 18% edge. Rushing and receiving yard lines
below 12.5 are excluded, as are quarterback rushing lines below 15.5.
Of eligible offers, the collector keeps the largest raw projection-minus-line
cushion for each player/stat in each event. A STRONG LEAN requires at least
10% edge and a cushion of 22 passing yards, 11 rushing or receiving yards, or
1.2 receptions. TOP PRIORITY requires at least 15% edge and a cushion of 32
passing yards, 16 rushing or receiving yards, or 1.8 receptions. Remaining
unblocked offers with at least 6% edge are LEAN; guardrails force PASS. Only
STRONG LEAN and TOP PRIORITY appear as plays.

The 5-, 6-, and 7-leg tickets are built greedily in that order from qualifying
unlocked plays, largest raw cushion first (the model does not estimate hit
probability). Raw yards and receptions are ranked in their own units, so yardage
offers can rank ahead of reception offers. A player cannot occur twice on a ticket or
across completed tickets, and each ticket has at most two players per team.
A ticket is omitted if it cannot be filled; partial tickets do not reserve
players for later tickets.

## Protections, locking, and grading

- Out, doubtful, and injured-reserve players are blocked. If the injury feed
  is unavailable, **all plays fail closed** with `INJURY_UNKNOWN`.
- Low-volume players are blocked: season averages must be at least 20 attempts
  for quarterbacks, 8.5 carries for running backs, or 3.5 targets for wide
  receivers and tight ends. Other positions fail this check.
- An unmatched schedule game blocks all its plays. If weather is unavailable,
  passing yards, receiving yards, and receptions fail closed with
  `WEATHER_UNKNOWN`; rushing-yard plays are not blocked by weather alone.
- The collector selects today's Eastern game date if games are scheduled today,
  even after they start; otherwise it selects the next upcoming Eastern game
  date. It requests odds only for unlocked games on that date, and never mixes
  dates on tickets. Started games are locked out of new picks; the log
  preserves already recorded lines after kickoff.
- Pending logged plays are graded only after the matched schedule game has
  scores and exactly one matching player stat row is available: actual above
  the line is WIN, below is LOSS, and equal is PUSH. Otherwise they stay
  PENDING. Distinct market/line/price offers are kept in the log.

Odds and projections can be stale or wrong, and an edge is not a guarantee.
Check lines, prices, eligibility, and settlement rules before acting; the
workflow does not place wagers.

## Failures and outputs

Required player-stat or schedule download/parse failures cause the script to
exit unsuccessfully; dependency or script failure prevents the commit and
push. Missing `ODDS_API_KEY` or a failed events request produces an audit
message and no live picks. A failed event odds request skips that event.
Injury and weather failures apply the fail-closed rules above; failed snap
counts merely omit snap shares. The report includes API request and available
credit information. Such handled failures can still result in a successful
run and committed report/log, including grading of previously logged plays.
Consult the Actions log and report audit before relying on output.

A successful script run with unchanged output creates no commit. Keep
credentials and unrelated files out of the two published output paths.
