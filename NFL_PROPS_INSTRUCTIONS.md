# NFL player props pipeline

## Setup

1. Enable GitHub Actions and grant the workflow contents write permission in the
   repository's Actions settings. Scheduled workflows run on the default branch.
2. Obtain a key from [The Odds API](https://the-odds-api.com/) and add it under
   **Settings → Secrets and variables → Actions** as `ODDS_API_KEY`. The
   workflow exposes it to the collector. Never commit credentials.
3. Configure the optional `GH_PAT` Actions secret with a token that has
   contents write access to `eookodik/Cross-Sport-Parlay-Builder` to enable
   cross-repository dispatch.
4. Use Python 3.12 and set `ODDS_API_KEY` in your local environment. Then run:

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

The collector runs every day of the week at 10:13 AM, 1:43 PM and 6:13 PM
Eastern (America/New_York), year-round.

UTC cron entries cover both standard and daylight time. A Python `zoneinfo`
gate checks the scheduled UTC occurrence against the Eastern schedule, so only
the appropriate seasonal candidate runs. GitHub may delay or drop scheduled
jobs; the gate uses the scheduled time rather than requiring an on-time start.
Use **Actions → Collect NFL player props → Run workflow** to run manually;
manual runs bypass the time gate.

After a successful collection and publication, including when output is
unchanged, the workflow sends a `model-updated` repository dispatch to
Cross-Sport-Parlay-Builder. It uses `GH_PAT` if configured, otherwise the
repository's `GITHUB_TOKEN`. The default token generally cannot access another
repository; failure without `GH_PAT` produces a warning, while a failed
dispatch with `GH_PAT` fails the workflow.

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
position and stat, with rank 1 allowing the fewest. Primary players receive
an additional 3% on rushing yards, receiving yards and receptions against a
rank of 17 or higher; missing ranks receive no such adjustment.

Primary roles are inferred from current-season average team volume: the top two
WRs and top TE by targets and the top RB by carries. In a game with a total of
at least 47.5, or an explicit `total_signal` of `Over`, their rushing-yard
projection rises 7%; passing yards, receiving yards and receptions rise 7%
for all players. The same 7% increases apply to rushing yards for a team
favored by at least 7, or to passing/receiving stats for an underdog of at
least 6.5. These increases do not stack. A total of 41 or less overrides these
boosts and reduces all projections by 7%.

A scheduled quarterback is compared with the team's season attempts leader;
an identified backup reduces that team's projections by 7%. If no quarterback
is specified but the attempts leader is out, doubtful or on injured reserve,
the same penalty applies. Unknown quarterback status is recorded as `UNKNOWN`
and does not imply a starter or a backup. Future schedule quarterback data may
be unavailable. Forecast wind of at least 18 mph reduces passing yards,
receiving yards and receptions by 12%. Closed roofs and domes are zero wind.
These adjustments multiply the position/stat defense factor described above,
which already boosts weaker defenses with above-average allowances. The
collector has no points market or independent source of Over signals; an
explicit signal is used only if supplied in the schedule game data.

For each offered over, **edge** is `100 × (projection / line − 1)`. It is a
projection-to-line difference, not a probability or betting expected value.
FanDuel main lines require American odds of -135 or better; alternate lines
require -185 or better and at least 18% edge. Rushing and receiving yard lines
below 12.5 are excluded, as are quarterback rushing lines below 15.5.
For each offered line, the hit estimate shifts historical game results by the
difference between the matchup projection and the historical mean, then
computes `(games above line + 2) / (games played + 4)`. This smoothing limits
small-sample certainty; pushes are not wins. It is an uncalibrated historical
estimate, not a guarantee or betting expected value. A STRONG LEAN requires at least
10% edge and a cushion of 22 passing yards, 11 rushing or receiving yards, or
1.2 receptions. TOP PRIORITY requires at least 15% edge and a cushion of 32
passing yards, 16 rushing or receiving yards, or 1.8 receptions. Both also
require an estimated hit probability of at least 62%. Receiving and rushing
lines of 99.5 or greater (100+ yard milestones) cannot be top plays. Remaining
unblocked offers with at least 6% edge are LEAN; guardrails force PASS. Only
STRONG LEAN and TOP PRIORITY appear as plays. For each player/stat, qualifying
offers take precedence over other offers; standard overs and primary-player
receiving/rushing alternates of at least 49.5 are preferred, followed by hit
estimate and raw cushion.

The 5-, 6-, and 7-leg tickets are built greedily in that order from qualifying
unlocked plays using the same preference, probability and cushion ordering.
Raw cushions are compared across different units only as a tiebreaker. A player cannot occur twice on a ticket or
across completed tickets, and each ticket has at most two players per team.
A ticket is omitted if it cannot be filled; partial tickets do not reserve
players for later tickets.

### Week 15 tightening

- Primary targets only: WR, TE and RB plays must be the team's WR1, TE1 or RB1
  (`NON_PRIMARY_ROLE` otherwise), and across all tickets each team contributes
  at most 2 pass-catchers (WR/TE, or RB receiving props).
- WR receiving-yard lines of 69.5 or more are blocked (`RECEIVING_LINE_CAP`);
  lines above 49.5 require a confirmed `STARTER` quarterback and a game total
  of at least 44.5 (`QB_TOTAL_GATE`).
- Tight end receiving-yard lines of 39.5 or more require a top-2 target rank
  and at least 22% of the team's season targets (`TE_TARGET_SHARE`).
- RB rushing-yard overs require at least 55% of the team's carries over its
  last 3 games (`LOW_CARRY_SHARE`).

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
