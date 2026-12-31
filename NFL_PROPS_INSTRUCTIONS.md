# NFL player props pipeline

## Setup and schedule

Use Python 3.12 and install `requirements.txt`. Set `ODDS_API_KEY` locally or
as a GitHub Actions secret, then run `python scripts/nfl_props.py`. The workflow
runs at 10:13 AM, 1:43 PM and 6:13 PM Eastern, writes the report and log, and
pushes changes. It optionally uses the `GH_PAT` secret to dispatch a
`model-updated` event to Cross-Sport-Parlay-Builder.

## Sources and selection

FanDuel offers come from The Odds API. The collector requests main lines for
passing attempts, passing yards, rushing yards, receiving yards, receptions and
anytime touchdowns, plus alternate yardage markets. It discovers alternate
reception and passing-attempt markets for each event and requests them only
when FanDuel lists them. Failed discovery is reported and those optional
markets are omitted. It retains
only offers priced from -220 to +250. The API returns complete markets, so
prices outside that range can be received but are discarded before scoring,
logging or display. The API does not expose a server-side price filter.
Report tables and parlay tickets also require a projection above the line;
anytime TDs additionally require a positive probability edge. This is applied
before choosing each player's best line.

The collector uses current-season nflverse weekly player game logs, schedule
and play-by-play, plus ESPN injury reports and Open-Meteo wind forecasts.
Play-by-play supplies team neutral pass rate (first three quarters, score
within seven) and player share of identifiable red-zone rushing attempts and
targets. Missing play-by-play is reported and those signals are omitted,
not manufactured. L5 and season target shares and opponent defensive rank
come from the game logs. No fixed 75% reception hit rate is assumed.

Projections weight the season mean 60% and last four games 40%, then adjust
for opponent allowance, game total, spread, quarterback status and wind.
Passing yards receive an additional 7% discount when the absolute spread
exceeds 7.5. The hit estimate is a smoothed, matchup-adjusted historical
estimate, not a calibrated win probability or guarantee. Anytime TD estimates
use observed TD production, carries, targets and opponent TD allowance.

The composite score weights hit estimate 40%, probability edge 30%, usage and
matchup 15%, and price 15%. Probability edge in percentage points maps to
`clamp(50 + 2 * edge, 0, 100)`; usage maps to `clamp(50 + delta, 0, 100)`,
and price maps to `100 * (1 - implied probability)`. The usage delta adds
observed deviations from 15% for average L5/season target share and red-zone
share, 55% for neutral pass rate, and the midpoint defensive rank; missing
signals contribute nothing and are identified in the reason. These baselines
and weights are model assumptions, not observed statistics.

Scores of 75+, 65–74.99, 58–64.99 and below 58 map to TOP PRIORITY, STRONG
LEAN, LEAN and PASS, respectively. No individual warning forces a PASS.
Injury, matchup and weather warnings remain visible and should be checked
before betting; an unknown injury feed does not mean the player is healthy.
Started games, unmatched players, unavailable required stats and invalid
offers cannot be scored and are excluded.

Before scoring any market, WRs and TEs must have at least three games with
their current team and either a 12% target share in those games or a 55%
season offensive snap share. RBs need a 35% season offensive snap share or
eight carries plus receptions per game. QBs need 15 pass attempts per game.
Rates use current-season logs for the current team; missing inputs cannot
satisfy a floor. If snaps are unavailable, the alternative volume floor must
be met. These checks also apply to anytime TDs and parlay legs.

The three individual tables use composite-score bands of 75+, 65–under 75,
and 58–under 65. They sort by kickoff Eastern, then score descending. Each
player has at most one displayed line per stat market, selected by highest
composite score across main and alternate offers; tickets use the same
selection. Edge in the individual tables is the projection-to-line percentage;
score uses probability edge instead. Cells use short formats (`12/31 8:16p`,
`M. Andrews (BAL)`, `O 24.5 Rec Yds`, `TOP`/`STRONG`/`LEAN`). Reason is at
most 14 characters: the larger target or red-zone share (pass rate if neither)
and defense rank, with warnings (`OUT`, `LOCK`, `INJ?`, `WIND`, `WX?`, `GM?`)
replacing usage. Cells use `<sub>` text and may wrap on narrow screens. Phone
widths are still narrower than an 11-column table and can scroll.

## Logging and failures

The collector uses today's Eastern game date if games are scheduled today;
otherwise it uses the next upcoming game date. It logs distinct market,
line and price offers and grades them after a completed game has a matching
player stat row. Started games are never updated with new odds.

Required player stats or schedule failures stop the run. Missing credentials
or failed odds requests produce an audit message and no affected live picks.
Unavailable snap counts, play-by-play, injury or weather data are reported or
marked unknown. Check the report audit and current sportsbook lines before
acting. The workflow does not place wagers.
