import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pandas as pd

from scripts import nfl_props as props


NOW = datetime(2026, 11, 1, 16, tzinfo=timezone.utc)


def history(position="QB"):
    return pd.DataFrame([
        {"player_id": "p1", "player_display_name": "Test Player", "position": position,
         "recent_team": "PHI", "season": 2026, "season_type": "REG", "week": week,
         "opponent_team": "DAL", "passing_yards": 200, "rushing_yards": 100,
         "receiving_yards": 100, "receptions": 5, "attempts": 30, "targets": 5, "carries": 10}
        for week in range(1, 5)
    ])


def event(hours=1):
    return {"id": "event", "home_team": "Philadelphia Eagles", "away_team": "Dallas Cowboys",
            "commence_time": (NOW + timedelta(hours=hours)).isoformat()}


def game():
    return pd.Series({"season": 2026, "week": 5, "home_team": "PHI", "away_team": "DAL",
                      "spread_line": 7, "total_line": 48, "home_score": None,
                      "away_score": None, "roof": "outdoors", "location": "Home"})


def offer(market, line, price=-110):
    return {"key": market, "outcomes": [{"name": "Over", "description": "Test Player",
                                          "point": line, "price": price}]}


class ProjectionTests(unittest.TestCase):
    def test_season_does_not_roll_over_during_the_offseason(self):
        self.assertEqual(props.season_for(datetime(2026, 8, 31)), 2025)
        self.assertEqual(props.season_for(datetime(2026, 9, 1)), 2026)

    def test_projection_spread_total_and_wind(self):
        data = history()
        factors = {("QB", "DAL", "rushing_yards"): 1.15}
        self.assertAlmostEqual(props.projection(data, "rushing_yards", "DAL", game(), "PHI", 0, factors), 123.05)
        self.assertAlmostEqual(props.projection(data, "passing_yards", "DAL", game(), "PHI", 18, {}), 188.32)
        away = game().copy()
        away["spread_line"] = 6.5
        away["total_line"] = 40
        self.assertAlmostEqual(props.projection(data, "passing_yards", "DAL", away, "DAL", 0, {}), 214)

    def test_volume_and_tier_boundaries(self):
        self.assertTrue(props.volume_ok(history("RB")))
        low = history("WR")
        low["targets"] = 3.49
        self.assertFalse(props.volume_ok(low))
        for edge, expected in [(5.99, "PASS"), (6, "LEAN"), (10, "STRONG LEAN"), (15, "TOP PRIORITY")]:
            self.assertEqual(props.tier(edge, []), expected)
        self.assertEqual(props.tier(30, ["INJURY_OUT"]), "PASS")

    def test_defense_rank_and_capped_allowance(self):
        data = pd.concat([history().assign(opponent_team="DAL", passing_yards=100),
                          history().assign(opponent_team="NYG", passing_yards=300)])
        factors = props.defense_factors(data)
        self.assertEqual(factors[("QB", "DAL", "passing_yards", "rank")], 1)
        self.assertEqual(factors[("QB", "NYG", "passing_yards", "rank")], 2)
        self.assertEqual(factors[("QB", "DAL", "passing_yards")], .85)
        self.assertEqual(factors[("QB", "NYG", "passing_yards")], 1.15)

    def test_main_alternate_and_guardrails(self):
        odds = {"bookmakers": [{"key": "fanduel", "markets": [
            offer("player_pass_yds", 190, -135),
            offer("player_pass_yds_alternate", 150, -185),
            offer("player_pass_yds_alternate", 100, -190),
            offer("player_pass_yds_alternate", 195, -110),
        ]}]}
        rows = props.evaluate_event(event(), odds, history(), {}, game(), set(), 0, {}, NOW)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["line"], 150)
        self.assertEqual(rows[0]["tier"], "TOP PRIORITY")
        for injured, wind, at, flag in [(None, 0, NOW, "INJURY_UNKNOWN"),
                                        ({"testplayer"}, 0, NOW, "INJURY_OUT"),
                                        (set(), None, NOW, "WEATHER_UNKNOWN"),
                                        (set(), 0, NOW + timedelta(hours=2), "GAME_LOCK")]:
            row = props.evaluate_event(event(), odds, history(), {}, game(), injured, wind, {}, at)[0]
            self.assertEqual(row["tier"], "PASS")
            self.assertIn(flag, row["guardrails"])

    def test_postseason_history_uses_latest_team(self):
        data = history().assign(recent_team="DAL", week=18)
        postseason = history().iloc[:1].assign(recent_team="PHI", season_type="POST", week=1)
        odds = {"bookmakers": [{"key": "fanduel", "markets": [offer("player_pass_yds", 150)]}]}
        rows = props.evaluate_event(event(), odds, pd.concat([data, postseason]), {}, game(), set(), 0, {}, NOW)
        self.assertEqual(rows[0]["team"], "PHI")

    @patch.object(props, "get")
    def test_open_retractable_roof_uses_forecast(self, get):
        get.return_value.json.return_value = {"hourly": {
            "time": ["2026-11-01T17:00"], "wind_speed_10m": [19]}}
        self.assertEqual(props.wind_for(event(), pd.Series(dict(game(), roof="open"))), 19)


class TicketTests(unittest.TestCase):
    def test_distinct_players_across_tickets_and_team_limits(self):
        rows = [
            {"player_id": str(i), "team": str(i % 6), "edge_pct": 40 - i,
             "tier": "TOP PRIORITY", "kickoff": event()["commence_time"]}
            for i in range(18)
        ]
        rows.append(dict(rows[0], stat="second market", edge_pct=39.9))
        tickets = props.build_tickets(rows, NOW)
        self.assertEqual([size for size, _ in tickets], [5, 6, 7])
        ids = [row["player_id"] for _, ticket in tickets for row in ticket]
        self.assertEqual(len(set(ids)), 18)
        for _, ticket in tickets:
            self.assertLessEqual(max(sum(r["team"] == team for r in ticket) for team in {r["team"] for r in ticket}), 2)

    def test_small_slate_and_started_games(self):
        rows = [{"player_id": str(i), "team": str(i % 4), "edge_pct": 20,
                 "tier": "STRONG LEAN", "kickoff": event()["commence_time"]} for i in range(11)]
        rows.append(dict(rows[0], player_id="locked", kickoff=event(-1)["commence_time"]))
        tickets = props.build_tickets(rows, NOW)
        self.assertEqual([size for size, _ in tickets], [5, 6])
        self.assertNotIn("locked", [r["player_id"] for _, ticket in tickets for r in ticket])


class LogTests(unittest.TestCase):
    def test_grade_only_completed_games(self):
        row = {"event_id": "event", "kickoff": event(-1)["commence_time"], "season": 2026,
               "week": 4, "player_id": "p1", "team": "PHI", "opponent": "DAL",
               "stat": "passing_yards", "line": 200, "result": "PENDING", "actual": ""}
        schedule = pd.DataFrame([dict(game(), week=4, home_score=20, away_score=10)])
        props.grade_log([row], history(), schedule, NOW)
        self.assertEqual(row["result"], "PUSH")
        row["result"] = "PENDING"
        schedule.loc[0, "home_score"] = None
        props.grade_log([row], history(), schedule, NOW)
        self.assertEqual(row["result"], "PENDING")

    def test_locked_lines_not_updated(self):
        row = {"event_id": "e", "player_id": "p", "stat": "passing_yards",
               "market": "player_pass_yds", "line": 200, "odds": -110,
               "kickoff": event(-1)["commence_time"], "projection": 220}
        new = dict(row, projection=300)
        self.assertEqual(props.merge_log([row], [new], NOW)[0]["projection"], 220)

    @patch.object(props, "get")
    def test_espn_statuses(self, get):
        get.return_value.json.return_value = {"injuries": [{"injuries": [
            {"status": "Injured Reserve", "athlete": {"displayName": "Test Player"}},
            {"status": "Questionable", "athlete": {"displayName": "Other Player"}},
        ]}]}
        self.assertEqual(props.injuries(), {"testplayer"})


class CollectionTests(unittest.TestCase):
    @patch.object(props, "get")
    def test_falls_back_to_new_weekly_feed_when_legacy_is_stale(self, get):
        old = history().assign(season=2024)
        current = history().rename(columns={"recent_team": "team"})
        get.side_effect = [
            Mock(content=old.to_csv(index=False).encode()),
            Mock(content=current.to_csv(index=False).encode()),
        ]
        result = props.load_stats(2026)
        self.assertEqual(set(result["season"]), {2026})
        self.assertEqual(result.iloc[0]["recent_team"], "PHI")
        self.assertEqual(get.call_args_list[1].args[0], props.WEEKLY_STATS_URL.format(season=2026))

    def test_collection_only_requests_unlocked_games_within_48_hours(self):
        events = [dict(event(hours), id=str(hours)) for hours in (-1, 47, 49)]
        schedule = pd.DataFrame([dict(game(), gameday="2026-11-03")])
        responses = [
            Mock(headers={"x-requests-remaining": "50"}, json=Mock(return_value=events)),
            Mock(headers={"x-requests-remaining": "43"}, json=Mock(return_value={
                "bookmakers": [{"key": "fanduel", "markets": [offer("player_pass_yds", 150)]}]})),
        ]
        with TemporaryDirectory() as directory:
            with patch.object(props, "LOG", Path(directory) / "log.csv"), \
                 patch.object(props, "REPORT", Path(directory) / "report.md"), \
                 patch.object(props, "now_utc", return_value=NOW), \
                 patch.object(props, "load_stats", return_value=history()), \
                 patch.object(props, "load_schedule", return_value=schedule), \
                 patch.object(props, "load_snaps", return_value={}), \
                 patch.object(props, "injuries", return_value=set()), \
                 patch.object(props, "wind_for", return_value=0), \
                 patch.object(props, "get", side_effect=responses) as get, \
                 patch.dict("os.environ", {"ODDS_API_KEY": "test-key"}):
                self.assertEqual(props.main(), 0)
                self.assertEqual(get.call_count, 2)
                self.assertIn("/events/47/odds", get.call_args_list[1].args[0])
                self.assertIn("Test Player", props.REPORT.read_text())
                self.assertIn("x-requests-remaining: 43", props.REPORT.read_text())


if __name__ == "__main__":
    unittest.main()
