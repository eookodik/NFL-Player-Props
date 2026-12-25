import unittest
import textwrap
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
        self.assertAlmostEqual(props.projection(data, "passing_yards", "DAL", away, "DAL", 0, {}), 186)

    def test_matchup_boundaries_and_opponent_factors(self):
        data = history("RB")
        neutral = dict(game(), spread_line=0)
        factors = {("RB", "DAL", "rushing_yards"): 1.15}
        for total, role, expected in [(47.49, "RB1", 115), (47.5, "RB1", 123.05),
                                      (47.5, "", 115), (41, "RB1", 106.95)]:
            with self.subTest(total=total, role=role):
                matchup = pd.Series(dict(neutral, total_line=total))
                self.assertAlmostEqual(props.projection(data, "rushing_yards", "DAL", matchup, "PHI", 0, factors, role), expected)
        matchup = pd.Series(dict(neutral, total_line=None, total_signal="Over"))
        self.assertAlmostEqual(props.projection(data, "rushing_yards", "DAL", matchup, "PHI", 0, {}, "RB1"), 107)
        matchup = pd.Series(dict(neutral, total_line=41, total_signal="Over"))
        self.assertAlmostEqual(props.projection(data, "rushing_yards", "DAL", matchup, "PHI", 0, {}, "RB1"), 93)
        self.assertAlmostEqual(props.projection(data, "receiving_yards", "DAL", game(), "PHI", 0, {}, "RB1", "BACKUP"), 99.51)
        matchup = pd.Series(dict(neutral, total_line=45))
        for rank, role, expected in [(16, "RB1", 100), (17, "RB1", 103), (17, "", 100)]:
            with self.subTest(rank=rank, role=role):
                ranked = {("RB", "DAL", "rushing_yards", "rank"): rank}
                self.assertAlmostEqual(props.projection(data, "rushing_yards", "DAL", matchup, "PHI", 0, ranked, role), expected)

    def test_primary_roles_follow_team_volume(self):
        players = []
        for position, volumes in [("WR", [9, 7, 5]), ("RB", [16, 8]), ("TE", [6, 3])]:
            for index, volume in enumerate(volumes):
                players.append(history(position).assign(
                    player_id=f"{position}{index}", targets=volume, carries=volume))
        roles = props.player_roles(pd.concat(players))
        self.assertEqual(roles, {"RB0": "RB1", "TE0": "TE1", "WR0": "WR1", "WR1": "WR2"})

    def test_backup_quarterback_evidence_and_unknown(self):
        starter = history().assign(player_id="starter", player_display_name="Starter", attempts=30)
        backup = history().assign(player_id="backup", player_display_name="Backup", attempts=10)
        stats = pd.concat([starter, backup])
        self.assertEqual(props.quarterback_status(stats, pd.Series(dict(game(), home_qb_id="backup")), "PHI"), "BACKUP")
        self.assertEqual(props.quarterback_status(stats, pd.Series(dict(game(), home_qb_name="Starter")), "PHI"), "STARTER")
        self.assertEqual(props.quarterback_status(stats, game(), "PHI", {"starter"}), "STARTER_OUT")
        self.assertEqual(props.quarterback_status(stats, game(), "PHI"), "UNKNOWN")
        self.assertEqual(props.quarterback_status(stats, pd.Series(dict(game(), home_qb_id="new")), "PHI", {"starter"}), "UNKNOWN")
        self.assertAlmostEqual(props.projection(history("WR"), "receiving_yards", "DAL", game(), "PHI", 0, {}, "WR1", "STARTER_OUT"), 99.51)

    def test_quarterback_status_changes_evaluated_projection(self):
        receiver = history("WR")
        starter = history().assign(player_id="starter", player_display_name="Starter", attempts=30)
        backup = history().assign(player_id="backup", player_display_name="Backup", attempts=10)
        stats = pd.concat([receiver, starter, backup])
        odds = {"bookmakers": [{"key": "fanduel", "markets": [offer("player_reception_yds", 49.5)]}]}
        starter_row = props.evaluate_event(event(), odds, stats, {}, pd.Series(dict(game(), home_qb_id="starter")), set(), 0, {}, NOW)[0]
        backup_row = props.evaluate_event(event(), odds, stats, {}, pd.Series(dict(game(), home_qb_id="backup")), set(), 0, {}, NOW)[0]
        self.assertEqual(backup_row["qb_status"], "BACKUP")
        self.assertAlmostEqual(backup_row["projection"], starter_row["projection"] * .93, places=2)

    def test_hit_probability_and_threshold(self):
        data = history("WR")
        data["receiving_yards"] = [20, 40, 60, 80]
        self.assertEqual(props.hit_probability(data, "receiving_yards", 50, 50), .5)
        self.assertEqual(props.hit_probability(data, "receiving_yards", 70, 50), .625)
        self.assertEqual(props.tier(30, 20, "receiving_yards", [], .6199), "LEAN")
        self.assertEqual(props.tier(30, 20, "receiving_yards", [], .62), "TOP PRIORITY")

    def test_volume_and_tier_boundaries(self):
        self.assertTrue(props.volume_ok(history("RB")))
        low = history("WR")
        low["targets"] = 3.49
        self.assertFalse(props.volume_ok(low))
        for edge, expected in [(5.99, "PASS"), (6, "LEAN"), (10, "STRONG LEAN"), (15, "TOP PRIORITY")]:
            self.assertEqual(props.tier(edge, 40, "passing_yards", []), expected)
        self.assertEqual(props.tier(30, 40, "passing_yards", ["INJURY_OUT"]), "PASS")

    def test_raw_cushion_boundaries_and_percentage_guardrails(self):
        for stat, low, high in [
            ("passing_yards", 22, 32), ("rushing_yards", 11, 16),
            ("receiving_yards", 11, 16), ("receptions", 1.2, 1.8),
        ]:
            with self.subTest(stat=stat):
                self.assertEqual(props.tier(30, low - .001, stat, []), "LEAN")
                self.assertEqual(props.tier(30, low, stat, []), "STRONG LEAN")
                self.assertEqual(props.tier(30, high - .001, stat, []), "STRONG LEAN")
                self.assertEqual(props.tier(30, high, stat, []), "TOP PRIORITY")
                self.assertEqual(props.tier(9.99, high, stat, []), "LEAN")
                self.assertEqual(props.tier(14.99, high, stat, []), "STRONG LEAN")
        self.assertEqual(props.tier(30, 5.3 - 3.5, "receptions", []), "TOP PRIORITY")

    def test_yardage_line_floors_apply_to_main_and_alternates(self):
        for market in ("player_rush_yds", "player_rush_yds_alternate",
                       "player_reception_yds", "player_reception_yds_alternate"):
            for position in ("QB", "RB"):
                minimum = 15.5 if position == "QB" and "rush" in market else 12.5
                for line in (0.5, 4.5, minimum - .1, minimum):
                    with self.subTest(market=market, position=position, line=line):
                        odds = {"bookmakers": [{"key": "fanduel", "markets": [offer(market, line)]}]}
                        rows = props.evaluate_event(event(), odds, history(position), {}, game(), set(), 0, {}, NOW)
                        self.assertEqual(bool(rows), line >= minimum)

    def test_offer_tiers_require_raw_cushion_for_main_and_alternates(self):
        for market, line, minimum, priority in [
            ("player_pass_yds", 100, 22, 32),
            ("player_pass_yds_alternate", 100, 22, 32),
            ("player_rush_yds", 20, 11, 16),
            ("player_rush_yds_alternate", 20, 11, 16),
            ("player_reception_yds", 20, 11, 16),
            ("player_reception_yds_alternate", 20, 11, 16),
            ("player_receptions", 3.5, 1.2, 1.8),
        ]:
            for cushion, expected in [(minimum - .01, "LEAN"), (minimum, "STRONG LEAN"),
                                      (priority, "TOP PRIORITY")]:
                with self.subTest(market=market, cushion=cushion):
                    odds = {"bookmakers": [{"key": "fanduel", "markets": [offer(market, line)]}]}
                    with patch.object(props, "projection", return_value=line + cushion):
                        rows = props.evaluate_event(event(), odds, history(), {}, game(), set(), 0, {}, NOW)
                    self.assertEqual(rows[0]["tier"], expected)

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
        self.assertEqual(rows[0]["line"], 190)
        self.assertEqual(rows[0]["tier"], "STRONG LEAN")
        for injured, wind, at, flag in [(None, 0, NOW, "INJURY_UNKNOWN"),
                                        ({"testplayer"}, 0, NOW, "INJURY_OUT"),
                                        (set(), None, NOW, "WEATHER_UNKNOWN"),
                                        (set(), 0, NOW + timedelta(hours=2), "GAME_LOCK")]:
            row = props.evaluate_event(event(), odds, history(), {}, game(), injured, wind, {}, at)[0]
            self.assertEqual(row["tier"], "PASS")
            self.assertIn(flag, row["guardrails"])

    def test_preferred_baselines_and_lottery_exclusion(self):
        data = history("WR")
        markets = [offer("player_reception_yds_alternate", line) for line in (30, 49.5, 99.5)]
        odds = {"bookmakers": [{"key": "fanduel", "markets": markets}]}
        rows = props.evaluate_event(event(), odds, data, {}, game(), set(), 0, {}, NOW)
        self.assertEqual(rows[0]["line"], 49.5)
        self.assertEqual(rows[0]["role"], "WR1")
        self.assertGreaterEqual(rows[0]["hit_probability"], .62)
        odds["bookmakers"][0]["markets"] = [offer("player_reception_yds", 99.5)]
        row = props.evaluate_event(event(), odds, data, {}, game(), set(), 0, {}, NOW)[0]
        self.assertNotIn(row["tier"], {"TOP PRIORITY", "STRONG LEAN"})

    def test_primary_target_qb_total_and_carry_share_gates(self):
        wr = history("WR")
        g = game()
        row = props.evaluate_event(event(), {"bookmakers": [{"key": "fanduel", "markets": [
            offer("player_reception_yds_alternate", 59.5)]}]}, wr, {}, g, set(), 0, {}, NOW)[0]
        self.assertIn("QB_TOTAL_GATE", row["guardrails"])
        qb = history("QB").assign(player_id="q1", player_display_name="QB One")
        both = pd.concat([wr, qb])
        g["home_qb_id"] = "q1"
        low = g.copy()
        low["total_line"] = 44
        for gm, flag in [(g, ""), (low, "QB_TOTAL_GATE")]:
            row = props.evaluate_event(event(), {"bookmakers": [{"key": "fanduel", "markets": [
                offer("player_reception_yds_alternate", 59.5)]}]}, both, {}, gm, set(), 0, {}, NOW)[0]
            self.assertEqual("QB_TOTAL_GATE" in row["guardrails"], bool(flag))
        row = props.evaluate_event(event(), {"bookmakers": [{"key": "fanduel", "markets": [
            offer("player_reception_yds_alternate", 79.5)]}]}, both, {}, g, set(), 0, {}, NOW)[0]
        self.assertIn("RECEIVING_LINE_CAP", row["guardrails"])
        wr3 = pd.concat([wr, wr.assign(player_id="w2", player_display_name="W2", targets=9),
                         wr.assign(player_id="w3", player_display_name="W3", targets=8)])
        row = props.evaluate_event(event(), {"bookmakers": [{"key": "fanduel", "markets": [
            offer("player_reception_yds", 40)]}]}, wr3, {}, g, set(), 0, {}, NOW)[0]
        self.assertIn("NON_PRIMARY_ROLE", row["guardrails"])
        rb = history("RB")
        split = pd.concat([rb, rb.assign(player_id="r2", player_display_name="R2", carries=15)])
        for data, blocked in [(rb, False), (split, True)]:
            row = props.evaluate_event(event(), {"bookmakers": [{"key": "fanduel", "markets": [
                offer("player_rush_yds", 40)]}]}, data, {}, g, set(), 0, {}, NOW)[0]
            self.assertEqual("LOW_CARRY_SHARE" in row["guardrails"], blocked)

    def test_tight_end_target_share_gate(self):
        te = history("TE")
        odds = {"bookmakers": [{"key": "fanduel", "markets": [offer("player_reception_yds", 40)]}]}
        wrs = [te.assign(player_id=f"w{i}", player_display_name=f"W{i}", position="WR", targets=t)
               for i, t in [(1, 9), (2, 8)]]
        for data, blocked in [(te, False), (pd.concat([te] + wrs), True)]:
            row = props.evaluate_event(event(), odds, data, {}, game(), set(), 0, {}, NOW)[0]
            self.assertEqual("TE_TARGET_SHARE" in row["guardrails"], blocked)
        odds["bookmakers"][0]["markets"] = [offer("player_reception_yds", 30)]
        row = props.evaluate_event(event(), odds, pd.concat([te] + wrs), {}, game(), set(), 0, {}, NOW)[0]
        self.assertNotIn("TE_TARGET_SHARE", row["guardrails"])

    def test_tickets_limit_pass_catchers_per_team_across_tickets(self):
        rows = [
            {"player_id": str(i), "team": str(i % 6), "edge_pct": 40 - i, "projection": 100 - i,
             "line": 10, "stat": "receiving_yards", "position": "WR", "role": "WR1",
             "tier": "TOP PRIORITY", "kickoff": event()["commence_time"]}
            for i in range(18)
        ]
        rows[0]["role"] = "WR3"
        tickets = props.build_tickets(rows, NOW)
        ids = [r["player_id"] for _, t in tickets for r in t]
        self.assertNotIn("0", ids)
        for team in {r["team"] for r in rows}:
            self.assertLessEqual(sum(r["team"] == team for _, t in tickets for r in t), 2)

    def test_low_hit_rate_cannot_be_a_top_recommendation(self):
        data = history("WR")
        data["receiving_yards"] = [0, 0, 0, 400]
        odds = {"bookmakers": [{"key": "fanduel", "markets": [offer("player_reception_yds", 49.5)]}]}
        row = props.evaluate_event(event(), odds, data, {}, game(), set(), 0, {}, NOW)[0]
        self.assertLess(row["hit_probability"], .62)
        self.assertEqual(row["tier"], "LEAN")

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
    def test_tickets_rank_preferred_lines_by_probability_and_exclude_lottery(self):
        rows = [
            {"player_id": str(i), "team": str(i), "edge_pct": 40,
             "projection": 120, "line": 30, "stat": "receiving_yards",
             "market": "player_reception_yds_alternate", "role": "WR1",
             "hit_probability": .7, "tier": "TOP PRIORITY",
             "kickoff": event()["commence_time"]}
            for i in range(7)
        ]
        rows[0].update(line=49.5, hit_probability=.63)
        rows[1].update(line=50, hit_probability=.8)
        rows[2].update(line=99.5, hit_probability=.99)
        rows[3].update(line=65, market="player_reception_yds", hit_probability=.75)
        ticket = props.build_tickets(rows, NOW)[0][1]
        self.assertEqual([r["player_id"] for r in ticket[:3]], ["1", "3", "0"])
        self.assertNotIn("2", [r["player_id"] for r in ticket])

    def test_distinct_players_across_tickets_and_team_limits(self):
        rows = [
            {"player_id": str(i), "team": str(i % 6), "edge_pct": 40 - i,
             "projection": 100 - i, "line": 10,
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
                 "projection": 50, "line": 20,
                 "tier": "STRONG LEAN", "kickoff": event()["commence_time"]} for i in range(11)]
        rows.append(dict(rows[0], player_id="locked", kickoff=event(-1)["commence_time"]))
        tickets = props.build_tickets(rows, NOW)
        self.assertEqual([size for size, _ in tickets], [5, 6])
        self.assertNotIn("locked", [r["player_id"] for _, ticket in tickets for r in ticket])

    def test_slate_and_raw_cushion_ranking(self):
        saturday = datetime(2026, 12, 19, 23, tzinfo=timezone.utc)
        rows = [
            {"player_id": str(i), "team": str(i), "edge_pct": 100 - i,
             "projection": 40 + i, "line": 20, "tier": "TOP PRIORITY",
             "kickoff": "2026-12-20T01:00:00+00:00"}
            for i in range(6)
        ]
        rows += [dict(rows[0], player_id="sunday", projection=1000,
                      kickoff="2026-12-20T18:00:00+00:00")]
        tickets = props.build_tickets(rows, saturday)
        self.assertEqual([r["player_id"] for r in tickets[0][1]], ["5", "4", "3", "2", "1"])

    def test_next_upcoming_slate_and_today_already_started(self):
        now = datetime(2026, 12, 19, 23, tzinfo=timezone.utc)
        past_today = "2026-12-19T22:00:00+00:00"
        sunday = "2026-12-20T18:00:00+00:00"
        monday = "2026-12-22T01:00:00+00:00"
        self.assertEqual(str(props.target_game_date([monday, sunday], now)), "2026-12-20")
        self.assertEqual(str(props.target_game_date([past_today, sunday], now)), "2026-12-19")
        self.assertEqual(str(props.target_game_date([sunday], now, today_scheduled=True)), "2026-12-19")
        self.assertIsNone(props.target_game_date([], now))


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

    def test_collection_requests_only_the_next_eastern_game_date(self):
        events = [dict(event(hours), id=str(hours)) for hours in (47, 61, 73)]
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

    def test_collection_does_not_advance_when_todays_games_started(self):
        events = [dict(event(47), id="future")]
        schedule = pd.DataFrame([dict(game(), gameday="2026-11-01")])
        with TemporaryDirectory() as directory:
            with patch.object(props, "LOG", Path(directory) / "log.csv"), \
                 patch.object(props, "REPORT", Path(directory) / "report.md"), \
                 patch.object(props, "now_utc", return_value=NOW), \
                 patch.object(props, "load_stats", return_value=history()), \
                 patch.object(props, "load_schedule", return_value=schedule), \
                 patch.object(props, "load_snaps", return_value={}), \
                 patch.object(props, "injuries", return_value=set()), \
                 patch.object(props, "get", return_value=Mock(headers={}, json=Mock(return_value=events))) as get, \
                 patch.dict("os.environ", {"ODDS_API_KEY": "test-key"}):
                self.assertEqual(props.main(), 0)
                self.assertEqual(get.call_count, 1)
                self.assertIn("Target game date (Eastern): 2026-11-01", props.REPORT.read_text())

    def test_collection_requests_next_slate_more_than_48_hours_away(self):
        events = [dict(event(73), id="future")]
        schedule = pd.DataFrame([dict(game(), gameday="2026-11-04")])
        responses = [Mock(headers={}, json=Mock(return_value=events)),
                     Mock(headers={}, json=Mock(return_value={"bookmakers": []}))]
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
                self.assertIn("/events/future/odds", get.call_args_list[1].args[0])


class WorkflowTests(unittest.TestCase):
    def test_daily_runs_in_both_timezones(self):
        workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/collect.yml").read_text()
        script = textwrap.dedent(workflow.split("python3 - <<'PY'\n", 1)[1].split("\n          PY", 1)[0])
        slots = {"summer": [(14, 13), (17, 43), (22, 13)], "winter": [(15, 13), (18, 43), (23, 13)]}
        for season, date, other in [("summer", "2026-07-07", "winter"), ("winter", "2026-12-25", "summer")]:
            for slot, expected in [(s, "true") for s in slots[season]] + [(s, "false") for s in slots[other]]:
                hour, minute = slot
                self.assertIn(f"cron: '{minute} {hour} * * *'", workflow)
                with self.subTest(date=date, slot=slot), TemporaryDirectory() as directory:
                    output = Path(directory) / "output"
                    code = script.replace("datetime.now(timezone.utc)",
                                          f"datetime.fromisoformat('{date}T{hour:02d}:{minute:02d}:00+00:00')")
                    with patch.dict("os.environ", {"EVENT_NAME": "schedule",
                                                  "SCHEDULE": f"{minute} {hour} * * *",
                                                  "GITHUB_OUTPUT": str(output)}):
                        exec(code, {})
                    self.assertEqual(output.read_text().strip(), f"run={expected}")


class AnytimeTdTests(unittest.TestCase):
    def setUp(self):
        self.stats = history("RB").assign(rushing_tds=1, receiving_tds=0)
        self.game = pd.Series({"season": 2026, "week": 9, "home_team": "PHI", "away_team": "DAL",
                               "spread_line": 7, "total_line": 50})
        self.odds = lambda price, name="Yes": {"bookmakers": [{"key": "fanduel", "markets": [
            {"key": "player_anytime_td", "outcomes": [
                {"name": name, "description": "Test Player", "price": price}]}]}]}
        self.run_td = lambda odds, snaps={("testplayer", "PHI"): .8}: props.evaluate_event(
            event(), odds, self.stats, {}, self.game, set(), 0.0, snaps, NOW)

    def test_implied_probability_and_tiers(self):
        self.assertAlmostEqual(props.implied_probability(-150), .6)
        self.assertAlmostEqual(props.implied_probability(150), .4)
        self.assertEqual(props.anytime_td_tier(8, .5), "STRONG LEAN")
        self.assertEqual(props.anytime_td_tier(7.9, .6), "LEAN")
        self.assertEqual(props.anytime_td_tier(9, .41), "PASS")

    def test_row_uses_probability_edge_and_never_top_priority(self):
        row = self.run_td(self.odds(150))[0]
        self.assertEqual(row["stat"], "anytime_td")
        self.assertAlmostEqual(row["prob_edge"], (row["td_prob"] - .4) * 100, places=1)
        self.assertLessEqual(row["td_prob"], .75)
        self.assertIn(row["tier"], {"LEAN", "STRONG LEAN"})
        self.assertEqual(props.build_tickets([row], NOW), [])
        self.assertNotIn("Anytime TD", props.render([row], [], NOW).split("## Top Individual")[1].split("### Anytime")[0])
        self.assertIn("Anytime TD", props.render([row], [], NOW).split("### Anytime")[1])

    def test_guardrails(self):
        self.assertEqual(self.run_td(self.odds(300)), [])
        self.assertEqual(self.run_td(self.odds(-400)), [])
        self.assertEqual(self.run_td(self.odds(150), {("testplayer", "PHI"): .3}), [])
        self.assertEqual(self.run_td(self.odds(150), {}), [])
        self.stats["position"] = "QB"
        self.stats["rushing_tds"] = 0
        self.stats["carries"] = 1
        self.assertEqual(self.run_td(self.odds(150)), [])


if __name__ == "__main__":
    unittest.main()
