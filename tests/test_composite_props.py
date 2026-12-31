import gzip
import io
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from scripts import nfl_props as props
from test_nfl_props import NOW, event, game, history, offer


class CompositeTests(unittest.TestCase):
    def test_tier_boundaries(self):
        for score, expected in [(57.99, "PASS"), (58, "LEAN"), (64.99, "LEAN"),
                                (65, "STRONG LEAN"), (74.99, "STRONG LEAN"),
                                (75, "TOP PRIORITY")]:
            self.assertEqual(props.score_tier(score), expected)

    def test_scoring_weights_and_continuity(self):
        probability, odds, delta = .7, -110, 10
        implied = props.implied_probability(odds)
        expected = (.4 * 70 + .3 * (50 + 2 * (probability - implied) * 100)
                    + .15 * 60 + .15 * 100 * (1 - implied))
        self.assertAlmostEqual(props.composite_score(probability, odds, delta), expected)
        self.assertGreater(props.composite_score(.701, odds, delta),
                           props.composite_score(.7, odds, delta))

    def test_optional_markets_are_discovered_at_fanduel(self):
        response = {"bookmakers": [
            {"key": "other", "markets": [{"key": "player_pass_attempts_alternate"}]},
            {"key": "fanduel", "markets": [{"key": "player_receptions_alternate"}]},
        ]}
        with patch.object(props, "get", return_value=Mock(json=Mock(return_value=response))):
            self.assertEqual(props.available_optional_markets("event", "key"),
                             {"player_receptions_alternate"})

    def test_all_playable_offers_are_scored_without_gate(self):
        markets = [offer("player_pass_attempts", 25, -220),
                   offer("player_pass_attempts_alternate", 22, -110),
                   offer("player_pass_yds_alternate", 1, -221),
                   offer("player_pass_yds_alternate", 2, -220),
                   offer("player_pass_yds", 150, 250),
                   offer("player_pass_yds", 160, 251),
                   offer("player_pass_yds", 170, 1500)]
        odds = {"bookmakers": [{"key": "fanduel", "markets": markets}]}
        rows = props.evaluate_event(event(), odds, history(), {}, game(), None, None, {}, NOW)
        self.assertEqual([(r["stat"], r["line"]) for r in rows],
                         [("attempts", 25), ("attempts", 22),
                          ("passing_yards", 2), ("passing_yards", 150)])
        self.assertTrue(all(r["tier"] == props.score_tier(r["composite_score"]) for r in rows))
        self.assertTrue(all("INJURY_UNKNOWN" in r["guardrails"] for r in rows))
        self.assertEqual(props.evaluate_event(event(-1), odds, history(), {}, game(), set(), 0, {}, NOW), [])

    def test_blowout_discount_only_over_boundary(self):
        neutral = pd.Series(dict(game(), total_line=45, spread_line=7.5))
        blowout = pd.Series(dict(neutral, spread_line=7.51))
        base = props.projection(history(), "passing_yards", "DAL", neutral, "PHI", 0, {})
        self.assertAlmostEqual(props.projection(history(), "passing_yards", "DAL", blowout, "PHI", 0, {}),
                               base * .93)

    def test_touchdown_offers_use_same_price_and_score_rules(self):
        data = history("RB").assign(rushing_tds=1, receiving_tds=0)
        offers = [{"name": "Yes", "description": "Test Player", "price": price}
                  for price in (-221, -220, 250, 520)]
        odds = {"bookmakers": [{"key": "fanduel", "markets": [
            {"key": "player_anytime_td", "outcomes": offers}]}]}
        row = props.evaluate_event(event(), odds, data, {}, game(), None, 0, {}, NOW)[0]
        self.assertEqual(row["odds"], 250)
        self.assertEqual(row["tier"], props.score_tier(row["composite_score"]))
        self.assertIn("INJURY_UNKNOWN", row["guardrails"])

    def test_missing_touchdown_stats_are_not_assumed_zero(self):
        data = history("RB").assign(rushing_tds=float("nan"), receiving_tds=0)
        odds = {"bookmakers": [{"key": "fanduel", "markets": [
            {"key": "player_anytime_td", "outcomes": [
                {"name": "Yes", "description": "Test Player", "price": 150}]}]}]}
        self.assertEqual(props.evaluate_event(event(), odds, data, {}, game(), set(), 0, {}, NOW), [])

    def test_missing_game_stat_is_not_graded(self):
        data = history().assign(passing_yards=float("nan"))
        row = {"kickoff": event(-1)["commence_time"], "season": 2026, "week": 4,
               "player_id": "p1", "team": "PHI", "opponent": "DAL",
               "stat": "passing_yards", "line": 200, "result": "PENDING", "actual": ""}
        schedule = pd.DataFrame([dict(game(), week=4, home_score=20, away_score=10)])
        props.grade_log([row], data, schedule, NOW)
        self.assertEqual(row["result"], "PENDING")

    def test_usage_feed_derives_real_play_counts(self):
        plays = pd.DataFrame([
            dict(season_type="REG", week=1, posteam="PHI", qtr=2, score_differential=0,
                 play_type="pass", yardline_100=10, receiver_player_id="p1", rusher_player_id=None),
            dict(season_type="REG", week=1, posteam="PHI", qtr=2, score_differential=0,
                 play_type="run", yardline_100=10, receiver_player_id=None, rusher_player_id="p2"),
        ])
        content = gzip.compress(plays.to_csv(index=False).encode())
        with patch.object(props, "get", return_value=Mock(content=content)):
            rates, shares = props.load_usage(2026)
        self.assertEqual(rates["PHI"], .5)
        self.assertEqual(shares[("PHI", "p1")], .5)
        delta, reason = props.usage_delta(history("WR"), "p1", "PHI", "receptions", 20, (rates, shares))
        self.assertGreater(delta, 0)
        self.assertIn("50% red-zone", reason)

    def test_tables_use_score_bands_and_chronological_score_order(self):
        odds = {"bookmakers": [{"key": "fanduel", "markets": [offer("player_pass_yds", 100)]}]}
        row = props.evaluate_event(event(), odds, history(), {}, game(), set(), 0, {}, NOW)[0]
        rows = [dict(row, player_id="later", player="later", kickoff=event(2)["commence_time"], hit_probability=.5, composite_score=99),
                dict(row, player_id="first", player="first", hit_probability=.5, composite_score=75),
                dict(row, player_id="best", player="best", hit_probability=.5, composite_score=90),
                dict(row, player_id="strong", player="strong", hit_probability=.8, composite_score=74.99),
                dict(row, player_id="strong_min", player="strong_min", composite_score=65),
                dict(row, player_id="lean", player="lean", hit_probability=.8, composite_score=64.99),
                dict(row, player_id="minimum", player="minimum", composite_score=58),
                dict(row, player_id="excluded", player="excluded", composite_score=57.99)]
        report = props.render(rows, [], NOW)
        section = report.split("### TOP PRIORITY")[1].split("### STRONG LEAN")[0]
        self.assertLess(section.index("best"), section.index("first"))
        self.assertLess(section.index("first"), section.index("later"))
        self.assertNotIn("strong", section)
        self.assertIn("strong", report.split("### STRONG LEAN")[1].split("### LEAN /")[0])
        self.assertIn("strong_min", report.split("### STRONG LEAN")[1].split("### LEAN /")[0])
        self.assertIn("lean", report.split("### LEAN /")[1].split("### Anytime")[0])
        self.assertIn("minimum", report.split("### LEAN /")[1].split("### Anytime")[0])
        self.assertNotIn("excluded", report.split("## Top Individual Player Prop Plays")[1])
        self.assertIn("Reason", section)


class SelectionTests(unittest.TestCase):
    def test_usage_floors_and_missing_data(self):
        for position in ("WR", "TE"):
            player = history(position).assign(targets=12)
            teammate = player.assign(player_id="other", targets=88)
            stats = pd.concat([player, teammate])
            self.assertTrue(props.volume_ok(player, stats, {}))
            below = player.assign(targets=11.99)
            stats = pd.concat([below, teammate])
            self.assertFalse(props.volume_ok(below, stats, {}))
            self.assertFalse(props.volume_ok(below, stats, {("testplayer", "PHI"): .549}))
            self.assertTrue(props.volume_ok(below, stats, {("testplayer", "PHI"): .55}))
            self.assertFalse(props.volume_ok(player.iloc[:2], stats, {("testplayer", "PHI"): 1}))
            self.assertFalse(props.volume_ok(below, stats.assign(targets=float("nan")), {}))

        rb = history("RB").assign(carries=5, receptions=3)
        self.assertTrue(props.volume_ok(rb, rb, {}))
        rb["receptions"] = 2.99
        self.assertFalse(props.volume_ok(rb, rb, {("testplayer", "PHI"): .349}))
        self.assertTrue(props.volume_ok(rb, rb, {("testplayer", "PHI"): .35}))
        rb["receptions"] = float("nan")
        self.assertFalse(props.volume_ok(rb, rb, {}))
        qb = history().assign(attempts=15)
        self.assertTrue(props.volume_ok(qb, qb, {}))
        qb["attempts"] = 14.99
        self.assertFalse(props.volume_ok(qb, qb, {}))
        qb.loc[qb.index[0], "attempts"] = float("nan")
        self.assertFalse(props.volume_ok(qb, qb, {}))

    def test_target_share_uses_games_played_with_current_team(self):
        player = history("WR").iloc[:3].assign(targets=12)
        teammate = history("WR").assign(player_id="other", targets=88)
        extra = teammate.iloc[:1].assign(week=5, targets=1000)
        stats = pd.concat([player, teammate, extra])
        self.assertTrue(props.volume_ok(player, stats, {}))

    def test_ineligible_players_never_reach_stat_or_touchdown_scoring(self):
        low = history("WR").assign(targets=1, rushing_tds=1, receiving_tds=1)
        teammate = low.assign(player_id="other", player_display_name="Other", targets=99)
        odds = {"bookmakers": [{"key": "fanduel", "markets": [
            offer("player_reception_yds", 10),
            {"key": "player_anytime_td", "outcomes": [
                {"name": "Yes", "description": "Test Player", "price": 250}]}]}]}
        with patch.object(props, "composite_score", wraps=props.composite_score) as score:
            rows = props.evaluate_event(event(), odds, pd.concat([low, teammate]), {}, game(),
                                        set(), 0, {("testplayer", "PHI"): .2}, NOW)
        self.assertEqual(rows, [])
        score.assert_not_called()
        rows = props.evaluate_event(event(), odds, pd.concat([low, teammate]), {}, game(),
                                    set(), 0, {("testplayer", "PHI"): .55}, NOW)
        self.assertEqual({row["stat"] for row in rows}, {"receiving_yards", "anytime_td"})

    def test_usage_filter_does_not_resolve_ambiguous_names(self):
        eligible = history("QB")
        backup = eligible.assign(player_id="backup", attempts=1)
        odds = {"bookmakers": [{"key": "fanduel", "markets": [offer("player_pass_yds", 100)]}]}
        self.assertEqual(props.evaluate_event(event(), odds, pd.concat([eligible, backup]), {},
                                              game(), set(), 0, {}, NOW), [])

    def test_best_score_per_player_stat_for_report_and_tickets(self):
        odds = {"bookmakers": [{"key": "fanduel", "markets": [offer("player_pass_yds", 100)]}]}
        row = props.evaluate_event(event(), odds, history(), {}, game(), set(), 0, {}, NOW)[0]
        low = dict(row, line=100, composite_score=65, hit_probability=.9, tier="STRONG LEAN")
        best = dict(row, line=150, composite_score=75, hit_probability=.65, tier="TOP PRIORITY",
                    market="player_pass_yds_alternate", reason="33% tgt share;\n63% pass rate")
        duplicate = dict(best)
        other_market = dict(best, stat="attempts", market="player_pass_attempts", line=20)
        others = [dict(best, player_id=str(i), player=f"Player {i}") for i in range(4)]
        rows = [low, best, duplicate, other_market, *others]
        chosen = props.best_player_markets(rows)
        self.assertEqual(sum(r["player_id"] == "p1" for r in chosen), 2)
        self.assertIn(best, chosen)
        self.assertNotIn(low, props.candidate_pool(rows, NOW))
        ticket = props.build_tickets(rows, NOW)[0][1]
        self.assertEqual(next(r for r in ticket if r["player_id"] == "p1")["line"], 150)
        report = props.render(rows, [], NOW)
        individual = report.split("## Top Individual Player Prop Plays")[1].split("### Anytime")[0]
        self.assertEqual(individual.count("O 150 Pass Yds"), 5)
        self.assertNotIn("O 100 Pass Yds", individual)
        self.assertIn("O 20 Pass Att", individual)
        self.assertIn("<sub>33% tgt", individual)

    def test_negative_edge_and_longshots_never_reach_tables_or_tickets(self):
        base = {"team": "BAL", "stat": "receiving_yards", "line": 24.5, "odds": -146, "projection": 34.8,
                "edge_pct": 42, "hit_probability": .7, "composite_score": 74.99, "tier": "STRONG LEAN",
                "kickoff": "2027-01-01T01:16:00+00:00", "reason": "def #32"}
        rows = [dict(base, player_id=str(i), player=f"Good Player{i}") for i in range(3)]
        rows += [dict(base, player_id=name, player=f"Bad {name}", **change) for name, change in [
            ("Longshot", {"odds": 520}), ("Level", {"projection": 24.5}), ("Under", {"projection": 20}),
            ("Priced", {"stat": "anytime_td", "line": .5, "projection": .9, "edge_pct": -1, "prob_edge": -1})]]
        # A higher-scoring unplayable line must not hide the same player's playable one.
        rows.append(dict(rows[0], line=99.5, odds=1500, composite_score=90))
        report = props.render(rows, [], NOW).replace("<sub>", "").replace("</sub>", "")
        self.assertNotIn("+1500", report)
        self.assertEqual({r["player_id"] for _, t in props.build_tickets(rows, NOW) for r in t}, {"0", "1", "2"})
        self.assertIn("12/31 8:16p | G. Player0 (BAL) | O 24.5 Rec Yds | -146 | 34.8 | +42% | 70% | — | 74 | STRONG | def #32",
                      report)

    def test_reason_is_capped(self):
        full = "33% tgt share; 15% red-zone; 63% pass rate; def #23"
        for reason, flags, expected in [
                (full, "", "33% tgt; #23"),
                ("8% tgt share; 50% red-zone; def #12", "", "50% RZ; #12"),
                ("63% pass rate; def #24", "", "63% pass; #24"),
                ("def #32; missing pass", "", "def #32"),
                ("Usage data unavailable", "", "—"),
                (full, "INJURY_UNKNOWN;INJURY_OUT;WEATHER_UNKNOWN", "OUT,INJ?,WX?"),
                (full, "INJURY_UNKNOWN;HIGH_WIND;MATCHUP_UNKNOWN", "INJ?,WIND,GM?")]:
            text = props.fmt_reason({"reason": reason, "guardrails": flags})
            self.assertEqual(text, expected)
            self.assertLessEqual(len(text), 14)


if __name__ == "__main__":
    unittest.main()
