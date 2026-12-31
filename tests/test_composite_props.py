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
                   offer("player_pass_yds", 150, 300)]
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
                  for price in (-221, -220, 300)]
        odds = {"bookmakers": [{"key": "fanduel", "markets": [
            {"key": "player_anytime_td", "outcomes": offers}]}]}
        row = props.evaluate_event(event(), odds, data, {}, game(), None, 0, {}, NOW)[0]
        self.assertEqual(row["odds"], 300)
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
        self.assertIn("red-zone share 50%", reason)

    def test_tables_use_hit_bands_and_chronological_score_order(self):
        odds = {"bookmakers": [{"key": "fanduel", "markets": [offer("player_pass_yds", 100)]}]}
        row = props.evaluate_event(event(), odds, history(), {}, game(), set(), 0, {}, NOW)[0]
        rows = [dict(row, player="later", kickoff=event(2)["commence_time"], hit_probability=.8, composite_score=99),
                dict(row, player="first", hit_probability=.8, composite_score=70),
                dict(row, player="best", hit_probability=.8, composite_score=90),
                dict(row, player="second band", hit_probability=.70, composite_score=60)]
        report = props.render(rows, [], NOW)
        section = report.split("### TOP PRIORITY")[1].split("### STRONG LEAN")[0]
        self.assertLess(section.index("best"), section.index("first"))
        self.assertLess(section.index("first"), section.index("later"))
        self.assertNotIn("second band", section)
        self.assertIn("second band", report.split("### STRONG LEAN")[1])
        self.assertIn("Reason", section)


if __name__ == "__main__":
    unittest.main()
