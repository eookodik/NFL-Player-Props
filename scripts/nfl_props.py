#!/usr/bin/env python3
"""Collect and grade FanDuel NFL player props."""

import csv
import html
import io
import math
import os
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytz
import requests

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "data" / "daily_props_log.csv"
REPORT = ROOT / "results" / "README.md"
STATS_URL = "https://github.com/nflverse/nflverse-data/releases/download/player_stats/player_stats.csv"
WEEKLY_STATS_URL = "https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_{season}.csv"
SNAPS_URL = "https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{season}.csv"
SCHEDULE_URL = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"
PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.csv.gz"
INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"
ODDS_URL = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl"
MARKETS = {
    "player_pass_yds": "passing_yards",
    "player_rush_yds": "rushing_yards",
    "player_reception_yds": "receiving_yards",
    "player_receptions": "receptions",
    "player_pass_attempts": "attempts",
    "player_pass_yds_alternate": "passing_yards",
    "player_rush_yds_alternate": "rushing_yards",
    "player_reception_yds_alternate": "receiving_yards",
}
OPTIONAL_MARKETS = {
    "player_receptions_alternate": "receptions",
    "player_pass_attempts_alternate": "attempts",
}
ANYTIME_TD_MARKET = "player_anytime_td"
ANYTIME_TD_STAT = "anytime_td"
MIN_ODDS, MAX_ODDS = -220, 250
STAT_LABELS = {"passing_yards": "Pass Yds", "rushing_yards": "Rush Yds",
               "receiving_yards": "Rec Yds", "receptions": "Recs", "attempts": "Pass Att"}
TIER_LABELS = {"TOP PRIORITY": "TOP", "STRONG LEAN": "STRONG"}
# Ordered by severity so the most important warnings survive the Reason cap.
WARNING_LABELS = {"INJURY_OUT": "OUT", "GAME_LOCK": "LOCK", "INJURY_UNKNOWN": "INJ?",
                  "HIGH_WIND": "WIND", "WEATHER_UNKNOWN": "WX?", "MATCHUP_UNKNOWN": "GM?"}
REASON_WIDTH = 14
TEAMS = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LA", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}
# Approximate stadium coordinates; neutral-site games do not use these.
COORDS = {
    "ARI": (33.53, -112.26), "ATL": (33.76, -84.40), "BAL": (39.28, -76.62),
    "BUF": (42.77, -78.79), "CAR": (35.23, -80.85), "CHI": (41.86, -87.62),
    "CIN": (39.10, -84.52), "CLE": (41.51, -81.70), "DAL": (32.75, -97.09),
    "DEN": (39.74, -105.02), "DET": (42.34, -83.05), "GB": (44.50, -88.06),
    "HOU": (29.68, -95.41), "IND": (39.76, -86.16), "JAX": (30.32, -81.64),
    "KC": (39.05, -94.48), "LV": (36.09, -115.18), "LAC": (33.95, -118.34),
    "LA": (33.95, -118.34), "MIA": (25.96, -80.24), "MIN": (44.97, -93.26),
    "NE": (42.09, -71.26), "NO": (29.95, -90.08), "NYG": (40.81, -74.07),
    "NYJ": (40.81, -74.07), "PHI": (39.90, -75.17), "PIT": (40.45, -80.02),
    "SF": (37.40, -121.97), "SEA": (47.60, -122.33), "TB": (27.98, -82.50),
    "TEN": (36.17, -86.77), "WAS": (38.91, -76.86),
}
FIELDS = [
    "event_id", "kickoff", "season", "week", "player_id", "player", "team",
    "opponent", "position", "stat", "market", "line", "odds", "projection",
    "edge_pct", "hit_probability", "role", "qb_status", "tier", "guardrails",
    "snap_share", "defense_rank", "result", "actual",
    "td_prob", "implied_prob", "prob_edge",
    "composite_score", "reason",
]
ET = pytz.timezone("America/New_York")


def now_utc():
    return datetime.now(timezone.utc)


def parse_time(value):
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(timezone.utc)


def target_game_date(kickoffs, now, today_scheduled=False):
    today = now.astimezone(ET).date()
    times = [parse_time(kickoff) for kickoff in kickoffs]
    if today_scheduled or any(kickoff.astimezone(ET).date() == today for kickoff in times):
        return today
    upcoming = [kickoff.astimezone(ET).date() for kickoff in times if kickoff > now]
    return min(upcoming) if upcoming else None


def normalized(value):
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", text.lower())


def get(url, **kwargs):
    response = requests.get(url, timeout=60, **kwargs)
    response.raise_for_status()
    return response


def available_optional_markets(event_id, key):
    data = get(ODDS_URL + f"/events/{event_id}/markets",
               params={"apiKey": key, "regions": "us"}).json()
    if not isinstance(data, dict) or not isinstance(data.get("bookmakers"), list):
        raise ValueError("Unexpected event markets response")
    return {market["key"] for book in data["bookmakers"] if book.get("key") == "fanduel"
            for market in book.get("markets", []) if market.get("key") in OPTIONAL_MARKETS}


def season_for(now):
    return now.year if now.month >= 9 else now.year - 1


def load_stats(season, prior_seasons=()):
    parts = []
    seasons = {season, *prior_seasons}
    try:
        response = get(STATS_URL)
        for chunk in pd.read_csv(io.BytesIO(response.content), chunksize=100000, low_memory=False):
            parts.append(chunk.loc[chunk["season"].isin(seasons)])
    except (requests.RequestException, ValueError):
        pass
    available = set(pd.concat(parts)["season"].unique()) if parts else set()
    for missing in seasons - available:
        try:
            weekly = pd.read_csv(io.BytesIO(get(WEEKLY_STATS_URL.format(season=missing)).content), low_memory=False)
            parts.append(weekly.rename(columns={"team": "recent_team"}))
        except (requests.RequestException, ValueError):
            if missing == season:
                raise ValueError(f"No player stats available for {season}") from None
    stats = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if stats.empty or not (stats["season"] == season).any():
        raise ValueError(f"No player stats available for {season}")
    stats = stats[stats["season_type"].isin(["REG", "POST"])].copy()
    for col in set(MARKETS.values()) | {"targets", "carries", "attempts"}:
        stats[col] = pd.to_numeric(stats[col], errors="coerce")
    for col in ("rushing_tds", "receiving_tds"):
        if col in stats:
            stats[col] = pd.to_numeric(stats[col], errors="coerce")
    return stats


def load_usage(season):
    columns = ["season_type", "week", "posteam", "qtr", "score_differential",
               "play_type", "yardline_100", "receiver_player_id", "rusher_player_id"]
    plays = pd.read_csv(io.BytesIO(get(PBP_URL.format(season=season)).content),
                        compression="gzip", usecols=columns, low_memory=False)
    plays = plays[plays["season_type"].isin(["REG", "POST"])]
    if plays.empty:
        raise ValueError("No current-season play-by-play data")
    neutral = plays[(plays["qtr"] <= 3) & (plays["score_differential"].abs() <= 7)
                    & plays["play_type"].isin(["pass", "run"])]
    rates = neutral.assign(is_pass=neutral["play_type"].eq("pass")).groupby("posteam")["is_pass"].mean().to_dict()
    red = plays[(plays["yardline_100"] <= 20) & plays["play_type"].isin(["pass", "run"])]
    counts = Counter()
    totals = Counter()
    for play in red.itertuples():
        player = play.receiver_player_id if play.play_type == "pass" else play.rusher_player_id
        if pd.notna(player) and pd.notna(play.posteam):
            counts[(play.posteam, player)] += 1
            totals[play.posteam] += 1
    shares = {key: count / totals[key[0]] for key, count in counts.items()}
    return rates, shares


def load_snaps(season):
    snap = pd.read_csv(io.BytesIO(get(SNAPS_URL.format(season=season)).content))
    snap["offense_pct"] = pd.to_numeric(snap["offense_pct"], errors="coerce")
    snap["name_key"] = snap["player"].map(normalized)
    return snap.groupby(["name_key", "team"])["offense_pct"].mean().to_dict()


def load_schedule(season, prior_seasons=()):
    schedule = pd.read_csv(io.BytesIO(get(SCHEDULE_URL).content), low_memory=False)
    return schedule.loc[schedule["season"].isin({season, *prior_seasons})].copy()


def injuries():
    data = get(INJURIES_URL).json()
    if not isinstance(data, dict) or not isinstance(data.get("injuries"), list):
        raise ValueError("Unexpected ESPN injury feed")
    blocked = set()
    for team in data["injuries"]:
        for item in team.get("injuries", []):
            status = normalized(item.get("status", ""))
            if status in {"out", "doubtful", "injuredreserve", "ir"}:
                athlete = item.get("athlete", {})
                name = athlete.get("displayName") or athlete.get("fullName")
                if name:
                    blocked.add(normalized(name))
    return blocked


def defense_factors(stats):
    # Sum all players of a position in each game, including multiple teammates.
    games = stats.groupby(["week", "season_type", "opponent_team", "position"], as_index=False)[
        list(set(MARKETS.values()))
    ].agg(lambda values: values.sum(min_count=len(values)))
    factors = {}
    for stat in set(MARKETS.values()):
        means = games.groupby(["position", "opponent_team"])[stat].mean()
        for (position, opponent), allowed in means.items():
            league = means.loc[position].mean()
            if league > 0 and pd.notna(allowed):
                factors[(position, opponent, stat)] = float(np.clip(allowed / league, .85, 1.15))
                factors[(position, opponent, stat, "rank")] = int(means.loc[position].rank(method="min").loc[opponent])
    return factors


def schedule_game(schedule, event):
    home, away = TEAMS.get(event.get("home_team")), TEAMS.get(event.get("away_team"))
    if not home or not away:
        return None
    games = schedule[(schedule.home_team == home) & (schedule.away_team == away)]
    event_date = parse_time(event["commence_time"]).date()
    games = games[games["gameday"].map(lambda x: abs((datetime.fromisoformat(str(x)).date() - event_date).days) <= 1)]
    return None if len(games) != 1 else games.iloc[0]


def wind_for(event, game):
    if game is None:
        return None
    roof = str(game.get("roof", "")).lower()
    if roof in {"dome", "closed"}:
        return 0.0
    if roof not in {"outdoors", "open"} or str(game.get("location", "")).lower() != "home":
        return None
    coords = COORDS.get(TEAMS.get(event["home_team"]))
    if not coords:
        return None
    kickoff = parse_time(event["commence_time"])
    data = get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": coords[0], "longitude": coords[1], "hourly": "wind_speed_10m",
        "wind_speed_unit": "mph", "timezone": "UTC", "forecast_days": 3,
    }).json()["hourly"]
    target = kickoff.replace(minute=0, second=0, microsecond=0)
    for stamp, value in zip(data["time"], data["wind_speed_10m"]):
        if parse_time(stamp + "+00:00") == target and value is not None:
            return float(value)
    return None


def player_roles(stats):
    players = []
    for player_id, history in stats.groupby("player_id"):
        history = history.sort_values(
            ["season", "season_type", "week"],
            key=lambda s: s.map({"REG": 0, "POST": 1}) if s.name == "season_type" else s,
        )
        latest = history.iloc[-1]
        position = latest["position"]
        if position not in {"WR", "RB", "TE"}:
            continue
        team_history = history[history["recent_team"] == latest["recent_team"]]
        volume = team_history["carries" if position == "RB" else "targets"].mean()
        players.append((latest["recent_team"], position, -volume, str(player_id), player_id))
    roles = {}
    counts = Counter()
    for team, position, _, _, player_id in sorted(players):
        counts[(team, position)] += 1
        rank = counts[(team, position)]
        if rank <= (2 if position == "WR" else 1):
            roles[player_id] = f"{position}{rank}"
    return roles


def quarterback_status(stats, game, team, injured=None):
    if game is None:
        return "UNKNOWN"
    side = "home" if team == game.get("home_team") else "away" if team == game.get("away_team") else None
    if side is None:
        return "UNKNOWN"
    scheduled_id = game.get(f"{side}_qb_id")
    scheduled_name = game.get(f"{side}_qb_name")
    qbs = stats[(stats["recent_team"] == team) & (stats["position"] == "QB")]
    if qbs.empty:
        return "UNKNOWN"
    attempts = qbs.groupby("player_id")["attempts"].sum()
    if attempts.empty or attempts.max() <= 0:
        return "UNKNOWN"
    leaders = set(attempts[attempts == attempts.max()].index)
    if pd.notna(scheduled_id) and str(scheduled_id).strip():
        matches = qbs[qbs["player_id"].astype(str) == str(scheduled_id)]
    elif pd.notna(scheduled_name) and str(scheduled_name).strip():
        matches = qbs[qbs["player_display_name"].map(normalized) == normalized(scheduled_name)]
    else:
        leader_names = set(qbs[qbs["player_id"].isin(leaders)]["player_display_name"].map(normalized))
        return "STARTER_OUT" if injured is not None and leader_names and leader_names <= injured else "UNKNOWN"
    ids = set(matches["player_id"])
    if len(ids) != 1:
        return "UNKNOWN"
    return "STARTER" if ids <= leaders else "BACKUP"


def projection(history, stat, opponent, game, team, wind, factors, role=None, qb_status="UNKNOWN"):
    season_avg = history[stat].mean()
    last4 = history.sort_values(["season_type", "week"], key=lambda s: s.map({"REG": 0, "POST": 1}) if s.name == "season_type" else s).tail(4)[stat].mean()
    position = history.iloc[-1]["position"]
    factor = factors.get((position, opponent, stat), 1.0)
    value = (.6 * season_avg + .4 * last4) * factor
    defense_rank = factors.get((position, opponent, stat, "rank"))
    if role and defense_rank is not None and defense_rank > 16 and stat in {"rushing_yards", "receiving_yards", "receptions"}:
        value *= 1.03
    spread = pd.to_numeric(game.get("spread_line"), errors="coerce") if game is not None else np.nan
    total = pd.to_numeric(game.get("total_line"), errors="coerce") if game is not None else np.nan
    # nflverse spread_line is positive when the home team is favored.
    team_spread = -spread if game is not None and team == game["home_team"] else spread
    signal = str(game.get("total_signal", "")).strip().lower() if game is not None else ""
    grinder = total <= 41
    shootout = not grinder and (total >= 47.5 or signal == "over")
    if not grinder and stat == "rushing_yards" and (team_spread <= -7 or (role and shootout)):
        value *= 1.07
    elif not grinder and stat in {"passing_yards", "receiving_yards", "receptions"} and (shootout or team_spread >= 6.5):
        value *= 1.07
    if grinder:
        value *= .93
    if stat == "passing_yards" and pd.notna(spread) and abs(spread) > 7.5:
        value *= .93
    if qb_status in {"BACKUP", "STARTER_OUT"}:
        value *= .93
    if wind is not None and wind >= 18 and stat in {"passing_yards", "receiving_yards", "receptions"}:
        value *= .88
    return float(value)


def hit_probability(history, stat, projected, line):
    values = history[stat].dropna()
    if values.empty:
        return 0.0
    # Shift the observed distribution to the matchup-adjusted projection;
    # a symmetric beta prior prevents small samples from implying certainty.
    adjusted = values + projected - values.mean()
    return float(((adjusted > line).sum() + 2) / (len(adjusted) + 4))


def lottery_line(row):
    return row.get("stat") in {"rushing_yards", "receiving_yards"} and float(row["line"]) >= 99.5


def recommendation_key(row):
    market = row.get("market", "")
    alternate = market.endswith("_alternate")
    preferred = not alternate or (
        row.get("role") in {"WR1", "WR2", "RB1", "TE1"}
        and row.get("stat") in {"rushing_yards", "receiving_yards"}
        and float(row["line"]) >= 49.5
    )
    return (-int(preferred), -float(row.get("hit_probability") or 0),
            -(float(row["projection"]) - float(row["line"])), str(row["player_id"]))


PRIMARY_ROLES = {"WR1", "TE1", "RB1"}
RECEIVING_STATS = {"receiving_yards", "receptions"}


def carry_share(stats, player_id, team, games=3):
    team_rows = stats[stats["recent_team"] == team]
    recent = team_rows[["season", "week"]].drop_duplicates().sort_values(["season", "week"]).tail(games)
    rows = team_rows.merge(recent, on=["season", "week"])
    if rows["carries"].isna().any():
        return None
    total = rows["carries"].sum()
    if total <= 0:
        return None
    return float(rows[rows["player_id"] == player_id]["carries"].sum() / total)


def target_share_rank(stats, player_id, team):
    rows = stats[stats["recent_team"] == team]
    if rows["targets"].isna().any():
        return None, None
    total = rows["targets"].sum()
    if total <= 0:
        return None, None
    by_player = rows.groupby("player_id")["targets"].sum().sort_values(ascending=False, kind="stable")
    mine = by_player.get(player_id, 0)
    return float(mine / total), int((by_player > mine).sum()) + 1


def usage_delta(stats, player_id, team, stat, defense_rank, usage):
    """Return a bounded model adjustment and its observed inputs."""
    parts = []
    missing = []
    team_rows = stats[stats["recent_team"] == team]
    if stat in {"receptions", ANYTIME_TD_STAT}:
        season_share, _ = target_share_rank(stats, player_id, team)
        weeks = team_rows[["season", "season_type", "week"]].drop_duplicates().sort_values(
            ["season", "season_type", "week"],
            key=lambda s: s.map({"REG": 0, "POST": 1}) if s.name == "season_type" else s).tail(5)
        recent = team_rows.merge(weeks, on=["season", "season_type", "week"])
        recent_share, _ = target_share_rank(recent, player_id, team)
        if season_share is not None and recent_share is not None:
            parts.append(("target share L5/season", (recent_share + season_share) / 2, .15))
        else:
            missing.append("target share")
        if usage is not None and any(key[0] == team for key in usage[1]):
            red_share = usage[1].get((team, player_id), 0.0)
            parts.append(("red-zone share", red_share, .15))
        else:
            missing.append("red-zone share")
    if stat in {"receptions", "passing_yards", "attempts", ANYTIME_TD_STAT}:
        if usage is not None and team in usage[0]:
            parts.append(("neutral pass rate", usage[0][team], .55))
        else:
            missing.append("neutral pass rate")
    if defense_rank not in (None, ""):
        parts.append(("defense rank", float(defense_rank) / 32, .5))
    else:
        missing.append("defense rank")
    delta = sum((value - baseline) * 100 for _, value, baseline in parts)
    labels = {"target share L5/season": "tgt share", "red-zone share": "red-zone",
              "neutral pass rate": "pass rate"}
    reason = "; ".join(
        f"def #{int(defense_rank)}" if name == "defense rank" else f"{value:.0%} {labels[name]}"
        for name, value, _ in parts) or "Usage data unavailable"
    if missing:
        missing_labels = {"target share": "tgt", "red-zone share": "red-zone",
                          "neutral pass rate": "pass", "defense rank": "def"}
        reason += "; missing " + "/".join(missing_labels[name] for name in missing)
    return float(np.clip(delta, -50, 50)), reason


def composite_score(probability, odds, delta):
    implied = implied_probability(odds)
    edge = (probability - implied) * 100
    edge_score = np.clip(50 + 2 * edge, 0, 100)
    matchup_score = np.clip(50 + delta, 0, 100)
    price_score = 100 * (1 - implied)
    return float(.4 * probability * 100 + .3 * edge_score + .15 * matchup_score + .15 * price_score)


def score_tier(score):
    if score >= 75:
        return "TOP PRIORITY"
    if score >= 65:
        return "STRONG LEAN"
    if score >= 58:
        return "LEAN"
    return "PASS"


def volume_ok(history, stats, snaps):
    position = history.iloc[-1]["position"]
    team = history.iloc[-1]["recent_team"]
    history = history[history["recent_team"] == team]
    snap = snaps.get((normalized(history.iloc[-1]["player_display_name"]), team))
    snap = float(snap) if snap is not None and pd.notna(snap) else None
    if position == "QB":
        attempts = history["attempts"]
        return attempts.notna().all() and attempts.mean() >= 15
    if position == "RB":
        touches = history[["carries", "receptions"]]
        return (snap is not None and snap >= .35) or (
            touches.notna().all().all() and touches.sum(axis=1).mean() >= 8)
    if position in {"WR", "TE"}:
        games = ["season", "season_type", "week"]
        played = history[games].drop_duplicates()
        if len(played) < 3:
            return False
        team_games = stats[stats["recent_team"] == team].merge(played, on=games)
        share, _ = target_share_rank(team_games, history.iloc[-1]["player_id"], team)
        return (share is not None and share >= .12) or (snap is not None and snap >= .55)
    return False


def evaluate_event(event, odds, stats, factors, game, injured, wind, snaps, now, usage=None):
    if parse_time(event["commence_time"]) <= now:
        return []
    teams = {TEAMS.get(event["home_team"]), TEAMS.get(event["away_team"])}
    roles = player_roles(stats)
    quarterbacks = {team: quarterback_status(stats, game, team, injured) for team in teams}
    players = {}
    for player_id, history in stats.groupby("player_id"):
        history = history.sort_values(
            ["season", "season_type", "week"],
            key=lambda s: s.map({"REG": 0, "POST": 1}) if s.name == "season_type" else s,
        )
        latest = history.iloc[-1]
        if latest["recent_team"] not in teams:
            continue
        key = normalized(latest["player_display_name"])
        players.setdefault(key, []).append((player_id, history))
    players = {key: matches for key, matches in players.items()
               if len(matches) == 1 and volume_ok(matches[0][1], stats, snaps)}
    rows = []
    for bookmaker in odds.get("bookmakers", []):
        if bookmaker.get("key") != "fanduel":
            continue
        for market in bookmaker.get("markets", []):
            market_key = market.get("key")
            stat = MARKETS.get(market_key) or OPTIONAL_MARKETS.get(market_key)
            if not stat:
                continue
            for offer in market.get("outcomes", []):
                if offer.get("name") != "Over":
                    continue
                matches = players.get(normalized(offer.get("description", "")), [])
                if len(matches) != 1:
                    continue
                try:
                    line, price = float(offer["point"]), int(offer["price"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not math.isfinite(line) or line <= 0 or not playable_price(price):
                    continue
                player_id, history = matches[0]
                player = history.iloc[-1]
                if stat not in history or history[stat].dropna().empty:
                    continue
                team = player["recent_team"]
                opponent = TEAMS[event["away_team"]] if team == TEAMS[event["home_team"]] else TEAMS[event["home_team"]]
                role = roles.get(player_id, "")
                qb_status = quarterbacks[team]
                projected = projection(history, stat, opponent, game, team, wind, factors, role, qb_status)
                edge = 100 * (projected / line - 1)
                probability = hit_probability(history, stat, projected, line)
                blocks = []
                if injured is None:
                    blocks.append("INJURY_UNKNOWN")
                elif normalized(player["player_display_name"]) in injured:
                    blocks.append("INJURY_OUT")
                if game is None:
                    blocks.append("MATCHUP_UNKNOWN")
                if wind is None and stat in {"passing_yards", "receiving_yards", "receptions"}:
                    blocks.append("WEATHER_UNKNOWN")
                flags = blocks + (["HIGH_WIND"] if wind is not None and wind >= 18 and stat in {"passing_yards", "receiving_yards", "receptions"} else [])
                rank = factors.get((player["position"], opponent, stat, "rank"), "")
                delta, reason = usage_delta(stats, player_id, team, stat, rank, usage)
                implied = implied_probability(price)
                score = round(composite_score(probability, price, delta), 2)
                row = {
                    "event_id": event["id"], "kickoff": event["commence_time"],
                    "season": int(game["season"]) if game is not None else int(player["season"]),
                    "week": int(game["week"]) if game is not None else "",
                    "player_id": player_id, "player": player["player_display_name"],
                    "team": team, "opponent": opponent, "position": player["position"],
                    "stat": stat, "market": market_key, "line": line, "odds": price,
                    "projection": round(projected, 2), "edge_pct": round(edge, 2),
                    "hit_probability": round(probability, 4), "role": role, "qb_status": qb_status,
                    "tier": score_tier(score), "guardrails": ";".join(flags),
                    "snap_share": round(snaps[(normalized(player["player_display_name"]), team)], 3) if (normalized(player["player_display_name"]), team) in snaps else "",
                    "defense_rank": rank,
                    "result": "PENDING", "actual": "",
                    "implied_prob": round(implied, 4), "prob_edge": round((probability - implied) * 100, 2),
                    "composite_score": score, "reason": reason,
                }
                rows.append(row)
    return rows + evaluate_anytime_td(
        event, odds, stats, players, roles, quarterbacks, game, injured, snaps, now, usage)


def playable_price(price):
    return MIN_ODDS <= price <= -100 or 100 <= price <= MAX_ODDS


def playable(row):
    """Whether a row may appear in a report table or parlay ticket."""
    if not playable_price(int(row["odds"])) or float(row["projection"]) <= float(row["line"]):
        return False
    # A touchdown projection can clear 0.5 while still losing to the price.
    return row.get("stat") != ANYTIME_TD_STAT or float(row["edge_pct"]) > 0


def implied_probability(odds):
    odds = int(odds)
    return abs(odds) / (abs(odds) + 100) if odds < 0 else 100 / (odds + 100)


def td_defense(stats):
    """Opponent TD-allowed rank to skill players (1 = fewest allowed), a red-zone/scoring defense proxy."""
    if not {"rushing_tds", "receiving_tds"} <= set(stats.columns):
        return {}
    tds = stats.assign(tds=stats["rushing_tds"] + stats["receiving_tds"])
    games = tds.groupby(["season", "week", "season_type", "opponent_team"], as_index=False)["tds"].agg(
        lambda values: values.sum(min_count=len(values)))
    means = games.groupby("opponent_team")["tds"].mean()
    if means.empty or means.mean() <= 0:
        return {}
    ranks = means.rank(method="min")
    return {team: (float(np.clip(value / means.mean(), .85, 1.15)), int(ranks[team]))
            for team, value in means.items() if pd.notna(value)}


def team_implied_total(game, team):
    if game is None:
        return None
    spread = pd.to_numeric(game.get("spread_line"), errors="coerce")
    total = pd.to_numeric(game.get("total_line"), errors="coerce")
    if pd.isna(spread) or pd.isna(total):
        return None
    # nflverse spread_line is positive when the home team is favored.
    team_spread = -spread if team == game["home_team"] else spread
    return float((total - team_spread) / 2)


def td_probability(history, stats, player_id, team, implied_total, defense):
    """Return (td_prob, expected_tds, rushing_tds_per_game) for an anytime TD."""
    games = max(len(history), 1)
    scored = history["rushing_tds"] + history["receiving_tds"]
    recent = scored.tail(4)
    rate = .6 * scored.sum() / games + .4 * recent.mean()
    carries = carry_share(stats, player_id, team)
    targets, _ = target_share_rank(stats, player_id, team)
    shares = [share for share in (carries, targets) if share is not None]
    usage_factor = float(np.clip(1 + 1.5 * (max(shares) - .15), .8, 1.4)) if shares else 1.0
    total_factor = float(np.clip(implied_total / 22.5, .8, 1.25)) if implied_total else 1.0
    expected = rate * usage_factor * total_factor * defense[0]
    return float(1 - math.exp(-expected)), float(expected), float(history["rushing_tds"].sum() / games)


def evaluate_anytime_td(event, odds, stats, players, roles, quarterbacks, game, injured, snaps, now, usage=None):
    if not {"rushing_tds", "receiving_tds"} <= set(stats.columns):
        return []
    defenses = td_defense(stats)
    best = {}
    for bookmaker in odds.get("bookmakers", []):
        if bookmaker.get("key") != "fanduel":
            continue
        for market in bookmaker.get("markets", []):
            if market.get("key") != ANYTIME_TD_MARKET:
                continue
            for offer in market.get("outcomes", []):
                if offer.get("name") not in {"Yes", "Over"} or offer.get("point", .5) not in (.5, None):
                    continue
                matches = players.get(normalized(offer.get("description", "")), [])
                if len(matches) != 1:
                    continue
                try:
                    price = int(offer["price"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not playable_price(price):
                    continue
                player_id, history = matches[0]
                if best.get(player_id, (None, -10**9))[1] >= price:
                    continue
                best[player_id] = (matches[0], price)
    rows = []
    for player_id, ((_, history), price) in best.items():
        player = history.iloc[-1]
        position, team = player["position"], player["recent_team"]
        if position not in {"QB", "RB", "WR", "TE"}:
            continue
        if history[["rushing_tds", "receiving_tds"]].isna().any().any():
            continue
        opponent = TEAMS[event["away_team"]] if team == TEAMS[event["home_team"]] else TEAMS[event["home_team"]]
        defense = defenses.get(opponent, (1.0, None))
        td_prob, expected, _ = td_probability(
            history, stats, player_id, team, team_implied_total(game, team), defense)
        snap = snaps.get((normalized(player["player_display_name"]), team))
        implied = implied_probability(price)
        prob_edge = (td_prob - implied) * 100
        blocks = []
        if injured is None:
            blocks.append("INJURY_UNKNOWN")
        elif normalized(player["player_display_name"]) in injured:
            blocks.append("INJURY_OUT")
        if game is None:
            blocks.append("MATCHUP_UNKNOWN")
        if parse_time(event["commence_time"]) <= now:
            blocks.append("GAME_LOCK")
        delta, reason = usage_delta(stats, player_id, team, ANYTIME_TD_STAT, defense[1], usage)
        score = round(composite_score(td_prob, price, delta), 2)
        rows.append({
            "event_id": event["id"], "kickoff": event["commence_time"],
            "season": int(game["season"]) if game is not None else int(player["season"]),
            "week": int(game["week"]) if game is not None else "",
            "player_id": player_id, "player": player["player_display_name"],
            "team": team, "opponent": opponent, "position": position,
            "stat": ANYTIME_TD_STAT, "market": ANYTIME_TD_MARKET, "line": 0.5, "odds": price,
            "projection": round(expected, 3), "edge_pct": round(prob_edge, 2),
            "hit_probability": round(td_prob, 4), "role": roles.get(player_id, ""),
            "qb_status": quarterbacks[team], "tier": score_tier(score),
            "guardrails": ";".join(blocks),
            "snap_share": round(snap, 3) if snap is not None else "",
            "defense_rank": defense[1] or "", "result": "PENDING", "actual": "",
            "td_prob": round(td_prob, 4), "implied_prob": round(implied, 4), "prob_edge": round(prob_edge, 2),
            "composite_score": score, "reason": reason,
        })
    return rows


def is_pass_catcher(row):
    position = row.get("position")
    return position in {"WR", "TE"} or (position == "RB" and row.get("stat") in RECEIVING_STATS)


def pool_key(row):
    return (-float(row.get("hit_probability") or 0), -float(row.get("edge_pct") or 0), str(row["player_id"]))


def best_player_markets(rows):
    best = {}
    for row in rows:
        key = (row["player_id"], row.get("stat"))
        if key not in best or float(row.get("composite_score") or 0) > float(best[key].get("composite_score") or 0):
            best[key] = row
    return list(best.values())


def candidate_pool(rows, now):
    slate = target_game_date((r["kickoff"] for r in rows), now)
    return sorted(
        (r for r in best_player_markets(r for r in rows if parse_time(r["kickoff"]) > now and playable(r))
         if r["tier"] in {"TOP PRIORITY", "STRONG LEAN", "LEAN"}
         and (r.get("stat") == ANYTIME_TD_STAT or (
             not lottery_line(r)
             and (r.get("position") not in {"WR", "TE", "RB"} or r.get("role") in PRIMARY_ROLES)))
         and parse_time(r["kickoff"]) > now and parse_time(r["kickoff"]).astimezone(ET).date() == slate),
        key=pool_key,
    )


def build_tickets(rows, now):
    """Return (target_size, ticket) pairs; ticket may be shorter than target on small slates."""
    by_player = {}
    for row in candidate_pool(rows, now):
        by_player.setdefault(row["player_id"], []).append(row)
    ranked = sorted(by_player, key=lambda pid: pool_key(by_player[pid][0]))
    distinct = len(ranked)
    max_uses = 1 if distinct >= 18 else 2
    uses, stats_used, tickets = Counter(), {}, []
    for size in (5, 6, 7):
        legs = min(size, distinct)
        if legs < 3:
            continue
        td_cap = 2 if size == 6 else legs
        ticket, tds = [], 0
        # Fresh players first, then reused ones, preserving hit-estimate rank.
        for pass_players in ([p for p in ranked if uses[p] == 0], [p for p in ranked if 0 < uses[p] < max_uses]):
            for pid in pass_players:
                if len(ticket) == legs:
                    break
                options = by_player[pid]
                row = next((r for r in options if r["stat"] not in stats_used.get(pid, set())), options[0])
                is_td = row["stat"] == ANYTIME_TD_STAT
                if is_td and tds >= td_cap:
                    row = next((r for r in options if r["stat"] != ANYTIME_TD_STAT
                                and r["stat"] not in stats_used.get(pid, set())), None) or \
                        next((r for r in options if r["stat"] != ANYTIME_TD_STAT), None)
                    if row is None:
                        continue
                    is_td = False
                ticket.append(row)
                tds += is_td
            if len(ticket) == legs:
                break
        if len(ticket) != legs:
            continue
        # Reject a ticket identical to an earlier one (possible on very small slates).
        ids = {r["player_id"] for r in ticket}
        if any(ids == {r["player_id"] for r in t} for _, t in tickets):
            continue
        for row in ticket:
            uses[row["player_id"]] += 1
            stats_used.setdefault(row["player_id"], set()).add(row["stat"])
        tickets.append((size, ticket))
    return tickets


def read_log():
    if not LOG.exists():
        return []
    with LOG.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def grade_log(rows, stats, schedule, now):
    for row in rows:
        if row.get("result") != "PENDING" or not row.get("week") or parse_time(row["kickoff"]) > now:
            continue
        game = schedule[(schedule["week"] == int(row["week"])) & (schedule["season"] == int(row["season"])) &
                        (((schedule["home_team"] == row["team"]) & (schedule["away_team"] == row["opponent"])) |
                         ((schedule["away_team"] == row["team"]) & (schedule["home_team"] == row["opponent"])))]
        if len(game) != 1 or pd.isna(game.iloc[0]["home_score"]) or pd.isna(game.iloc[0]["away_score"]):
            continue
        actual = stats[(stats["player_id"] == row["player_id"]) & (stats["season"] == int(row["season"])) &
                       (stats["week"] == int(row["week"])) & (stats["opponent_team"] == row["opponent"])]
        if len(actual) != 1:
            continue
        if row["stat"] == ANYTIME_TD_STAT:
            if actual[["rushing_tds", "receiving_tds"]].isna().any().any():
                continue
            value = float(actual.iloc[0]["rushing_tds"] + actual.iloc[0]["receiving_tds"])
            row["actual"] = value
            row["result"] = "WIN" if value > 0 else "LOSS"
            continue
        value, line = float(actual.iloc[0][row["stat"]]), float(row["line"])
        if not math.isfinite(value):
            continue
        row["actual"] = value
        row["result"] = "WIN" if value > line else "LOSS" if value < line else "PUSH"


def merge_log(old, new, now):
    # Preserve every distinct offered line/price and never rewrite a started game.
    def key(row):
        return (row["event_id"], row["player_id"], row["stat"], row["market"], str(float(row["line"])), str(int(row["odds"])))
    index = {key(row): row for row in old}
    for row in new:
        if parse_time(row["kickoff"]) <= now:
            continue
        existing = index.get(key(row))
        if existing is None:
            old.append(row)
            index[key(row)] = row
        elif parse_time(existing["kickoff"]) > now:
            existing.update(row)
    return old


def write_log(rows):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def table_row(cells):
    # <sub> is the only font shrinking GitHub Markdown allows in table cells.
    return " | ".join(f"<sub>{cell}</sub>" for cell in cells)


def fmt_player(name):
    first, _, last = " ".join(str(name).split()).partition(" ")
    return f"{first[0]}. {last}" if last else first


def fmt_leg(row):
    kickoff = parse_time(row["kickoff"]).astimezone(ET)
    when = f"{kickoff.month}/{kickoff.day} {kickoff.hour % 12 or 12}:{kickoff:%M}{'a' if kickoff.hour < 12 else 'p'}"
    name = fmt_player(row["player"]).replace("|", "\\|")
    is_td = row["stat"] == ANYTIME_TD_STAT
    prop = "Anytime TD" if is_td else f"O {float(row['line']):g} {STAT_LABELS.get(row['stat'], row['stat'])}"
    score = row.get("composite_score")
    # Truncate so a displayed score never crosses into a higher tier band.
    score = "—" if score in (None, "") else int(float(score))
    return table_row([
        when, f"{name} ({row['team']})", prop, f"{int(row['odds']):+d}",
        f"{float(row['projection']):.{2 if is_td else 1}f}", f"{float(row['edge_pct']):+.0f}%",
        f"{float(row['hit_probability']):.0%}", row.get("defense_rank") or "—", score,
        TIER_LABELS.get(row["tier"], row["tier"]), fmt_reason(row),
    ])


def fmt_reason(row):
    """Summarize usage (or warnings) and defense rank in at most REASON_WIDTH characters."""
    reason = str(row.get("reason") or "")
    flags = str(row.get("guardrails") or "").split(";")
    warnings = [label for flag, label in WARNING_LABELS.items() if flag in flags]
    if warnings:
        parts = warnings
    else:
        shares = [(int(value), label) for pattern, label in (("tgt share", "tgt"), ("red-zone", "RZ"))
                  for value in re.findall(rf"(\d+)% {pattern}", reason)]
        if shares:
            value, label = max(shares, key=lambda share: share[0])
            parts = [f"{value}% {label}"]
        else:
            parts = [f"{value}% pass" for value in re.findall(r"(\d+)% pass rate", reason)]
    text = ""
    for part in parts:
        candidate = f"{text},{part}" if text else part
        if len(candidate) <= REASON_WIDTH:
            text = candidate
    rank = re.search(r"def #(\d+)", reason)
    if rank:
        candidate = f"{text}; #{rank[1]}" if text else f"def #{rank[1]}"
        if len(candidate) <= REASON_WIDTH:
            text = candidate
    return html.escape(text or "—")


def render(rows, audit, now):
    rows = best_player_markets(r for r in rows if parse_time(r["kickoff"]) > now and playable(r))
    lines = ["# NFL Player Props", "", f"Updated: {now.astimezone(ET):%Y-%m-%d %I:%M %p %Z}", "",
             "## High-Probability 5-Leg, 6-Leg, and 7-Leg Prop Parlays", ""]
    header = [table_row("Kickoff Player Prop Odds Proj. Edge Hit Def Score Tier Reason".split()),
              "--- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---"]
    empty = table_row(["None"] + ["—"] * 10)
    tickets = dict(build_tickets(rows, now))
    available = len({r["player_id"] for r in candidate_pool(rows, now)})
    for size, name in [(5, "Core"), (6, "Matchup"), (7, "Max Payout")]:
        number = {5: 1, 6: 2, 7: 3}[size]
        if size not in tickets:
            lines += [f"### Ticket {number}: {size}-Leg {name}", "", "Not enough distinct qualifying players to fill this ticket.", ""]
            continue
        legs = len(tickets[size])
        label = f"Ticket {number}: {legs}-Leg {name}"
        if legs < size:
            label += f" (Small-Slate Fallback — {available} distinct players available)"
        lines += [f"### {label}", ""]
        lines += header
        lines += [fmt_leg(row)
                  for row in sorted(tickets[size], key=lambda r: r["kickoff"])]
        lines.append("")
    lines += ["## Top Individual Player Prop Plays", "",
              "Kickoff is Eastern. Tables group composite scores. Edge is projection vs. line. "
              "Reason: top usage share or warning, then opponent defense rank.", ""]
    for title, low, high in [("TOP PRIORITY Props (Composite Score >= 75)", 75, float("inf")),
                              ("STRONG LEAN Props (Composite Score 65–74)", 65, 75),
                              ("LEAN / Starter Value Props (Composite Score 58–64)", 58, 65)]:
        lines += [f"### {title}", ""] + header
        qualifying = sorted(
            (r for r in rows if r.get("stat") != ANYTIME_TD_STAT and low <= float(r.get("composite_score") or 0) < high
             and parse_time(r["kickoff"]) > now),
            key=lambda r: (parse_time(r["kickoff"]), -float(r.get("composite_score") or 0)))
        lines += [fmt_leg(row) for row in qualifying] or [empty]
        lines.append("")
    lines += ["", "### Anytime Touchdown Scorer Plays", "", "Proj. is expected touchdowns; Edge is probability vs. price.", ""] + header
    tds = sorted((r for r in rows if r.get("stat") == ANYTIME_TD_STAT and r["tier"] in {"LEAN", "STRONG LEAN", "TOP PRIORITY"}
                  and parse_time(r["kickoff"]) > now), key=lambda r: -float(r["prob_edge"]))
    lines += [fmt_leg(row) for row in tds] or [empty]
    lines += ["", "## Live Odds & API Credit Audit", ""]
    lines += [f"- {item}" for item in audit]
    lines += ["", "Projections are estimates, not guarantees. Only live, unlocked FanDuel overs are shown.", ""]
    return "\n".join(lines)


def main():
    now = now_utc()
    season = season_for(now)
    audit = []
    log = read_log()
    prior_seasons = {int(row["season"]) for row in log if row.get("result") == "PENDING" and row.get("season") and int(row["season"]) != season}
    try:
        all_stats = load_stats(season, prior_seasons)
        schedule = load_schedule(season, prior_seasons)
    except (requests.RequestException, ValueError, KeyError) as exc:
        print(f"Required nflverse data unavailable: {type(exc).__name__}", file=sys.stderr)
        return 1
    stats = all_stats[all_stats["season"] == season]
    grade_log(log, all_stats, schedule, now)
    try:
        snap = load_snaps(season)
    except (requests.RequestException, ValueError, KeyError):
        snap = {}
        audit.append("Snap counts unavailable; players must qualify on target share or touches instead.")
    try:
        injured = injuries()
    except (requests.RequestException, ValueError, KeyError):
        injured = None
        audit.append("ESPN injuries unavailable; injury status is unknown.")
    key = os.environ.get("ODDS_API_KEY")
    rows = []
    credits = {}
    event_calls = 0
    if not key:
        audit.append("ODDS_API_KEY missing; no live odds requested.")
    else:
        try:
            usage = load_usage(season)
        except (requests.RequestException, ValueError, KeyError, TypeError, OSError):
            usage = None
            audit.append("nflverse play-by-play unavailable; neutral pass rate and red-zone share omitted.")
        try:
            response = get(ODDS_URL + "/events", params={"apiKey": key})
            credits.update({k: response.headers[k] for k in ("x-requests-remaining", "x-requests-used", "x-requests-last") if k in response.headers})
            events = response.json()
            if not isinstance(events, list):
                raise ValueError("Unexpected events response")
            today = now.astimezone(ET).date()
            today_scheduled = schedule["gameday"].astype(str).eq(today.isoformat()).any()
            slate = target_game_date((event["commence_time"] for event in events), now, today_scheduled)
            audit.append(f"Target game date (Eastern): {slate or 'none available'}.")
            factors = defense_factors(stats)
            for event in events:
                current = now_utc()
                kickoff = parse_time(event["commence_time"])
                if kickoff <= current or kickoff.astimezone(ET).date() != slate:
                    continue
                game = schedule_game(schedule, event)
                if not TEAMS.get(event.get("home_team")) or not TEAMS.get(event.get("away_team")):
                    audit.append(f"Skipped unrecognized teams for event {event.get('id', '?')}.")
                    continue
                try:
                    wind = wind_for(event, game)
                except (requests.RequestException, ValueError, KeyError, TypeError):
                    wind = None
                if kickoff <= now_utc():
                    continue
                try:
                    optional_markets = available_optional_markets(event["id"], key)
                    missing = set(OPTIONAL_MARKETS) - optional_markets
                    if missing:
                        audit.append(f"FanDuel did not list {', '.join(sorted(missing))} for event {event['id']}.")
                except (requests.RequestException, ValueError, KeyError, TypeError):
                    optional_markets = set()
                    audit.append(f"Alternate reception/attempt market discovery unavailable for event {event.get('id', '?')}.")
                if kickoff <= now_utc():
                    continue
                event_calls += 1
                try:
                    response = get(ODDS_URL + f"/events/{event['id']}/odds", params={
                        "apiKey": key, "regions": "us", "bookmakers": "fanduel",
                        "markets": ",".join([*MARKETS, *sorted(optional_markets), ANYTIME_TD_MARKET]), "oddsFormat": "american",
                    })
                    credits.update({k: response.headers[k] for k in ("x-requests-remaining", "x-requests-used", "x-requests-last") if k in response.headers})
                    rows.extend(evaluate_event(event, response.json(), stats, factors, game, injured, wind, snap, now_utc(), usage))
                except (requests.RequestException, ValueError, KeyError, TypeError):
                    audit.append(f"Odds unavailable for event {event.get('id', '?')}.")
        except (requests.RequestException, ValueError, KeyError, TypeError):
            audit.append("The Odds API events request failed; no live odds available.")
    finish = now_utc()
    grade_log(log, all_stats, schedule, finish)
    write_log(merge_log(log, rows, finish))
    audit.append(f"Event odds requests: {event_calls}; only unlocked games on the target Eastern date were requested.")
    audit.append("API credits: " + (", ".join(f"{k}: {v}" for k, v in credits.items()) if credits else "not reported"))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(render(rows, audit, finish), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
