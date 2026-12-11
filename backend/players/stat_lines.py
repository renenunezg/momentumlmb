"""The season stat line on the LMB player cards: each player's regular-season LMB totals from the Stats API.

One query per group returns one row per player with his season totals across teams, regular season only, the
WAR ledger's scope. A complete season is fetched once and cached under cache/players/stat_lines/; an open one is
refetched on every call. FIP is put on the season's league ERA scale here, since the card has no league totals."""

from datetime import date

import pandas as pd

from backend.config import CACHE_DIR
from backend.prospects.lines import season_complete
from backend.statsapi.client import get
from backend.statsapi.league import LEAGUE_ID, sport_id_for

STAT_LINES_DIR = CACHE_DIR / "players" / "stat_lines"
PAGE = 2000
HITTING = {
    "gamesPlayed": "g",
    "plateAppearances": "pa",
    "atBats": "ab",
    "hits": "h",
    "doubles": "d2",
    "triples": "d3",
    "homeRuns": "hr",
    "runs": "r",
    "rbi": "rbi",
    "stolenBases": "sb",
    "caughtStealing": "cs",
    "baseOnBalls": "bb",
    "hitByPitch": "hbp",
    "strikeOuts": "so",
    "sacFlies": "sf",
}
PITCHING = {
    "gamesPitched": "g",
    "gamesStarted": "gs",
    "wins": "w",
    "losses": "l",
    "saves": "sv",
    "battersFaced": "bf",
    "outs": "outs",
    "hits": "h",
    "earnedRuns": "er",
    "homeRuns": "hr",
    "baseOnBalls": "bb",
    "hitBatsmen": "hbp",
    "strikeOuts": "so",
}
GROUPS = {"hitting": HITTING, "pitching": PITCHING}


def _fetch(season: int, group: str) -> pd.DataFrame:
    fields = GROUPS[group]
    rows, offset = [], 0
    while True:
        response = get(
            "/v1/stats",
            stats="season",
            group=group,
            sportId=sport_id_for(season),
            leagueId=LEAGUE_ID,
            season=str(season),
            playerPool="ALL",
            limit=PAGE,
            offset=offset,
        )
        stats = response.get("stats") or []
        splits = stats[0].get("splits", []) if stats else []
        for split in splits:
            stat = split.get("stat", {})
            rows.append(
                {"player": split["player"]["id"], **{col: int(stat.get(key) or 0) for key, col in fields.items()}}
            )
        if len(splits) < PAGE:
            break
        offset += PAGE
    frame = pd.DataFrame(rows, columns=["player", *fields.values()])
    if frame["player"].duplicated().any():
        raise RuntimeError(f"The Stats API listed a player twice in the {season} {group} lines")
    return frame


def load(season: int, group: str, today: date | None = None) -> pd.DataFrame:
    """One row per player for `season` and `group` ("hitting" or "pitching")."""
    if season == 2018:
        raise ValueError("2018 is two short LMB seasons; the cards cover 2021 on")
    today = today or date.today()
    path = STAT_LINES_DIR / f"{group}_{season}.parquet"
    if path.exists() and season_complete("lmb", season, today):
        return pd.read_parquet(path)
    frame = _fetch(season, group)
    if frame.empty:
        raise RuntimeError(f"No {season} LMB {group} lines from the Stats API")
    if season_complete("lmb", season, today):
        STAT_LINES_DIR.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
    return frame


def _with_fip(pitching: pd.DataFrame) -> pd.DataFrame:
    """FIP = (13 HR + 3 (BB + HBP) - 2 K) / IP plus the constant that sets the league's FIP equal to its ERA."""
    lg = pitching[["outs", "er", "hr", "bb", "hbp", "so"]].sum()
    if lg["outs"] <= 0:
        raise ValueError("The season's pitching lines record no outs")
    core = lambda f: (13 * f["hr"] + 3 * (f["bb"] + f["hbp"]) - 2 * f["so"]) / (f["outs"] / 3)  # noqa: E731
    constant = 27 * lg["er"] / lg["outs"] - core(lg)
    out = pitching.copy()
    ip = out["outs"] > 0
    out["fip"] = None
    out.loc[ip, "fip"] = (core(out[ip]) + constant).round(2)
    return out


def card_lines(player_ids: pd.Series, pitcher: pd.Series, season: int, today: date | None = None) -> pd.Series:
    """Each card's stat line as a dict (pitching for a pitcher card, else hitting), None when the Stats API lists no
    line for him; indexed like `player_ids`."""
    lines = {
        True: _with_fip(load(season, "pitching", today)).set_index("player"),
        False: load(season, "hitting", today).set_index("player"),
    }
    out = []
    for pid, is_pitcher in zip(player_ids.astype(int), pitcher.astype(bool), strict=True):
        table = lines[is_pitcher]
        out.append(None if pid not in table.index else {k: _plain(v) for k, v in table.loc[pid].items()})
    return pd.Series(out, index=player_ids.index, dtype=object)


def _plain(v):
    if v is None or pd.isna(v):
        return None
    return float(v) if isinstance(v, float) else int(v)
