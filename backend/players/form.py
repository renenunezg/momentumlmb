"""Form on the LMB player and prospect cards: a player's latest games against his own season, in runs per 100
plate appearances.

``form`` for a batter = run value per 100 plate appearances over his last 10 games minus the same rate over his
whole season. For a pitcher it is the run value he allowed per 100 batters faced, sign flipped so positive is a hot
stretch on every card: a starter over his last 3 appearances, a reliever over his last 5 or as many more as it takes
to reach 20 batters faced (the MLB rule; three relief outings are too few batters). A pitcher is a reliever when most
of his batters faced came in relief, the rule that sets SP or RP in the WAR ledger.

The run values are the WAR ledger's own (`value.pa_values`), park- and month-adjusted: a batter's plate appearance is
its outcome's linear weight (mean RE24 of that outcome in that season) minus the expected linear weight of an average
matchup in that season, month and park. A pitcher's is the same with balls in play at their expected value from
trajectory, spray angle and park (pitching variant A, the ledger's choice), so his fielders' plays stay out of his
form as they stay out of his WAR. The ledger's per-season centring is a constant per plate appearance, so it cancels
between the window and the season.

The season is the published table's season (the latest regular season) and the window is anchored on each player's
own latest games, so out of season the cards show how his season ended. Form is null when the player has no more
games than the window holds (the stretch would be his whole season) or no LMB plate appearance in that season.
Games are ordered by date, then by game_pk within a doubleheader. Form describes a stretch; it is not a forecast."""

import json

import numpy as np
import pandas as pd
from sqlalchemy import text

from backend.config import ARTIFACTS_DIR, DEVELOPMENT_SEASONS
from backend.players import fielding, value
from backend.players.context import context_probs
from backend.players.season import load_seasons

BATTER_GAMES = 10
STARTER_APPEARANCES = 3
RELIEVER_APPEARANCES = 5
RELIEVER_MIN_BF = 20
PER_PA_VARIANTS = ("a", "b")


def _ledger_variant() -> str:
    variant = json.loads((ARTIFACTS_DIR / "players" / "build.json").read_text())["pitching_variant"]
    if variant not in PER_PA_VARIANTS:
        raise ValueError(f"pitching variant {variant!r} has no per-PA run value; form needs one of {PER_PA_VARIANTS}")
    return variant


def plate_appearances(season: int) -> pd.DataFrame:
    """The regular season's plate appearances: (date, game_pk, batter, pitcher, start, bat_rv, pit_rv), with run
    values in batting-team runs against the park-and-month context. ``start`` marks the fielding team's first pitcher
    of the game. Seasons from the first development season on are loaded, as the ledger does, because the park term
    of a ball in play's expected value pools every season loaded."""
    s = load_seasons(list(range(DEVELOPMENT_SEASONS[0], season + 1)))
    pa = s.pa.sort_values(["game_pk", "at_bat_index"]).reset_index(drop=True)
    probs = context_probs(pa, season)
    bip = fielding.balls_in_play(pa, s.lw)
    bip["expected"] = fielding.expected_value(bip)
    v = value.pa_values(pa, s.lw, probs, bip.set_index("event_id")["expected"])
    fld_team = np.where(pa["half"] == "top", pa["home_team_id"], pa["away_team_id"])
    starter = pa.assign(fld_team=fld_team).groupby(["game_pk", "fld_team"])["pitcher"].transform("first")
    out = pd.DataFrame(
        {
            "date": pa["official_date"],
            "game_pk": pa["game_pk"],
            "batter": pa["batter"],
            "pitcher": pa["pitcher"],
            "start": (pa["pitcher"] == starter).to_numpy(),
            "bat_rv": (v["lw_value"] - v["ctx"]).to_numpy(),
            "pit_rv": (v[f"v_{_ledger_variant()}"] - v["ctx"]).to_numpy(),
        }
    )[(pa["season"] == season).to_numpy()]
    if out.empty:
        raise ValueError(f"No {season} regular-season plate appearances in the events cache")
    return out.reset_index(drop=True)


def _window(pas: pd.DataFrame, actor: str, rv: str, games: int, min_n: int, sign: float) -> pd.Series:
    """Form by player: his last ``games`` games, extended back until they hold ``min_n`` plate appearances, against
    his season. Players whose window would be his whole season are left out."""
    g = (
        pas.groupby([actor, "game_pk"])
        .agg(date=("date", "first"), n=(rv, "size"), rv=(rv, "sum"))
        .reset_index()
        .sort_values(["date", "game_pk"], ascending=False)
    )
    by = g.groupby(actor)
    g["back"] = by.cumcount()
    g["n_before"] = by["n"].cumsum() - g["n"]
    total = by[["n", "rv"]].sum().assign(games=by.size())
    in_window = g[(g["back"] < games) | (g["n_before"] < min_n)]
    win = in_window.groupby(actor)[["n", "rv"]].sum().assign(games=in_window.groupby(actor).size())
    win = win[win["games"] < total["games"].reindex(win.index)]
    rate = sign * 100 * (win["rv"] / win["n"] - (total["rv"] / total["n"]).reindex(win.index))
    rate.index = rate.index.astype("int64")
    return rate.round(1)


def form(pas: pd.DataFrame) -> pd.DataFrame:
    """Rows (player_id, role, form): batting form for every batter and pitching form for every pitcher, the window
    chosen by whether most of his batters faced came in relief."""
    bat = _window(pas, "batter", "bat_rv", BATTER_GAMES, 0, 1.0)
    bf = pas.groupby("pitcher")["start"].agg(["sum", "size"])
    relievers = set(bf.index[bf["sum"] < bf["size"] - bf["sum"]].astype("int64"))
    starters = _window(pas, "pitcher", "pit_rv", STARTER_APPEARANCES, 0, -1.0)
    rel = _window(pas, "pitcher", "pit_rv", RELIEVER_APPEARANCES, RELIEVER_MIN_BF, -1.0)
    pit = pd.concat([starters[~starters.index.isin(relievers)], rel[rel.index.isin(relievers)]])
    return pd.concat(
        [
            pd.DataFrame({"player_id": s.index, "role": role, "form": s.to_numpy()})
            for role, s in (("bat", bat), ("pit", pit))
        ],
        ignore_index=True,
    )


def card_form(player_ids: pd.Series, pitcher_card: pd.Series, values: pd.DataFrame) -> np.ndarray:
    """Each card's form by its role (pitching on a pitcher's card, batting on every other), NaN when he has none."""
    keys = pd.MultiIndex.from_arrays([player_ids.astype("int64"), np.where(pitcher_card, "pit", "bat")])
    return values.set_index(["player_id", "role"])["form"].reindex(keys).to_numpy()


# The published cards: (table, season column, pitcher-card expression).
CARD_TABLES = {
    "player_ratings": ("season", "pos IN ('SP', 'RP')"),
    "prospects": ("snapshot_season", "role = 'P'"),
}


def _changed(current: pd.Series, new: pd.Series) -> pd.Series:
    """The new values that differ from the published ones (NaN is a value to write: it clears a stale form)."""
    both_null = current.isna() & new.isna()
    return new[~both_null & ~np.isclose(current.fillna(np.inf), new.fillna(np.inf), rtol=0, atol=0.05)]


def refresh(write: bool) -> dict:
    """Recompute form for the rows already published in each card table and update only the rows whose value
    changed, one statement per table, so an unchanged board costs no write and no site revalidation."""
    from backend.db import get_engine

    report = {}
    values_by_season: dict[int, pd.DataFrame] = {}
    with get_engine().connect() as conn:
        live = {
            table: pd.read_sql(
                text(f"SELECT player_id, {col} AS season, {pitcher} AS pitcher_card, form FROM lmb.{table}"), conn
            )
            for table, (col, pitcher) in CARD_TABLES.items()
        }
    for table, rows in live.items():
        if rows.empty:
            report[table] = {"rows": 0}
            continue
        for season in rows["season"].unique():
            if int(season) not in values_by_season:
                values_by_season[int(season)] = form(plate_appearances(int(season)))
        new = pd.Series(np.nan, index=rows.index)
        for season, part in rows.groupby("season"):
            new[part.index] = card_form(part["player_id"], part["pitcher_card"], values_by_season[int(season)])
        updates = _changed(rows["form"].astype(float), new)
        report[table] = {"rows": len(rows), "with_form": int(new.notna().sum()), "changed": len(updates)}
        if write and not updates.empty:
            col = CARD_TABLES[table][0]
            payload = [
                {"player_id": int(rows.at[i, "player_id"]), "season": int(rows.at[i, "season"]),
                 "form": None if pd.isna(v) else float(v)}
                for i, v in updates.items()
            ]  # fmt: skip
            with get_engine().begin() as conn:
                conn.execute(
                    text(
                        f"UPDATE lmb.{table} t SET form = i.form "
                        "FROM json_to_recordset(CAST(:rows AS json)) "
                        "AS i(player_id integer, season smallint, form numeric) "
                        f"WHERE t.player_id = i.player_id AND t.{col} = i.season"
                    ),
                    {"rows": json.dumps(payload)},
                )
            report[table]["written"] = True
    return report
