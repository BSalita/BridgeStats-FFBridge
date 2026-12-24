"""Build FFBridge Club BridgeStats parquets from the simultaneous cache.

Runtime never calls Lancelot. This builder reads the existing
E:\\bridge\\data\\ffbridge cache (and optionally refreshes missing sessions
through the quality pipeline / mlBridge) then writes ACBL-shaped Club files.

Usage:
    python build_ffbridge_club_parquets.py --demo
    python build_ffbridge_club_parquets.py --source-dir E:\\bridge\\data\\ffbridge\\data
    python build_ffbridge_club_parquets.py --from-quality-cache --source-dir E:\\bridge\\data\\ffbridge\\data
    python build_ffbridge_club_parquets.py --training-parquet path\\to\\ffbridge_training_data_df.parquet
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import polars as pl

from bridgestatslib import (
    BOARD_RESULT_COLUMNS,
    LEAD_SCORE_DTYPES,
    BOARD_TYPED_COLUMNS,
    SC_BOARD_DTYPES,
    SC_HAND_DTYPES,
    HAND_RECORD_COLUMNS,
    resolve_data_path,
)

SEATS = ("N", "E", "S", "W")
PARTNER = {"N": "S", "S": "N", "E": "W", "W": "E"}
ON_LEAD = {"N": "E", "E": "S", "S": "W", "W": "N"}
NOT_ON_LEAD = {"N": "W", "E": "N", "S": "E", "W": "S"}

BOARD_FILENAME = "ffbridge_club_board_results_augmented.parquet"
HAND_FILENAME = "ffbridge_club_hand_records_augmented_narrow.parquet"
PLAYER_FILENAME = "ffbridge_player_info.parquet"
CLUB_FILENAME = "ffbridge_clubs.parquet"
FILE_IN_USE_WAIT_SECONDS = 60
CLUB_FRAGMENT_DIRNAME = "club_session_fragments"
SD_LEAD_CACHE_DIRNAME = "ffbridge_sd_lead_cache"
# Cross-section Lancelot rows trip convert_ffdf_lancelot_to_mldf. One session
# is not worth keeping the converter's same-section assert.
DROPPED_SESSION_IDS = {
    "124841": "cross-section home/away; omit from Club BridgeStats",
}


def _first_present(frame: pl.DataFrame, names: Sequence[str]) -> Optional[str]:
    for name in names:
        if name in frame.columns:
            return name
    return None


def _as_string(frame: pl.DataFrame, name: str) -> pl.Expr:
    return pl.col(name).cast(pl.Utf8)


def _as_date_expr(frame: pl.DataFrame, name: str) -> pl.Expr:
    dtype = frame.schema[name]
    if dtype == pl.Date:
        return pl.col(name)
    if dtype == pl.Datetime or getattr(dtype, "base_type", lambda: None)() == pl.Datetime:
        return pl.col(name).cast(pl.Date)
    return pl.col(name).cast(pl.Utf8).str.to_datetime(strict=False).cast(pl.Date)


def _with_dealer(frame: pl.DataFrame) -> pl.DataFrame:
    board_number = pl.col("Board").cast(pl.Int64, strict=False)
    dealer_from_board = (
        pl.when(board_number.is_null() | (board_number <= 0))
        .then(pl.lit(None, dtype=pl.Utf8))
        .when(((board_number - 1) % 4) == 0)
        .then(pl.lit("N"))
        .when(((board_number - 1) % 4) == 1)
        .then(pl.lit("E"))
        .when(((board_number - 1) % 4) == 2)
        .then(pl.lit("S"))
        .otherwise(pl.lit("W"))
    )
    if "Dealer" not in frame.columns:
        return frame.with_columns(dealer_from_board.alias("Dealer"))
    supplied_dealer = (
        pl.col("Dealer")
        .cast(pl.Utf8)
        .str.to_uppercase()
        .replace({"O": "W"})
    )
    return frame.with_columns(
        pl.when(supplied_dealer.is_in(SEATS))
        .then(supplied_dealer)
        .otherwise(dealer_from_board)
        .alias("Dealer")
    )


def _parse_session_date(payload: Mapping[str, Any]) -> Optional[datetime.date]:
    candidates: List[Any] = [payload.get("date"), payload.get("startDate")]
    candidates.extend(
        group_session.get("date")
        for group_session in payload.get("groupSessions") or []
        if isinstance(group_session, Mapping)
    )
    for candidate in candidates:
        if candidate in (None, ""):
            continue
        try:
            return datetime.datetime.fromisoformat(
                str(candidate).replace("Z", "+00:00")
            ).date()
        except ValueError:
            continue
    return None


def _parse_session_club(payload: Mapping[str, Any]) -> tuple[Optional[str], Optional[str]]:
    found: Dict[str, str] = {}
    for group_session in payload.get("groupSessions") or []:
        if not isinstance(group_session, Mapping):
            continue
        org = (
            ((group_session.get("group") or {}).get("phase") or {}).get("stade") or {}
        ).get("organization") or {}
        if not isinstance(org, Mapping):
            continue
        code = org.get("ffbCode")
        if not code:
            continue
        found[str(code)] = str(org.get("label") or org.get("name") or "")
    if len(found) != 1:
        return None, None
    code, name = next(iter(found.items()))
    return code, name


_PAIR_CLUB_SCHEMA = {"session_id": pl.Utf8, "_pair_a": pl.Utf8, "_pair_b": pl.Utf8, "_pair_club": pl.Utf8}


def _ranking_pair_clubs(source_dir: pathlib.Path, session_id: str) -> List[Tuple[str, str, str, str]]:
    """(session_id, smaller player id, larger player id, host club) per ranking entry.

    Simultaneous sessions (e.g. FESTIVAL DES SIMULTANÉS) are played across
    many clubs, so their session metadata has no club. Each ranking entry's
    ``simultaneousId`` is the club that pair played at (it matches the Elo
    results' club_id for 99.99% of pairs). Player ids are Lancelot
    ``migrationId``s, the ids the board rows use.
    """
    path = pathlib.Path(source_dir) / "results" / "sessions" / session_id / "ranking.json"
    if not path.is_file():
        return []
    entries = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for entry in entries if isinstance(entries, list) else []:
        club = entry.get("simultaneousId") if isinstance(entry, dict) else None
        team = entry.get("team") if isinstance(entry, dict) else None
        if club is None or not isinstance(team, dict):
            continue
        first, second = team.get("player1"), team.get("player2")
        if not (isinstance(first, dict) and isinstance(second, dict)):
            continue
        if first.get("migrationId") is None or second.get("migrationId") is None:
            continue
        a, b = str(first["migrationId"]), str(second["migrationId"])
        rows.append((session_id, min(a, b), max(a, b), str(club)))
    return rows


def load_simultaneous_pair_clubs(
    source_dir: pathlib.Path, session_ids: Sequence[str]
) -> pl.DataFrame:
    """Host club per (session, pair) for sessions whose metadata has no club.

    A pair listed twice with different clubs (rare) keeps its first entry.
    """
    with ThreadPoolExecutor(max_workers=16) as pool:
        parts = list(pool.map(lambda sid: _ranking_pair_clubs(source_dir, sid), session_ids))
    rows = [row for part in parts for row in part]
    return pl.DataFrame(rows, schema=_PAIR_CLUB_SCHEMA, orient="row").unique(
        subset=["session_id", "_pair_a", "_pair_b"], keep="first", maintain_order=True
    )


def fill_simultaneous_clubs(boards: pl.DataFrame, pair_clubs: pl.DataFrame) -> pl.DataFrame:
    """Fill a null Club from the NS pair's host club, else the EW pair's.

    Rows that already have a Club keep it. At one table both pairs play at the
    same club (they agree on 99.99% of rows where both are known).
    """
    if pair_clubs.height == 0 or "Club" not in boards.columns:
        return boards
    out = boards
    found = []
    for name, left, right in (("NS", "N", "S"), ("EW", "E", "W")):
        a, b = pl.col(f"Player_ID_{left}").cast(pl.Utf8), pl.col(f"Player_ID_{right}").cast(pl.Utf8)
        out = (
            out.with_columns(
                pl.col("session_id").cast(pl.Utf8),
                pl.min_horizontal(a, b).alias("_pair_a"),
                pl.max_horizontal(a, b).alias("_pair_b"),
            )
            .join(
                pair_clubs.rename({"_pair_club": f"_club_{name}"}),
                on=["session_id", "_pair_a", "_pair_b"],
                how="left",
                maintain_order="left",
            )
            .drop("_pair_a", "_pair_b")
        )
        found.append(f"_club_{name}")
    club = pl.col("Club").cast(pl.Utf8)
    return out.with_columns(
        pl.coalesce(pl.when(club == "").then(None).otherwise(club), *found).alias("Club")
    ).drop(found)


def load_session_lookup(source_dir: pathlib.Path) -> pl.DataFrame:
    """session_id -> Date / Club / club_name from Lancelot session metadata."""
    sessions_dir = pathlib.Path(source_dir) / "competitions" / "sessions"
    payloads: List[Tuple[str, Mapping[str, Any]]] = []
    if sessions_dir.is_dir():
        for path in sessions_dir.glob("*.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                payloads.append((path.stem, payload))
    return session_lookup_from_payloads(payloads)


def session_lookup_from_payloads(
    payloads: Iterable[Tuple[str, Mapping[str, Any]]],
) -> pl.DataFrame:
    """Session lookup from (file stem, session metadata payload) pairs."""
    rows: List[Dict[str, Any]] = []
    for stem, payload in payloads:
        club, name = _parse_session_club(payload)
        rows.append(
            {
                "session_id": str(payload.get("id") or stem),
                "Date": _parse_session_date(payload),
                "Club": club,
                "club_name": name,
            }
        )
    if not rows:
        return pl.DataFrame(
            {
                "session_id": [],
                "Date": [],
                "Club": [],
                "club_name": [],
            }
        ).with_columns(
            pl.col("Date").cast(pl.Date),
            pl.col("Club").cast(pl.Utf8),
            pl.col("club_name").cast(pl.Utf8),
        )
    return pl.DataFrame(rows).with_columns(
        pl.col("session_id").cast(pl.Utf8),
        pl.col("Date").cast(pl.Date),
        pl.col("Club").cast(pl.Utf8),
        pl.col("club_name").cast(pl.Utf8),
    )


def _prefer_lookup(
    frame: pl.DataFrame, meta: pl.DataFrame, columns: Mapping[str, str]
) -> pl.DataFrame:
    """Left-join ``meta`` on session_id; each frame column takes the lookup
    value when there is one and keeps its own value otherwise.

    ``columns`` maps a frame column to its ``meta`` column. Fragments already
    carry the lookup values (``_overlay_session_lookup``), so a session that is
    missing from the lookup, or has no Club there, must not lose its values here.
    Row order is kept: stage 5 hashes the train rows in order.
    """
    renamed = {source: f"_lookup_{target}" for target, source in columns.items()}
    out = frame.with_columns(pl.col("session_id").cast(pl.Utf8)).join(
        meta.select("session_id", *renamed).rename(renamed),
        on="session_id",
        how="left",
        maintain_order="left",
    )
    exprs = []
    for target in columns:
        lookup_value = pl.col(f"_lookup_{target}")
        if target in frame.columns:
            exprs.append(
                pl.coalesce(lookup_value, pl.col(target).cast(meta.schema[columns[target]]))
                .alias(target)
            )
        else:
            exprs.append(lookup_value.alias(target))
    return out.with_columns(exprs).drop([f"_lookup_{target}" for target in columns])


def _attach_board_lookup(boards: pl.DataFrame, lookup: pl.DataFrame) -> pl.DataFrame:
    # An empty Club in the lookup means "unknown", like null.
    meta = lookup.select(
        "session_id",
        "Date",
        pl.when(pl.col("Club") == "").then(None).otherwise(pl.col("Club")).alias("Club"),
    )
    out = _prefer_lookup(boards, meta, {"Date": "Date", "Club": "Club"})
    out = _with_dealer(out)
    return out.select(list(BOARD_RESULT_COLUMNS))


def _attach_hand_lookup(hands: pl.DataFrame, lookup: pl.DataFrame) -> pl.DataFrame:
    out = _prefer_lookup(hands, lookup, {"game_date": "Date"})
    return out.select(list(HAND_RECORD_COLUMNS))


def _clubs_from_lookup(lookup: pl.DataFrame) -> pl.DataFrame:
    return (
        lookup.select(
            pl.col("Club").alias("id"),
            pl.col("club_name").alias("name"),
        )
        .filter(pl.col("id").is_not_null() & (pl.col("id") != ""))
        .unique(subset=["id"], maintain_order=True)
    )


def _fill_player_clubs(players: pl.DataFrame, boards: pl.DataFrame) -> pl.DataFrame:
    if players.height == 0 or "Club" not in boards.columns:
        return players
    seats = []
    for seat in SEATS:
        col = f"Player_ID_{seat}"
        if col in boards.columns:
            seats.append(
                boards.select(
                    pl.col(col).cast(pl.Utf8).alias("player_id"),
                    pl.col("Club").cast(pl.Utf8).alias("club"),
                )
            )
    if not seats:
        return players
    mode = (
        pl.concat(seats, how="vertical")
        .filter(
            pl.col("player_id").is_not_null()
            & (pl.col("player_id") != "")
            & pl.col("club").is_not_null()
            & (pl.col("club") != "")
        )
        .group_by("player_id")
        # The most frequent club; on a tie, the smallest club code, so reruns agree.
        .agg(pl.col("club").mode().sort().first().alias("club"))
    )
    out = players.with_columns(pl.col("player_id").cast(pl.Utf8))
    if "club" in out.columns:
        out = out.drop("club")
    return out.join(mode, on="player_id", how="left", maintain_order="left").with_columns(
        pl.col("club").cast(pl.Utf8).fill_null("")
    )


def apply_session_lookup(
    boards: pl.DataFrame,
    hands: pl.DataFrame,
    players: pl.DataFrame,
    lookup: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    boards = _attach_board_lookup(boards, lookup)
    hands = _attach_hand_lookup(hands, lookup)
    players = _fill_player_clubs(players, boards)
    clubs = _clubs_from_lookup(lookup)
    if clubs.height == 0:
        clubs = map_clubs(boards)
    return boards, hands, players, clubs


def _matchpoint_against_field(
    frame: pl.DataFrame,
    *,
    value_col: str,
    field_col: str,
) -> pl.DataFrame:
    """Matchpoint `value_col` against the board's actual `field_col` scores."""
    if value_col not in frame.columns or field_col not in frame.columns:
        return frame
    unique_cols = ["session_id", "Board"]
    missing = [column for column in unique_cols if column not in frame.columns]
    if missing:
        return frame
    mp_col = f"MP_{value_col}"
    pct_col = f"{value_col}_Pct"
    drop_cols = [col for col in (mp_col, pct_col) if col in frame.columns]
    if drop_cols:
        frame = frame.drop(drop_cols)
    field_scores = (
        frame.select([*unique_cols, field_col])
        .unique()
        .group_by(unique_cols)
        .agg(pl.col(field_col).alias("_field_scores"))
    )
    lookup = (
        frame.select([*unique_cols, value_col])
        .unique()
        .join(field_scores, on=unique_cols, how="left")
        .explode("_field_scores", empty_as_null=True)
        .group_by([*unique_cols, value_col])
        .agg(
            (pl.col("_field_scores") < pl.col(value_col))
            .sum()
            .cast(pl.Float32)
            .alias("beats"),
            (pl.col("_field_scores") == pl.col(value_col))
            .sum()
            .cast(pl.Float32)
            .alias("ties"),
            pl.col("_field_scores").count().alias("total_comparisons"),
        )
        .with_columns(
            (pl.col("beats") + pl.col("ties") * 0.5).alias(mp_col),
            (
                (pl.col("beats") + pl.col("ties") * 0.5)
                / pl.when(pl.col("total_comparisons") >= 1)
                .then(pl.col("total_comparisons"))
                .otherwise(pl.lit(1))
            )
            .cast(pl.Float32)
            .alias(pct_col),
        )
        .select([*unique_cols, value_col, mp_col, pct_col])
    )
    return frame.join(lookup, on=[*unique_cols, value_col], how="left")


def _attach_mp_dd_pct_declarer(frame: pl.DataFrame) -> pl.DataFrame:
    """Set MP_DD_Pct_Declarer to matchpoints for DD tricks at the table contract."""
    if "DD_Score_Declarer" not in frame.columns:
        return frame
    if "Declarer_Direction" not in frame.columns and "Pair_Declarer_Direction" not in frame.columns:
        return frame
    work = frame
    if "Pair_Declarer_Direction" not in work.columns:
        work = work.with_columns(
            pl.when(pl.col("Declarer_Direction").is_in(["N", "S"]))
            .then(pl.lit("NS"))
            .when(pl.col("Declarer_Direction").is_in(["E", "W"]))
            .then(pl.lit("EW"))
            .otherwise(None)
            .alias("Pair_Declarer_Direction")
        )
    if "Score_NS" not in work.columns:
        if "Score_Declarer" not in work.columns:
            return frame
        work = work.with_columns(
            pl.when(pl.col("Pair_Declarer_Direction") == "NS")
            .then(pl.col("Score_Declarer"))
            .when(pl.col("Pair_Declarer_Direction") == "EW")
            .then(-pl.col("Score_Declarer"))
            .otherwise(None)
            .alias("Score_NS")
        )
    if "Score_EW" not in work.columns and "Score_NS" in work.columns:
        work = work.with_columns((-pl.col("Score_NS")).alias("Score_EW"))
    work = work.with_columns(
        pl.when(pl.col("Pair_Declarer_Direction") == "NS")
        .then(pl.col("DD_Score_Declarer"))
        .when(pl.col("Pair_Declarer_Direction") == "EW")
        .then(-pl.col("DD_Score_Declarer"))
        .otherwise(None)
        .alias("_DD_Score_NS"),
        pl.when(pl.col("Pair_Declarer_Direction") == "EW")
        .then(pl.col("DD_Score_Declarer"))
        .when(pl.col("Pair_Declarer_Direction") == "NS")
        .then(-pl.col("DD_Score_Declarer"))
        .otherwise(None)
        .alias("_DD_Score_EW"),
    )
    if work["_DD_Score_NS"].drop_nulls().is_empty():
        return frame
    work = _matchpoint_against_field(
        work, value_col="_DD_Score_NS", field_col="Score_NS"
    )
    work = _matchpoint_against_field(
        work, value_col="_DD_Score_EW", field_col="Score_EW"
    )
    if "_DD_Score_NS_Pct" not in work.columns:
        return frame
    return work.with_columns(
        pl.when(pl.col("Pair_Declarer_Direction") == "NS")
        .then(pl.col("_DD_Score_NS_Pct"))
        .when(pl.col("Pair_Declarer_Direction") == "EW")
        .then(pl.col("_DD_Score_EW_Pct"))
        .otherwise(None)
        .cast(pl.Float64)
        .alias("MP_DD_Pct_Declarer")
    )


def _seat_player_expr(direction_col: str, prefix: str) -> pl.Expr:
    expr = pl.lit(None, dtype=pl.Utf8)
    for seat in SEATS:
        col = f"{prefix}{seat}"
        expr = (
            pl.when(pl.col(direction_col) == seat)
            .then(pl.col(col).cast(pl.Utf8))
            .otherwise(expr)
        )
    return expr


def _declarer_id_from_seats(frame: pl.DataFrame) -> pl.DataFrame:
    """Replace compass letters and the '-' / '' placeholders in Declarer with the seat's player id."""
    stored = pl.col("Declarer").cast(pl.Utf8)
    compass = stored.is_null() | stored.is_in(["N", "E", "S", "W", "O", "-", ""])
    return frame.with_columns(
        pl.when(compass)
        .then(_seat_player_expr("Declarer_Direction", "Player_ID_"))
        .otherwise(stored)
        .alias("Declarer")
    )


def _name_declaring_seat(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        _seat_player_expr("Declarer_Direction", "Player_Name_").alias("Declarer_Name")
    )


def map_board_results(frame: pl.DataFrame) -> pl.DataFrame:
    """Normalize an augmented or raw FFBridge frame to Club board-result columns."""
    out = frame
    club_col = _first_present(out, ("Club", "club_code", "simultaneousId", "club"))
    if club_col and club_col != "Club":
        out = out.with_columns(_as_string(out, club_col).alias("Club"))
    elif "Club" in out.columns:
        out = out.with_columns(_as_string(out, "Club").alias("Club"))
    else:
        out = out.with_columns(pl.lit(None, dtype=pl.Utf8).alias("Club"))

    date_col = _first_present(out, ("Date", "game_date", "session_date"))
    if date_col:
        out = out.with_columns(_as_date_expr(out, date_col).alias("Date"))
    else:
        out = out.with_columns(pl.lit(None, dtype=pl.Date).alias("Date"))

    if "session_id" not in out.columns:
        out = out.with_columns(pl.lit("unknown").alias("session_id"))
    out = out.with_columns(pl.col("session_id").cast(pl.Utf8))

    if "Declarer_Direction" in out.columns:
        out = out.with_columns(
            pl.col("Declarer_Direction").cast(pl.Utf8).str.replace("O", "W")
        )
    else:
        out = out.with_columns(pl.lit(None, dtype=pl.Utf8).alias("Declarer_Direction"))

    for seat in SEATS:
        col = f"Player_ID_{seat}"
        if col not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.Utf8).alias(col))
        else:
            out = out.with_columns(pl.col(col).cast(pl.Utf8))

    if "Declarer" not in out.columns:
        out = out.with_columns(
            _seat_player_expr("Declarer_Direction", "Player_ID_").alias("Declarer")
        )
    else:
        out = _declarer_id_from_seats(out)

    if "Dummy" not in out.columns:
        dummy = pl.lit(None, dtype=pl.Utf8)
        for seat, partner in PARTNER.items():
            dummy = (
                pl.when(pl.col("Declarer_Direction") == seat)
                .then(pl.col(f"Player_ID_{partner}"))
                .otherwise(dummy)
            )
        out = out.with_columns(dummy.alias("Dummy"))
    if "OnLead" not in out.columns:
        onlead = pl.lit(None, dtype=pl.Utf8)
        for seat, left in ON_LEAD.items():
            onlead = (
                pl.when(pl.col("Declarer_Direction") == seat)
                .then(pl.col(f"Player_ID_{left}"))
                .otherwise(onlead)
            )
        out = out.with_columns(onlead.alias("OnLead"))
    if "NotOnLead" not in out.columns:
        right = pl.lit(None, dtype=pl.Utf8)
        for seat, opp in NOT_ON_LEAD.items():
            right = (
                pl.when(pl.col("Declarer_Direction") == seat)
                .then(pl.col(f"Player_ID_{opp}"))
                .otherwise(right)
            )
        out = out.with_columns(right.alias("NotOnLead"))

    for seat in SEATS:
        col = f"Player_Name_{seat}"
        if col not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.Utf8).alias(col))

    out = _name_declaring_seat(out)

    score_col = _first_present(out, ("Score_Declarer", "nsScore", "NS_Score"))
    if score_col == "Score_Declarer":
        pass
    elif score_col:
        ns = pl.col(score_col).cast(pl.Int64, strict=False)
        if "ewScore" in out.columns:
            ew = pl.col("ewScore").cast(pl.Int64, strict=False)
            out = out.with_columns(
                pl.when(pl.col("Declarer_Direction").is_in(["N", "S"]))
                .then(ns)
                .otherwise(ew)
                .alias("Score_Declarer")
            )
        else:
            out = out.with_columns(ns.alias("Score_Declarer"))
    else:
        out = out.with_columns(pl.lit(None, dtype=pl.Int64).alias("Score_Declarer"))

    numeric_defaults: Dict[str, Any] = {
        "ParScore": 0,
        "MP_Par_Pct_Declarer": 0.5,
        "DD_Tricks": 0,
        "Tricks": 0,
        "DD_Score_Declarer": 0,
        "MP_DD_Pct_Declarer": 0.5,
        "EV_Score_Declarer": 0,
        "EV_Max_Declarer": 0,
        "MP_EV_Pct_Declarer": 0.5,
        "MP_EV_Max_Pct_Declarer": 0.5,
        "Declarer_Pct": 0.5,
        "Board": 0,
        "Result": 0,
        "BidLvl": 0,
    }
    aliases = {
        "DD_Tricks": ("DD_Tricks", "DDTricks", "dd_tricks"),
        "Tricks": ("Tricks", "tricks", "ResultMade"),
        "ParScore": ("ParScore", "ParScore_NS", "par"),
        "DD_Score_Declarer": ("DD_Score_Declarer", "DDScore_Declarer", "DD_Score"),
        "Declarer_Pct": ("Declarer_Pct", "Percentage", "pct"),
        "Board": ("Board", "boardNumber", "board_id"),
        "Result": ("Result", "result"),
        "BidLvl": ("BidLvl", "bid_level"),
    }
    for dest, default in numeric_defaults.items():
        if dest in out.columns:
            continue
        src = _first_present(out, aliases.get(dest, (dest,)))
        if src:
            out = out.with_columns(pl.col(src).alias(dest))
        else:
            out = out.with_columns(pl.lit(default).alias(dest))
    if "Result" in out.columns:
        out = out.with_columns(
            pl.col("Result").cast(pl.Utf8).str.strip_chars().alias("Result")
        )
        out = out.with_columns(
            pl.when(pl.col("Result").is_in(["", "=", "0", "+0", "-0"]))
            .then(pl.lit(0, dtype=pl.Int32))
            .otherwise(
                pl.col("Result").str.replace(r"^\+", "").cast(pl.Int32, strict=False)
            )
            .alias("Result")
        )

    out = _with_dealer(out)

    string_defaults = {
        "Vul_Declarer": "None",
        "BidSuit": "N",
        "Dbl": "",
        "Vul": "None",
        "ContractType": "",
        "PBN": "",
        "HandRecordBoard": "",
    }
    string_aliases = {
        "PBN": ("PBN", "board_deal", "deal"),
        "HandRecordBoard": ("HandRecordBoard", "board_id", "Board"),
        "BidSuit": ("BidSuit",),
        "ContractType": ("ContractType",),
        "Vul": ("Vul", "Vulnerability"),
        "Vul_Declarer": ("Vul_Declarer",),
    }
    for dest, default in string_defaults.items():
        if dest in out.columns:
            if dest == "Vul_Declarer" and out.schema[dest] == pl.Boolean:
                out = out.with_columns(
                    pl.when(pl.col(dest))
                    .then(pl.lit("Y"))
                    .otherwise(pl.lit("N"))
                    .alias(dest)
                )
            continue
        src = _first_present(out, string_aliases.get(dest, (dest,)))
        if src:
            out = out.with_columns(pl.col(src).cast(pl.Utf8).alias(dest))
        else:
            out = out.with_columns(pl.lit(default).alias(dest))

    if "HandRecordBoard" in out.columns:
        out = out.with_columns(
            pl.when(pl.col("HandRecordBoard").cast(pl.Utf8).str.len_chars() == 0)
            .then(pl.col("session_id") + "_" + pl.col("Board").cast(pl.Utf8))
            .otherwise(pl.col("HandRecordBoard").cast(pl.Utf8))
            .alias("HandRecordBoard")
        )

    out = _attach_mp_dd_pct_declarer(out)

    selected = []
    for col in BOARD_RESULT_COLUMNS:
        dtype = BOARD_TYPED_COLUMNS.get(col)
        if col in out.columns:
            selected.append(pl.col(col) if dtype is None else pl.col(col).cast(dtype))
        else:
            selected.append(pl.lit(None, dtype=dtype).alias(col))
    return out.select(selected)


def map_hand_records(frame: pl.DataFrame) -> pl.DataFrame:
    out = frame
    if "PBN" not in out.columns:
        pbn = _first_present(out, ("board_deal", "deal"))
        if pbn:
            out = out.with_columns(pl.col(pbn).cast(pl.Utf8).alias("PBN"))
        else:
            return pl.DataFrame({col: [] for col in HAND_RECORD_COLUMNS})
    out = out.filter(
        pl.col("PBN").is_not_null() & (pl.col("PBN").cast(pl.Utf8).str.len_chars() > 0)
    )
    if "game_date" not in out.columns:
        date_col = _first_present(out, ("Date", "session_date"))
        if date_col:
            out = out.with_columns(pl.col(date_col).cast(pl.Date).alias("game_date"))
        else:
            out = out.with_columns(pl.lit(None, dtype=pl.Date).alias("game_date"))
    if "session_id" not in out.columns:
        out = out.with_columns(pl.lit("unknown").alias("session_id"))
    if "HandRecordBoard" not in out.columns:
        board = _first_present(out, ("Board", "board_id"))
        if board:
            out = out.with_columns(pl.col(board).cast(pl.Utf8).alias("HandRecordBoard"))
        else:
            out = out.with_columns(pl.lit("").alias("HandRecordBoard"))
    defaults: Dict[str, Any] = {
        "ParScore": 0,
        "CT_N_S": 0,
        "CT_N_H": 0,
        "CT_N_D": 0,
        "CT_N_C": 0,
        "CT_N_N": 0,
        "DD_N_C": 0,
        "DD_N_D": 0,
        "DD_N_H": 0,
        "DD_N_S": 0,
        "DD_N_N": 0,
        "SL_N_C": 0,
        "SL_N_D": 0,
        "SL_N_H": 0,
        "SL_N_S": 0,
        "SL_N_ML_SJ": 0,
        "HCP_NS": 0,
        "HCP_EW": 0,
        "HCP_N": 0,
        "HCP_E": 0,
        "HCP_S": 0,
        "HCP_W": 0,
        "QT_N": 0.0,
        "QT_E": 0.0,
        "QT_S": 0.0,
        "QT_W": 0.0,
        "QT_NS": 0.0,
        "QT_EW": 0.0,
        "DP_N": 0,
        "DP_N_C": 0,
        "DP_N_D": 0,
        "DP_N_H": 0,
        "DP_N_S": 0,
        "DP_NS": 0,
        "DP_EW": 0,
    }
    for col, default in defaults.items():
        if col not in out.columns:
            alias = _first_present(out, (col, col.replace("DD_N_", "DD_N_"), f"DD_{col[-1]}_{col.split('_')[-1]}" if False else col))
            if alias and alias != col:
                out = out.with_columns(pl.col(alias).alias(col))
            else:
                out = out.with_columns(pl.lit(default).alias(col))
    out = out.with_columns(
        pl.col(col).cast(dtype) if col in out.columns else pl.lit(None, dtype=dtype).alias(col)
        for col, dtype in SC_HAND_DTYPES.items()
    )
    out = out.unique(subset=["PBN"], maintain_order=True)
    return out.select(list(HAND_RECORD_COLUMNS))


def map_players(frame: pl.DataFrame) -> pl.DataFrame:
    """One row per player: the first row that player appears on, scanning
    seats N, E, S, W and then board rows in order, so the result does not
    depend on how Polars schedules the work.

    The display name splits at its first space into first and last name.
    """
    club_col = _first_present(frame, ("Club", "club_code", "club"))
    seats = []
    for seat in SEATS:
        id_col = f"Player_ID_{seat}"
        if id_col not in frame.columns:
            continue
        name_col = f"Player_Name_{seat}"
        seats.append(
            frame.select(
                pl.col(id_col).cast(pl.Utf8).alias("player_id"),
                (
                    pl.col(name_col).cast(pl.Utf8)
                    if name_col in frame.columns
                    else pl.lit("", dtype=pl.Utf8)
                ).alias("display_name"),
                (
                    pl.col(club_col).cast(pl.Utf8)
                    if club_col
                    else pl.lit("", dtype=pl.Utf8)
                ).alias("club"),
            )
        )
    schema = {"player_id": pl.Utf8, "first_name": pl.Utf8, "last_name": pl.Utf8, "club": pl.Utf8}
    if not seats:
        return pl.DataFrame(schema=schema)
    names = (
        pl.col("display_name").fill_null("").str.strip_chars().str.splitn(" ", 2)
    )
    return (
        pl.concat(seats, how="vertical")
        .filter(pl.col("player_id").is_not_null() & (pl.col("player_id") != ""))
        .unique(subset=["player_id"], keep="first", maintain_order=True)
        .select(
            "player_id",
            names.struct.field("field_0").fill_null("").alias("first_name"),
            names.struct.field("field_1").fill_null("").alias("last_name"),
            pl.col("club").fill_null("").alias("club"),
        )
    )


def map_clubs(frame: pl.DataFrame) -> pl.DataFrame:
    club_col = _first_present(frame, ("Club", "club_code", "club", "id"))
    name_col = _first_present(frame, ("club_name", "Club_Name", "name"))
    if not club_col:
        return pl.DataFrame({"id": [], "name": []})
    work = frame.select(
        [
            pl.col(club_col).cast(pl.Utf8).alias("id"),
            pl.col(name_col).cast(pl.Utf8).alias("name")
            if name_col
            else pl.lit("").alias("name"),
        ]
    ).filter(pl.col("id").is_not_null() & (pl.col("id") != ""))
    return work.unique(subset=["id"], maintain_order=True)


# The IMP scale ends at 24, stored as 0.24.
MAX_IMP_SCORE = 0.24


def _blank_scores_that_are_no_percentages(boards: pl.DataFrame) -> pl.DataFrame:
    """Empty Declarer_Pct in sessions scored in IMPs or not scored yet.

    FFBridge sends IMPs in the field of the percentages, and its label for the
    scoring is wrong or missing for some sessions. In a session scored in
    percentages some declarer always gets more than 24%.
    """
    best = pl.col("Declarer_Pct").max().over("session_id")
    return boards.with_columns(pl.when(best > MAX_IMP_SCORE).then(pl.col("Declarer_Pct")))


def write_outputs(
    output_dir: pathlib.Path,
    boards: pl.DataFrame,
    hands: pl.DataFrame,
    players: pl.DataFrame,
    clubs: pl.DataFrame,
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        BOARD_FILENAME: _blank_scores_that_are_no_percentages(boards),
        HAND_FILENAME: hands,
        PLAYER_FILENAME: players,
        CLUB_FILENAME: clubs,
    }
    written = {}
    for name, frame in paths.items():
        path = output_dir / name
        _atomic_write_parquet(frame, path)
        written[name] = str(path)
        print(f"[ffbridge-stats-builder] wrote {path} ({frame.height} rows)", flush=True)
    return written


def demo_frames() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    boards = pl.DataFrame(
        {
            "Club": ["750001", "750001"],
            "session_id": ["s1", "s1"],
            "Date": [datetime.date(2024, 1, 15), datetime.date(2024, 1, 15)],
            "Declarer_Direction": ["N", "S"],
            "Declarer": ["246273", "282839"],
            "Dummy": ["282839", "246273"],
            "OnLead": ["111111", "222222"],
            "NotOnLead": ["333333", "444444"],
            "Lead": ["SK", "D2"],
            "DD_Lead_Cost": pl.Series([0, 1], dtype=pl.UInt8),
            "Lead_Is_DD_Best": [True, False],
            "Declarer_Name": ["Robert", "Kerry"],
            "Player_ID_N": ["246273", "282839"],
            "Player_ID_E": ["111111", "222222"],
            "Player_ID_S": ["282839", "246273"],
            "Player_ID_W": ["333333", "444444"],
            "Player_Name_N": ["Robert Salita", "Kerry Flom"],
            "Player_Name_E": ["A East", "C East"],
            "Player_Name_S": ["Kerry Flom", "Robert Salita"],
            "Player_Name_W": ["B West", "D West"],
            "Vul_Declarer": ["None", "None"],
            "ParScore": [400, 400],
            "MP_Par_Pct_Declarer": [0.5, 0.5],
            "Score_Declarer": [420, -50],
            "DD_Tricks": [9, 9],
            "Tricks": [10, 8],
            "DD_Score_Declarer": [400, 400],
            "MP_DD_Pct_Declarer": [0.6, 0.4],
            "EV_Score_Declarer": [410, 390],
            "EV_Max_Declarer": [450, 450],
            "MP_EV_Pct_Declarer": [0.55, 0.45],
            "MP_EV_Max_Pct_Declarer": [0.7, 0.7],
            "Declarer_Pct": [0.6, 0.4],
            "HandRecordBoard": ["s1_1", "s1_1"],
            "Board": [1, 1],
            "Result": [1, -1],
            "BidLvl": [4, 4],
            "BidSuit": ["H", "H"],
            "Dbl": ["", ""],
            "Vul": ["None", "None"],
            "ContractType": ["game", "game"],
            "PBN": ["N:AKQxxx.xxx.xxx.xx E:...", "N:AKQxxx.xxx.xxx.xx E:..."],
        }
    ).with_columns(
        pl.lit(None, dtype=dtype).alias(col)
        for col, dtype in BOARD_TYPED_COLUMNS.items()
        if col.startswith("SD_Lead_") or col in SC_BOARD_DTYPES
    )
    hands = map_hand_records(boards.with_columns(pl.col("Date").alias("game_date")))
    players = pl.DataFrame(
        {
            "player_id": ["246273", "282839", "111111", "222222", "333333", "444444"],
            "first_name": ["Robert", "Kerry", "A", "C", "B", "D"],
            "last_name": ["Salita", "Flom", "East", "East", "West", "West"],
            "club": ["750001"] * 6,
        }
    )
    clubs = pl.DataFrame({"id": ["750001"], "name": ["Paris Bridge"]})
    return boards, hands, players, clubs


def build_from_frame(frame: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    boards = map_board_results(frame)
    hands = map_hand_records(frame if "PBN" in frame.columns or "board_deal" in frame.columns else boards)
    players = map_players(frame if any(f"Player_ID_{s}" in frame.columns for s in SEATS) else boards)
    clubs = map_clubs(frame if _first_present(frame, ("Club", "club_code", "club")) else boards)
    if players.height == 0:
        players = map_players(boards)
    if clubs.height == 0:
        clubs = map_clubs(boards)
    return boards, hands, players, clubs


def _load_training_or_augmented(path: pathlib.Path) -> pl.DataFrame:
    print(f"[ffbridge-stats-builder] reading {path}", flush=True)
    return pl.read_parquet(path)


def _fragment_paths(
    output_dir: pathlib.Path, session_id: str
) -> tuple[pathlib.Path, pathlib.Path]:
    root = pathlib.Path(output_dir) / CLUB_FRAGMENT_DIRNAME / session_id
    return root / "boards.parquet", root / "hands.parquet"


def _atomic_write_parquet(frame: pl.DataFrame, path: pathlib.Path) -> None:
    """Write beside the file, then swap: a stopped run leaves the old file whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.write_parquet(tmp)
    give_up = time.monotonic() + FILE_IN_USE_WAIT_SECONDS
    while True:
        try:
            tmp.replace(path)
            return
        except PermissionError:
            # Windows refuses the swap while a query is still reading the old file.
            if time.monotonic() > give_up:
                raise
            time.sleep(0.5)


def write_session_fragments(
    output_dir: pathlib.Path,
    session_id: str,
    boards: pl.DataFrame,
    hands: pl.DataFrame,
) -> tuple[pathlib.Path, pathlib.Path]:
    board_path, hand_path = _fragment_paths(output_dir, session_id)
    _atomic_write_parquet(boards, board_path)
    _atomic_write_parquet(hands, hand_path)
    return board_path, hand_path


def _concat_parquet_paths(paths: Sequence[pathlib.Path]) -> Optional[pl.DataFrame]:
    existing = [path for path in paths if path.is_file()]
    if not existing:
        return None
    if len(existing) == 1:
        return pl.read_parquet(existing[0])
    # Fragments were written across schema revisions (e.g. Vul_Declarer
    # Boolean vs String). scan_parquet(list) requires one schema.
    # Read eagerly, then concat once: a lazy concat of one scan per fragment
    # grows about quadratically with the fragment count (2,000 fragments:
    # 31.5s lazy vs 4.2s eager; all 7,301 took many minutes).
    with ThreadPoolExecutor(max_workers=16) as pool:
        frames = list(pool.map(pl.read_parquet, existing))
    return pl.concat(frames, how="diagonal_relaxed")


def _normalize_vul_declarer(frame: pl.DataFrame) -> pl.DataFrame:
    if "Vul_Declarer" not in frame.columns:
        return frame
    if frame.schema["Vul_Declarer"] == pl.Boolean:
        return frame.with_columns(
            pl.when(pl.col("Vul_Declarer"))
            .then(pl.lit("Y"))
            .otherwise(pl.lit("N"))
            .alias("Vul_Declarer")
        )
    text = pl.col("Vul_Declarer").cast(pl.Utf8).str.to_lowercase()
    return frame.with_columns(
        pl.when(text.is_in(["true", "1", "y"]))
        .then(pl.lit("Y"))
        .when(text.is_in(["false", "0", "n"]))
        .then(pl.lit("N"))
        .otherwise(pl.col("Vul_Declarer").cast(pl.Utf8))
        .alias("Vul_Declarer")
    )


def read_club_fragments(
    output_dir: pathlib.Path, session_ids: Iterable[str]
) -> tuple[Optional[pl.DataFrame], Optional[pl.DataFrame]]:
    board_paths = []
    hand_paths = []
    for session_id in session_ids:
        board_path, hand_path = _fragment_paths(output_dir, session_id)
        if board_path.is_file():
            board_paths.append(board_path)
        if hand_path.is_file():
            hand_paths.append(hand_path)
    boards = _concat_parquet_paths(board_paths)
    if boards is not None:
        boards = _name_declaring_seat(_declarer_id_from_seats(_normalize_vul_declarer(boards)))
    hands = _concat_parquet_paths(hand_paths)
    if hands is not None and "PBN" in hands.columns:
        hands = hands.unique(subset=["PBN"], maintain_order=True)
    return boards, hands


def _club_fragment_has_ev(boards: pl.DataFrame) -> bool:
    if "EV_Score_Declarer" not in boards.columns:
        return False
    values = boards["EV_Score_Declarer"].drop_nulls()
    return values.len() > 0 and bool((values != 0).any())


def _quality_unsupported_ids(source_dir: pathlib.Path) -> Dict[str, str]:
    metadata_path = pathlib.Path(source_dir).parent / "quality_cache" / (
        "ffbridge_quality_metadata.json"
    )
    if not metadata_path.is_file():
        return dict(DROPPED_SESSION_IDS)
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    skipped = dict(DROPPED_SESSION_IDS)
    skipped.update(
        {
            str(item["session_id"]): str(item.get("reason") or "unsupported by quality cache")
            for item in payload.get("unsupported_sessions") or []
            if item.get("session_id")
        }
    )
    return skipped


def _overlay_session_lookup(
    frame: pl.DataFrame, lookup: pl.DataFrame, session_id: str
) -> pl.DataFrame:
    meta = lookup.filter(pl.col("session_id") == str(session_id))
    if meta.height == 0:
        return frame
    rec = meta.row(0, named=True)
    overlays = []
    if rec.get("Date") is not None:
        overlays.append(pl.lit(rec["Date"]).alias("Date"))
    if rec.get("Club"):
        overlays.append(pl.lit(rec["Club"]).alias("Club"))
        overlays.append(pl.lit(rec.get("club_name") or "").alias("club_name"))
    if not overlays:
        return frame
    return frame.with_columns(*overlays)


def write_club_fragments_from_augmented(
    output_dir: pathlib.Path,
    session: Any,
    augmented: pl.DataFrame,
    lookup: pl.DataFrame,
) -> None:
    """Club boards/hands fragments for one augmented quality-pipeline session."""
    if "Date" not in augmented.columns and session.session_date:
        augmented = augmented.with_columns(pl.lit(session.session_date).alias("Date"))
    augmented = _overlay_session_lookup(augmented, lookup, session.session_id)
    boards, hands, _players, _clubs = build_from_frame(augmented)
    write_session_fragments(output_dir, session.session_id, boards, hands)


class ClubFragmentWriter:
    """Quality-pipeline session hook: write Club fragments from the augmented frame.

    Picklable, so quality worker processes can run it.
    """

    def __init__(self, output_dir: pathlib.Path, lookup: pl.DataFrame) -> None:
        self.output_dir = pathlib.Path(output_dir)
        self.lookup = lookup

    def __call__(self, session: Any, augmented: pl.DataFrame) -> None:
        if session.session_id in DROPPED_SESSION_IDS:
            return
        try:
            write_club_fragments_from_augmented(
                self.output_dir, session, augmented, self.lookup
            )
        except Exception as exc:
            print(
                f"[ffbridge-stats-builder] Club fragment failed for session "
                f"{session.session_id}: {type(exc).__name__}: {exc}",
                flush=True,
            )


def _club_fragment_is_current(
    board_path: pathlib.Path, hand_path: pathlib.Path, sd_lead_samples: int = 0, suitc: bool = False
) -> bool:
    if not _club_fragment_is_current_lead(board_path, hand_path, sd_lead_samples):
        return False
    if suitc:
        # Every declared board must carry the SuitC guess cost.
        if "SC_Guess_Declarer" not in pl.read_parquet_schema(board_path):
            return False
        board = pl.read_parquet(board_path, columns=["Declarer_Direction", "SC_Guess_Declarer"])
        return not board.select(
            (pl.col("Declarer_Direction").is_in(["N", "E", "S", "W"]) & pl.col("SC_Guess_Declarer").is_null()).any()
        ).item()
    return True


def _club_fragment_is_current_lead(
    board_path: pathlib.Path, hand_path: pathlib.Path, sd_lead_samples: int = 0
) -> bool:
    if not (board_path.is_file() and hand_path.is_file()):
        return False
    schema = pl.read_parquet_schema(board_path)
    # Fragments written before opening-lead scoring are rebuilt once.
    if "EV_Score_Declarer" not in schema or "DD_Lead_Cost" not in schema:
        return False
    if not _club_fragment_has_ev(pl.read_parquet(board_path, columns=["EV_Score_Declarer"])):
        return False
    if sd_lead_samples > 0:
        # Every DD-scored lead must carry an SD score at this sample count.
        if "SD_Lead_Samples" not in schema:
            return False
        lead = pl.read_parquet(board_path, columns=["DD_Lead_Cost", "SD_Lead_Samples"])
        return not lead.select(
            (
                pl.col("DD_Lead_Cost").is_not_null()
                & (pl.col("SD_Lead_Samples").is_null() | (pl.col("SD_Lead_Samples") != sd_lead_samples))
            ).any()
        ).item()
    return True


def _process_club_session(
    session: Any,
    *,
    source_dir: pathlib.Path,
    output_dir: pathlib.Path,
    lookup: pl.DataFrame,
    load_raw_session: Any,
    augment_raw_session: Any,
    hrs_cache: Optional[List[Any]] = None,
    cache_file_path: Optional[pathlib.Path] = None,
    sd_lead: Any = None,
    suitc: Any = None,
) -> Tuple[str, str, Optional[str]]:
    board_path, hand_path = _fragment_paths(output_dir, session.session_id)
    samples = sd_lead.samples if sd_lead is not None else 0
    if _club_fragment_is_current(board_path, hand_path, samples, suitc is not None):
        return session.session_id, "resume", None
    raw, _unmapped = load_raw_session(source_dir, session)
    if "Date" not in raw.columns and session.session_date:
        raw = raw.with_columns(pl.lit(session.session_date).alias("Date"))
    augmented = augment_raw_session(
        raw,
        hrs_cache=hrs_cache,
        cache_file_path=cache_file_path,
        sd_lead=sd_lead,
        suitc=suitc,
    )
    del raw
    write_club_fragments_from_augmented(output_dir, session, augmented, lookup)
    return session.session_id, "augment", None


CLUB_MANIFEST_FILENAME = "ffbridge_club_manifest.json"


def _club_outputs_are_current(
    output_dir: pathlib.Path, candidate_ids: Sequence[str], sd_lead_samples: int = 0, suitc: bool = False
) -> Tuple[bool, str]:
    """Outputs are current when built from these candidates and no fragment changed since.

    Checks the kept sessions' fragments, and the fragments of candidates the
    last build skipped: a skipped session whose fragment was written after the
    build (for example by the quality builder's hook) must be picked up.
    Existence alone is not enough, or a session that keeps failing would force
    a rebuild every run.
    """
    manifest_path = output_dir / CLUB_MANIFEST_FILENAME
    board_output = output_dir / BOARD_FILENAME
    if not manifest_path.is_file() or not board_output.is_file():
        return False, "manifest or board output missing"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["candidates"] != list(candidate_ids):
        return False, "candidate sessions changed"
    if manifest.get("sd_lead_samples", 0) != sd_lead_samples:
        return False, f"SD lead samples changed to {sd_lead_samples}"
    if manifest.get("suitc", False) != suitc:
        return False, f"SuitC columns turned {'on' if suitc else 'off'}"
    built_at = board_output.stat().st_mtime
    for session_id in manifest["kept"]:
        for path in _fragment_paths(output_dir, session_id):
            if not path.is_file():
                return False, f"fragment missing for session {session_id}"
            if path.stat().st_mtime > built_at:
                return False, f"fragment newer than outputs for session {session_id}"
    kept = set(manifest["kept"])
    for session_id in candidate_ids:
        if session_id in kept:
            continue
        board_path, _hand_path = _fragment_paths(output_dir, session_id)
        if board_path.is_file() and board_path.stat().st_mtime > built_at:
            return False, f"fragment written for skipped session {session_id}"
    return True, f"{len(manifest['kept'])} session fragments unchanged since last build"


def _try_write_from_quality_cache(
    source_dir: pathlib.Path,
    output_dir: pathlib.Path,
    limit: Optional[int],
    workers: int = 8,
    if_stale: bool = False,
    sd_lead_samples: int = 0,
    suitc: bool = False,
) -> Optional[Dict[str, str]]:
    """Augment one session at a time and persist slim Club fragments.

    ``sd_lead_samples`` > 0 adds the single-dummy lead score; solved positions
    are kept in ``output_dir/ffbridge_sd_lead_cache``. ``suitc`` adds the SC_*
    SuitC columns (shared SuitC cache, SUITC_CACHE_DIR).

    Holding every mlBridge frame until a final concat OOMs on the full
    historical cache. Fragments also let a rerun resume after a crash;
    the quality builder writes most of them already (ClubFragmentWriter).
    Sessions already marked unusable by the quality cache are skipped
    without reloading their team JSON. With ``if_stale``, nothing is
    rewritten when the candidates and their fragments are unchanged.
    """
    elo_dir = pathlib.Path(__file__).resolve().parent.parent / "elo"
    if str(elo_dir) not in sys.path:
        sys.path.insert(0, str(elo_dir))
    try:
        from ffbridge_quality_pipeline import (  # type: ignore
            audit_historical_cache,
            augment_raw_session,
            default_audit_manifest_path,
            default_hrs_cache_path,
            load_hrs_cache,
            load_raw_session,
            make_sd_lead_cache,
            make_suitc_cache,
        )
    except Exception as exc:
        print(f"[ffbridge-stats-builder] quality pipeline unavailable: {exc}", flush=True)
        return None
    try:
        audit = audit_historical_cache(
            source_dir, manifest_path=default_audit_manifest_path(source_dir)
        )
    except Exception as exc:
        print(f"[ffbridge-stats-builder] cache audit failed: {exc}", flush=True)
        return None
    unsupported = _quality_unsupported_ids(source_dir)
    complete = [session for session in audit.sessions if session.complete]
    skipped_known = [session for session in complete if session.session_id in unsupported]
    complete = [
        session for session in complete if session.session_id not in unsupported
    ]
    if skipped_known:
        print(
            f"[ffbridge-stats-builder] skipping {len(skipped_known)} sessions "
            "already marked unusable by the quality cache",
            flush=True,
        )
    if limit:
        complete = complete[:limit]
    if workers < 1:
        raise ValueError("workers must be at least 1")
    candidate_ids = [session.session_id for session in complete]
    if if_stale:
        current, reason = _club_outputs_are_current(output_dir, candidate_ids, sd_lead_samples, suitc)
        if current:
            print(f"[ffbridge-stats-builder] {reason}; skipping", flush=True)
            return {
                name: str(output_dir / name)
                for name in (BOARD_FILENAME, HAND_FILENAME, PLAYER_FILENAME, CLUB_FILENAME)
            }
        print(f"[ffbridge-stats-builder] rebuilding: {reason}", flush=True)
    cache_file_path = default_hrs_cache_path(source_dir)
    hrs_cache: List[Any] = [load_hrs_cache(cache_file_path)]
    sd_lead = (
        make_sd_lead_cache(sd_lead_samples, output_dir / SD_LEAD_CACHE_DIRNAME)
        if sd_lead_samples > 0
        else None
    )
    suitc_cache = make_suitc_cache() if suitc else None
    if suitc_cache is not None:
        print(f"[ffbridge-stats-builder] SuitC columns on: cache {suitc_cache.directory}", flush=True)
    print(
        f"[ffbridge-stats-builder] checking {len(complete)} cached sessions "
        f"({workers} worker(s)); SD cache {cache_file_path}; "
        f"SD lead {'off' if sd_lead is None else f'{sd_lead_samples} samples, {sd_lead.directory}'}",
        flush=True,
    )
    lookup = load_session_lookup(source_dir)
    kept_ids: List[str] = []
    counts = {"resume": 0, "augment": 0, "skip": 0}
    from tqdm import tqdm

    def _record(
        session_id: str,
        status: str,
        error: Optional[str],
        index: int,
        total: int,
    ) -> None:
        if error is not None:
            counts["skip"] += 1
            print(
                f"[ffbridge-stats-builder] skip session {session_id}: {error}",
                flush=True,
            )
            return
        kept_ids.append(session_id)
        counts[status] += 1
        if status != "resume":
            print(
                f"[ffbridge-stats-builder] {index}/{total} session {session_id} {status}",
                flush=True,
            )

    if workers == 1:
        iterator = tqdm(complete, desc="Club sessions")
        for index, session in enumerate(iterator, start=1):
            try:
                session_id, status, error = _process_club_session(
                    session,
                    source_dir=source_dir,
                    output_dir=output_dir,
                    lookup=lookup,
                    load_raw_session=load_raw_session,
                    augment_raw_session=augment_raw_session,
                    hrs_cache=hrs_cache,
                    cache_file_path=cache_file_path,
                    sd_lead=sd_lead,
                    suitc=suitc_cache,
                )
            except Exception as exc:
                session_id, status, error = session.session_id, "skip", str(exc)
            _record(session_id, status, error, index, len(complete))
            if index % 50 == 0:
                gc.collect()
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _process_club_session,
                    session,
                    source_dir=source_dir,
                    output_dir=output_dir,
                    lookup=lookup,
                    load_raw_session=load_raw_session,
                    augment_raw_session=augment_raw_session,
                    hrs_cache=hrs_cache,
                    cache_file_path=cache_file_path,
                    sd_lead=sd_lead,
                    suitc=suitc_cache,
                ): session
                for session in complete
            }
            done = 0
            for future in tqdm(
                as_completed(futures), total=len(futures), desc="Club sessions"
            ):
                session = futures[future]
                done += 1
                try:
                    session_id, status, error = future.result()
                except Exception as exc:
                    session_id, status, error = session.session_id, "skip", str(exc)
                _record(session_id, status, error, done, len(complete))
                if done % 50 == 0:
                    gc.collect()
    if sd_lead is not None:
        sd_lead.flush()
    print(
        f"[ffbridge-stats-builder] {counts['resume']} fragments reused, "
        f"{counts['augment']} sessions augmented, {counts['skip']} skipped",
        flush=True,
    )
    order = {session_id: index for index, session_id in enumerate(candidate_ids)}
    kept_ids.sort(key=order.__getitem__)
    boards, hands = read_club_fragments(output_dir, kept_ids)
    if boards is None or boards.height == 0:
        return None
    lookup_clubs = set(
        lookup.filter(pl.col("Club").is_not_null() & (pl.col("Club") != ""))["session_id"].to_list()
    )
    simultaneous_ids = [session_id for session_id in kept_ids if session_id not in lookup_clubs]
    pair_clubs = load_simultaneous_pair_clubs(source_dir, simultaneous_ids)
    boards = fill_simultaneous_clubs(boards, pair_clubs)
    print(
        f"[ffbridge-stats-builder] host clubs for {len(simultaneous_ids)} sessions without a "
        f"session club; Club still unknown on {boards['Club'].null_count():,} board rows",
        flush=True,
    )
    if hands is None:
        hands = map_hand_records(boards)
    players = map_players(boards)
    boards, hands, players, clubs = apply_session_lookup(
        boards, hands, players, lookup
    )
    written = write_outputs(output_dir, boards, hands, players, clubs)
    (output_dir / CLUB_MANIFEST_FILENAME).write_text(
        json.dumps({"candidates": candidate_ids, "kept": kept_ids, "sd_lead_samples": sd_lead_samples, "suitc": suitc}),
        encoding="utf-8",
    )
    return written


def repair_club_dd_from_ddss(
    output_dir: pathlib.Path,
    source_dir: pathlib.Path,
    *,
    dry_run: bool = False,
) -> Dict[str, int]:
    """Rewrite cached Lancelot DD with ddss, then patch Club fragments."""
    elo_dir = pathlib.Path(__file__).resolve().parent.parent / "elo"
    if str(elo_dir) not in sys.path:
        sys.path.insert(0, str(elo_dir))
    from ffbridge_quality_pipeline import (  # type: ignore
        EMBEDDED_DD_COLUMNS,
        _dd_tricks_expr,
        default_hrs_cache_path,
        load_hrs_cache,
        repair_hrs_cache_dd_with_ddss,
    )
    from tqdm import tqdm

    cache_path = default_hrs_cache_path(source_dir)
    stats = repair_hrs_cache_dd_with_ddss(cache_path, dry_run=dry_run)
    cache = load_hrs_cache(cache_path)
    if cache is None or cache.is_empty():
        return {**stats, "fragments_patched": 0}
    slim = cache.select(["PBN", "ParScore", *EMBEDDED_DD_COLUMNS]).unique(
        subset=["PBN"], maintain_order=True
    )
    fragment_root = pathlib.Path(output_dir) / CLUB_FRAGMENT_DIRNAME
    board_paths = sorted(fragment_root.glob("*/boards.parquet"))
    patched = 0
    for board_path in tqdm(board_paths, desc="Patch Club DD fragments"):
        boards = pl.read_parquet(board_path)
        if "PBN" not in boards.columns:
            continue
        original_cols = boards.columns
        joined = boards.drop(
            [column for column in ("ParScore",) if column in boards.columns]
        ).join(slim, on="PBN", how="left")
        if "Declarer_Direction" in joined.columns and "BidSuit" in joined.columns:
            joined = joined.with_columns(_dd_tricks_expr().alias("DD_Tricks"))
        boards_out = joined.select(
            [column for column in original_cols if column in joined.columns]
        )
        hand_path = board_path.with_name("hands.parquet")
        if not hand_path.is_file():
            continue
        hands = pl.read_parquet(hand_path)
        hand_cols = hands.columns
        overlay_cols = ["PBN", "ParScore"] + [
            column for column in EMBEDDED_DD_COLUMNS if column in hands.columns
        ]
        overlay = slim.select(
            [column for column in overlay_cols if column in slim.columns]
        )
        drop = [column for column in overlay.columns if column != "PBN"]
        hands_out = hands.drop(
            [column for column in drop if column in hands.columns]
        ).join(overlay, on="PBN", how="left")
        hands_out = hands_out.select(
            [column for column in hand_cols if column in hands_out.columns]
        )
        if not dry_run:
            write_session_fragments(
                output_dir, board_path.parent.name, boards_out, hands_out
            )
        patched += 1
    stats["fragments_patched"] = patched
    return stats


def repair_outputs_from_metadata(
    output_dir: pathlib.Path,
    source_dir: pathlib.Path,
) -> Dict[str, str]:
    """Fill Date/Club on already-built Club parquets from session metadata."""
    boards = pl.read_parquet(output_dir / BOARD_FILENAME)
    hands = pl.read_parquet(output_dir / HAND_FILENAME)
    players = pl.read_parquet(output_dir / PLAYER_FILENAME)
    lookup = load_session_lookup(source_dir)
    boards, hands, players, clubs = apply_session_lookup(
        boards, hands, players, lookup
    )
    return write_outputs(output_dir, boards, hands, players, clubs)


def build(
    *,
    output_dir: pathlib.Path,
    source_dir: Optional[pathlib.Path] = None,
    training_parquet: Optional[pathlib.Path] = None,
    demo: bool = False,
    session_limit: Optional[int] = None,
    from_quality_cache: bool = False,
    workers: int = 8,
    if_stale: bool = False,
    sd_lead_samples: int = 0,
    suitc: bool = False,
) -> Dict[str, str]:
    if demo:
        boards, hands, players, clubs = demo_frames()
        return write_outputs(output_dir, boards, hands, players, clubs)

    if from_quality_cache:
        if not source_dir:
            raise ValueError("--from-quality-cache requires --source-dir")
        written = _try_write_from_quality_cache(
            source_dir, output_dir, session_limit, workers=workers, if_stale=if_stale,
            sd_lead_samples=sd_lead_samples,
            suitc=suitc,
        )
        if written:
            return written
        raise FileNotFoundError(
            "No FFBridge Club source found. Pass --training-parquet, "
            "--source-dir with cache/training data, or --demo."
        )

    frame: Optional[pl.DataFrame] = None
    if training_parquet and training_parquet.is_file():
        frame = _load_training_or_augmented(training_parquet)
    elif source_dir:
        training = source_dir / "ffbridge_training_data_df.parquet"
        if training.is_file():
            frame = _load_training_or_augmented(training)
        else:
            written = _try_write_from_quality_cache(
                source_dir, output_dir, session_limit, workers=workers
            )
            if written:
                return written
    if frame is None or frame.height == 0:
        raise FileNotFoundError(
            "No FFBridge Club source found. Pass --training-parquet, "
            "--source-dir with cache/training data, or --demo."
        )
    boards, hands, players, clubs = build_from_frame(frame)
    return write_outputs(output_dir, boards, hands, players, clubs)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=None,
        help="Destination directory (default: BridgeStats data path).",
    )
    parser.add_argument(
        "--source-dir",
        type=pathlib.Path,
        default=pathlib.Path(r"E:\bridge\data\ffbridge\data"),
        help="Raw FFBridge simultaneous cache root.",
    )
    parser.add_argument(
        "--training-parquet",
        type=pathlib.Path,
        default=None,
        help="Optional already-augmented training parquet.",
    )
    parser.add_argument("--demo", action="store_true", help="Write a tiny fixture dataset.")
    parser.add_argument(
        "--from-quality-cache",
        action="store_true",
        help="Ignore the training parquet and augment complete cached sessions.",
    )
    parser.add_argument(
        "--session-limit",
        type=int,
        default=None,
        help="When augmenting from cache, process at most this many sessions.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Concurrent session augment workers (default: 8).",
    )
    parser.add_argument(
        "--if-stale",
        action="store_true",
        help=(
            "With --from-quality-cache, skip rewriting outputs when the candidate "
            "sessions and their Club fragments are unchanged since the last build."
        ),
    )
    parser.add_argument(
        "--suitc",
        action="store_true",
        help="With --from-quality-cache, add the SC_* SuitC single-suit columns (needs SuitC.exe). Changing it re-augments every session.",
    )
    parser.add_argument(
        "--sd-lead-samples",
        type=int,
        default=0,
        help=(
            "With --from-quality-cache, add the single-dummy lead score with this many "
            "layouts per lead (0 = off; 20 recommended). Changing it re-augments every session."
        ),
    )
    parser.add_argument(
        "--repair-from-metadata",
        action="store_true",
        help="Fill Date/Club on existing Club parquets from session metadata.",
    )
    parser.add_argument(
        "--repair-dd-from-ddss",
        action="store_true",
        help="Replace cached Lancelot DD with ddss and patch Club fragments.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="With --repair-dd-from-ddss, compare DD tables without writing.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    started = datetime.datetime.now()
    started_clock = time.perf_counter()
    print(f"[ffbridge-stats-builder] start {started.isoformat(timespec='seconds')}", flush=True)
    output_dir = args.output_dir or resolve_data_path()
    try:
        if args.repair_dd_from_ddss:
            if not args.source_dir:
                raise ValueError("--repair-dd-from-ddss requires --source-dir")
            stats = repair_club_dd_from_ddss(
                output_dir, args.source_dir, dry_run=args.dry_run
            )
            print(json.dumps({"output_dir": str(output_dir), "dd_repair": stats}, indent=2))
            return 0
        if args.repair_from_metadata:
            if not args.source_dir:
                raise ValueError("--repair-from-metadata requires --source-dir")
            written = repair_outputs_from_metadata(output_dir, args.source_dir)
            print(json.dumps({"output_dir": str(output_dir), "files": written}, indent=2))
            return 0
        written = build(
            output_dir=output_dir,
            source_dir=args.source_dir,
            training_parquet=args.training_parquet,
            demo=args.demo,
            session_limit=args.session_limit,
            from_quality_cache=args.from_quality_cache,
            workers=args.workers,
            if_stale=args.if_stale,
            sd_lead_samples=args.sd_lead_samples,
            suitc=args.suitc,
        )
        print(json.dumps({"output_dir": str(output_dir), "files": written}, indent=2))
        return 0
    finally:
        ended = datetime.datetime.now()
        elapsed = time.perf_counter() - started_clock
        print(
            f"[ffbridge-stats-builder] end {ended.isoformat(timespec='seconds')} "
            f"(elapsed {elapsed:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
