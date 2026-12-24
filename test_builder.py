from __future__ import annotations

import datetime
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import polars as pl

import build_ffbridge_club_parquets as builder


class BuilderTests(unittest.TestCase):
    def test_demo_writes_required_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            written = builder.build(output_dir=Path(tmp), demo=True)
            self.assertEqual(len(written), 4)
            boards = pl.read_parquet(written[builder.BOARD_FILENAME])
            self.assertIn("Club", boards.columns)
            self.assertIn("Declarer", boards.columns)
            self.assertGreater(boards.height, 0)
            players = pl.read_parquet(written[builder.PLAYER_FILENAME])
            self.assertIn("player_id", players.columns)
            clubs = pl.read_parquet(written[builder.CLUB_FILENAME])
            self.assertEqual(clubs["id"][0], "750001")

    def test_only_percentages_are_written_as_declarer_pct(self) -> None:
        """Session i is scored in IMPs, u is not scored yet, p is scored in percentages."""
        boards = pl.DataFrame(
            {
                "session_id": ["i", "p", "i", "u", "p", "i"],
                "Declarer_Pct": [0.12, 0.0, -0.05, 0.0, 0.61, None],
                "Tricks": [9, 10, 8, 7, 11, 6],
            }
        )
        empty = pl.DataFrame()
        with tempfile.TemporaryDirectory() as tmp:
            written = builder.write_outputs(Path(tmp), boards, empty, empty, empty)
            out = pl.read_parquet(written[builder.BOARD_FILENAME])
        self.assertEqual(out["Declarer_Pct"].to_list(), [None, 0.0, None, None, 0.61, None])
        self.assertTrue(out.drop("Declarer_Pct").equals(boards.drop("Declarer_Pct")))

    def test_a_stopped_write_leaves_the_old_file(self) -> None:
        old = pl.DataFrame({"session_id": ["p"], "Declarer_Pct": [0.61]})
        empty = pl.DataFrame()

        def stop_halfway(_frame: pl.DataFrame, file) -> None:
            Path(file).write_bytes(b"half")
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(builder.write_outputs(Path(tmp), old, empty, empty, empty)[builder.BOARD_FILENAME])
            with mock.patch.object(pl.DataFrame, "write_parquet", stop_halfway):
                with self.assertRaises(KeyboardInterrupt):
                    builder.write_outputs(Path(tmp), old.head(0), empty, empty, empty)
            self.assertTrue(pl.read_parquet(path).equals(old))

    def test_the_swap_waits_for_a_reader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "boards.parquet"
            new = pl.DataFrame({"session_id": ["q"]})
            pl.DataFrame({"session_id": ["p"]}).write_parquet(path)
            reader = path.open("rb")
            threading.Timer(0.3, reader.close).start()
            builder._atomic_write_parquet(new, path)
            self.assertTrue(pl.read_parquet(path).equals(new))
            self.assertEqual([file.name for file in Path(tmp).iterdir()], ["boards.parquet"])

    def test_map_board_results_derives_dummy_from_seats(self) -> None:
        raw = pl.DataFrame(
            {
                "club_code": ["750001"],
                "session_id": ["99"],
                "Date": ["2024-03-01"],
                "Declarer_Direction": ["N"],
                "Player_ID_N": ["1"],
                "Player_ID_E": ["2"],
                "Player_ID_S": ["3"],
                "Player_ID_W": ["4"],
                "PBN": ["N:AK..."],
                "Board": [7],
            }
        )
        out = builder.map_board_results(raw)
        self.assertEqual(out["Club"][0], "750001")
        self.assertEqual(out["Declarer"][0], "1")
        self.assertEqual(out["Dummy"][0], "3")
        self.assertEqual(out["OnLead"][0], "2")
        self.assertEqual(out["NotOnLead"][0], "4")

    def test_club_fragment_without_ev_is_rebuilt(self) -> None:
        boards, _hands, _players, _clubs = builder.demo_frames()
        self.assertTrue(builder._club_fragment_has_ev(boards))
        empty = boards.with_columns(pl.lit(0).alias("EV_Score_Declarer"))
        self.assertFalse(builder._club_fragment_has_ev(empty))
        missing = boards.drop("EV_Score_Declarer")
        self.assertFalse(builder._club_fragment_has_ev(missing))

    def test_quality_unsupported_ids_read_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "quality_cache"
            cache.mkdir()
            (cache / "ffbridge_quality_metadata.json").write_text(
                json.dumps(
                    {
                        "unsupported_sessions": [
                            {"session_id": "38930", "reason": "no PBN"},
                            {"session_id": 38112, "reason": "no contract"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            got = builder._quality_unsupported_ids(root / "data")
            self.assertEqual(got["38930"], "no PBN")
            self.assertEqual(got["38112"], "no contract")
            self.assertIn("124841", got)

    def test_dropped_session_is_skipped_without_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            got = builder._quality_unsupported_ids(Path(tmp) / "data")
        self.assertEqual(
            got["124841"],
            "cross-section home/away; omit from Club BridgeStats",
        )

    def test_from_quality_cache_skips_training_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            (source / "ffbridge_training_data_df.parquet").write_bytes(b"not-a-parquet")
            with self.assertRaises(FileNotFoundError):
                builder.build(
                    output_dir=root / "out",
                    source_dir=source,
                    from_quality_cache=True,
                )

    def test_map_board_results_computes_mp_dd_from_contract_dd_score(self) -> None:
        raw = pl.DataFrame(
            {
                "session_id": ["99", "99", "99"],
                "Date": ["2024-03-01", "2024-03-01", "2024-03-01"],
                "Declarer_Direction": ["N", "S", "E"],
                "Player_ID_N": ["1", "1", "1"],
                "Player_ID_E": ["2", "2", "2"],
                "Player_ID_S": ["3", "3", "3"],
                "Player_ID_W": ["4", "4", "4"],
                "Board": [1, 1, 1],
                "Score_Declarer": [420, 170, 50],
                "DD_Score_Declarer": [420, 170, 50],
                "PBN": ["N:AK...", "N:AK...", "N:AK..."],
            }
        )
        out = builder.map_board_results(raw)
        self.assertAlmostEqual(out["MP_DD_Pct_Declarer"][0], 2.5 / 3, places=5)
        self.assertAlmostEqual(out["MP_DD_Pct_Declarer"][1], 1.5 / 3, places=5)
        self.assertAlmostEqual(out["MP_DD_Pct_Declarer"][2], 2.5 / 3, places=5)

    def test_map_board_results_replaces_compass_declarer(self) -> None:
        raw = pl.DataFrame(
            {
                "session_id": ["99"],
                "Declarer": ["N"],
                "Declarer_Direction": ["N"],
                "Player_ID_N": ["111"],
                "Player_ID_E": ["222"],
                "Player_ID_S": ["333"],
                "Player_ID_W": ["444"],
                "Board": [1],
                "PBN": ["N:AK..."],
            }
        )
        out = builder.map_board_results(raw)
        self.assertEqual(out["Declarer"].to_list(), ["111"])

    def test_map_board_results_names_the_declaring_seat(self) -> None:
        raw = pl.DataFrame(
            {
                "session_id": ["99", "99", "99"],
                "Declarer": ["333", "444", "-"],
                "Declarer_Direction": ["S", "O", "-"],
                "Declarer_Name": ["North", "North", "North"],
                "Player_ID_N": ["111", "111", "111"],
                "Player_ID_E": ["222", "222", "222"],
                "Player_ID_S": ["333", "333", "333"],
                "Player_ID_W": ["444", "444", "444"],
                "Player_Name_N": ["North", "North", "North"],
                "Player_Name_E": ["East", "East", "East"],
                "Player_Name_S": ["South", "South", "South"],
                "Player_Name_W": ["West", "West", "West"],
                "Board": [1, 2, 3],
                "PBN": ["N:AK...", "N:AK...", "N:AK..."],
            }
        )
        out = builder.map_board_results(raw)
        self.assertEqual(out["Declarer_Name"].to_list(), ["South", "West", None])
        self.assertEqual(out["Declarer"].to_list(), ["333", "444", None])

    def test_map_board_results_parses_datetime_dates(self) -> None:
        raw = pl.DataFrame(
            {
                "session_id": ["99"],
                "Date": [datetime.datetime(2024, 3, 1, 0, 0)],
                "Declarer_Direction": ["N"],
                "Player_ID_N": ["1"],
                "Player_ID_E": ["2"],
                "Player_ID_S": ["3"],
                "Player_ID_W": ["4"],
                "PBN": ["N:AK..."],
                "Board": [7],
                "Vul_Declarer": [True],
            }
        )
        out = builder.map_board_results(raw)
        self.assertEqual(out["Date"][0], datetime.date(2024, 3, 1))
        self.assertEqual(out["Vul_Declarer"][0], "Y")

    def test_apply_session_lookup_fills_date_and_club(self) -> None:
        boards, hands, players, _clubs = builder.demo_frames()
        boards = boards.with_columns(
            pl.lit(None).cast(pl.Date).alias("Date"),
            pl.lit(None).cast(pl.Utf8).alias("Club"),
        )
        hands = hands.with_columns(pl.lit(None).cast(pl.Date).alias("game_date"))
        lookup = pl.DataFrame(
            {
                "session_id": ["s1"],
                "Date": [datetime.date(2024, 1, 15)],
                "Club": ["2300024"],
                "club_name": ["Sable Bridge Club"],
            }
        )
        boards, hands, players, clubs = builder.apply_session_lookup(
            boards, hands, players, lookup
        )
        self.assertTrue((boards["Date"] == datetime.date(2024, 1, 15)).all())
        self.assertTrue((boards["Club"] == "2300024").all())
        self.assertTrue((hands["game_date"] == datetime.date(2024, 1, 15)).all())
        self.assertEqual(clubs["id"][0], "2300024")
        self.assertTrue((players["club"] == "2300024").all())

    def test_session_lookup_keeps_fragment_values_it_has_no_value_for(self) -> None:
        boards, hands, players, _clubs = builder.demo_frames()
        boards = boards.with_columns(
            pl.lit(datetime.date(2024, 2, 1)).alias("Date"),
            pl.lit("9900001").alias("Club"),
        )
        hands = hands.with_columns(pl.lit(datetime.date(2024, 2, 1)).alias("game_date"))
        # The session has a lookup row with a date but no club ("" or null),
        # and a second lookup row for another session.
        for missing_club in ("", None):
            lookup = pl.DataFrame(
                {
                    "session_id": ["s1", "other"],
                    "Date": [datetime.date(2024, 1, 15), datetime.date(2024, 5, 5)],
                    "Club": [missing_club, "1234567"],
                    "club_name": ["", "Other"],
                },
                schema={"session_id": pl.Utf8, "Date": pl.Date, "Club": pl.Utf8, "club_name": pl.Utf8},
            )
            out, out_hands, _players, _clubs = builder.apply_session_lookup(
                boards, hands, players, lookup
            )
            self.assertTrue((out["Club"] == "9900001").all())
            self.assertTrue((out["Date"] == datetime.date(2024, 1, 15)).all())
            self.assertTrue((out_hands["game_date"] == datetime.date(2024, 1, 15)).all())
        # A session missing from the lookup keeps its own Date and Club.
        lookup = pl.DataFrame(
            {"session_id": ["other"], "Date": [datetime.date(2024, 5, 5)], "Club": ["1234567"], "club_name": ["Other"]}
        )
        out, out_hands, _players, _clubs = builder.apply_session_lookup(boards, hands, players, lookup)
        self.assertTrue((out["Club"] == "9900001").all())
        self.assertTrue((out["Date"] == datetime.date(2024, 2, 1)).all())
        self.assertTrue((out_hands["game_date"] == datetime.date(2024, 2, 1)).all())

    def test_map_players_keeps_each_players_first_row_and_splits_names(self) -> None:
        boards = pl.DataFrame(
            {
                "Player_ID_N": ["1", "2", "1", None, ""],
                "Player_Name_N": ["  Anne Marie DUPONT ", "Solo", "Later Name", "x", "y"],
                "Player_ID_E": ["3", "1", "4", "5", "6"],
                "Player_Name_E": ["Bob  LEE", "From East", None, "", "Zoe"],
                "Club": ["c1", "c2", "c3", "c4", None],
            }
        )
        players = builder.map_players(boards)
        # Seat N first, then E; within a seat, board order. Player 1 keeps
        # their first N row, not the later N row or the E row.
        self.assertEqual(players["player_id"].to_list(), ["1", "2", "3", "4", "5", "6"])
        by_id = {row["player_id"]: row for row in players.iter_rows(named=True)}
        self.assertEqual((by_id["1"]["first_name"], by_id["1"]["last_name"]), ("Anne", "Marie DUPONT"))
        self.assertEqual((by_id["1"]["club"]), "c1")
        self.assertEqual((by_id["2"]["first_name"], by_id["2"]["last_name"]), ("Solo", ""))
        self.assertEqual((by_id["3"]["first_name"], by_id["3"]["last_name"]), ("Bob", " LEE"))
        self.assertEqual((by_id["4"]["first_name"], by_id["4"]["last_name"]), ("", ""))
        self.assertEqual(by_id["6"]["club"], "")

    def test_player_club_ties_pick_the_smallest_code(self) -> None:
        players = pl.DataFrame({"player_id": ["9", "1"], "first_name": ["a", "b"], "last_name": ["", ""], "club": ["", ""]})
        boards = pl.DataFrame(
            {
                "Player_ID_N": ["1", "1", "9", "9", "9"],
                "Player_ID_E": ["2", "2", "2", "2", "2"],
                "Player_ID_S": ["3", "3", "3", "3", "3"],
                "Player_ID_W": ["4", "4", "4", "4", "4"],
                "Club": ["7000002", "7000001", "5", "6", "6"],
            }
        )
        for _ in range(5):
            out = builder._fill_player_clubs(players, boards)
            self.assertEqual(out["player_id"].to_list(), ["9", "1"])
            self.assertEqual(out["club"].to_list(), ["6", "7000001"])

    def test_concat_fragments_matches_lazy_concat_across_schemas(self) -> None:
        frames = [
            pl.DataFrame({"session_id": ["a", "a"], "Board": [1, 2], "Vul_Declarer": [True, False]}),
            pl.DataFrame({"session_id": ["b"], "Board": [1], "Vul_Declarer": ["Y"], "Extra": [7.5]}),
            pl.DataFrame({"session_id": ["c"], "Board": [3]}),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for index, frame in enumerate(frames):
                path = Path(tmp) / f"{index}.parquet"
                frame.write_parquet(path)
                paths.append(path)
            got = builder._concat_parquet_paths([*paths, Path(tmp) / "missing.parquet"])
            expected = pl.concat([pl.scan_parquet(p) for p in paths], how="diagonal_relaxed").collect()
        assert got is not None
        self.assertEqual(got.schema, expected.schema)
        self.assertTrue(got.equals(expected))
        self.assertEqual(got["session_id"].to_list(), ["a", "a", "b", "c"])

    def test_simultaneous_sessions_get_each_pairs_host_club(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            ranking_dir = source / "results" / "sessions" / "sim1"
            ranking_dir.mkdir(parents=True)

            def entry(club, a, b):
                return {"simultaneousId": club, "team": {"player1": {"migrationId": a}, "player2": {"migrationId": b}}}

            ranking_dir.joinpath("ranking.json").write_text(
                json.dumps(
                    [
                        entry(6000029, 11, 12),
                        entry(6000029, 13, 14),
                        entry(5400003, 22, 21),  # ids stored in either order
                        entry(5400003, 23, 24),
                        entry(9999999, 11, 12),  # duplicate pair: first entry wins
                        {"simultaneousId": 1, "team": {"player1": "bad", "player2": None}},
                    ]
                ),
                encoding="utf-8",
            )
            pairs = builder.load_simultaneous_pair_clubs(source, ["sim1", "missing"])
        self.assertEqual(pairs.height, 4)
        boards = pl.DataFrame(
            {
                "session_id": ["sim1", "sim1", "sim1", "sim1", "club"],
                "Club": [None, "", None, None, "2300024"],
                "Player_ID_N": ["11", "21", "99", "99", "11"],
                "Player_ID_S": ["12", "22", "98", "98", "12"],
                "Player_ID_E": ["13", "23", "23", "97", "13"],
                "Player_ID_W": ["14", "24", "24", "96", "14"],
                "Board": [1, 2, 3, 4, 5],
            }
        )
        out = builder.fill_simultaneous_clubs(boards, pairs)
        # NS pair's club first; EW pair's when NS is unknown; existing Club kept.
        self.assertEqual(out["Club"].to_list(), ["6000029", "5400003", "5400003", None, "2300024"])
        self.assertEqual(out.columns, boards.columns)
        self.assertEqual(out["Board"].to_list(), [1, 2, 3, 4, 5])

    def test_session_lookup_keeps_row_order(self) -> None:
        boards, hands, players, _clubs = builder.demo_frames()
        boards = pl.concat([boards] * 50).with_columns(pl.int_range(pl.len()).alias("Board"))
        lookup = pl.DataFrame(
            {"session_id": ["s1"], "Date": [datetime.date(2024, 1, 15)], "Club": ["2300024"], "club_name": ["x"]}
        )
        out, _hands, _players, _clubs = builder.apply_session_lookup(boards, hands, players, lookup)
        self.assertEqual(out["Board"].to_list(), boards["Board"].to_list())

    def test_load_session_lookup_reads_ffb_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data"
            sessions = source / "competitions" / "sessions"
            sessions.mkdir(parents=True)
            (sessions / "145560.json").write_text(
                json.dumps(
                    {
                        "id": 145560,
                        "groupSessions": [
                            {
                                "date": "2024-12-11T00:00:00+01:00",
                                "group": {
                                    "phase": {
                                        "stade": {
                                            "organization": {
                                                "ffbCode": "5803064",
                                                "label": "Bridge Club De Clichy",
                                            }
                                        }
                                    }
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            lookup = builder.load_session_lookup(source)
            self.assertEqual(lookup["session_id"][0], "145560")
            self.assertEqual(lookup["Date"][0], datetime.date(2024, 12, 11))
            self.assertEqual(lookup["Club"][0], "5803064")

    def test_session_fragments_roundtrip_without_concatenating_fat_frames(self) -> None:
        boards, hands, players, clubs = builder.demo_frames()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            builder.write_session_fragments(out, "s1", boards, hands)
            builder.write_session_fragments(out, "s2", boards, hands)
            got_boards, got_hands = builder.read_club_fragments(out, ["s1", "s2"])
            assert got_boards is not None
            assert got_hands is not None
            self.assertEqual(got_boards.height, boards.height * 2)
            self.assertEqual(got_hands.height, hands.height)
            self.assertEqual(players.height, 6)
            self.assertEqual(clubs.height, 1)

    def test_read_club_fragments_unifies_vul_declarer_dtypes(self) -> None:
        boards, hands, _players, _clubs = builder.demo_frames()
        bool_boards = boards.with_columns(pl.lit(True).alias("Vul_Declarer"))
        str_boards = boards.with_columns(pl.lit("N").alias("Vul_Declarer"))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            builder.write_session_fragments(out, "bool", bool_boards, hands)
            builder.write_session_fragments(out, "str", str_boards, hands)
            got_boards, _got_hands = builder.read_club_fragments(out, ["bool", "str"])
            assert got_boards is not None
            self.assertEqual(got_boards.schema["Vul_Declarer"], pl.String)
            self.assertEqual(sorted(got_boards["Vul_Declarer"].unique().to_list()), ["N", "Y"])

    def test_read_club_fragments_reattributes_declarer_from_seats(self) -> None:
        boards, hands, _players, _clubs = builder.demo_frames()
        stale = boards.with_columns(
            pl.col("Player_Name_N").alias("Declarer_Name"),
            pl.Series("Declarer", ["N", "-"]),
            pl.Series("Declarer_Direction", ["N", "-"]),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            builder.write_session_fragments(out, "s1", stale, hands)
            got_boards, _got_hands = builder.read_club_fragments(out, ["s1"])
            assert got_boards is not None
            self.assertEqual(got_boards["Declarer_Name"].to_list(), ["Robert Salita", None])
            self.assertEqual(
                got_boards["Declarer"].to_list(), [boards["Player_ID_N"][0], None]
            )

    def test_read_club_fragments_names_south_declarer(self) -> None:
        boards, hands, _players, _clubs = builder.demo_frames()
        stale = boards.with_columns(pl.col("Player_Name_N").alias("Declarer_Name"))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            builder.write_session_fragments(out, "s1", stale, hands)
            got_boards, _got_hands = builder.read_club_fragments(out, ["s1"])
            assert got_boards is not None
            self.assertEqual(got_boards["Declarer_Direction"].to_list(), ["N", "S"])
            self.assertEqual(
                got_boards["Declarer_Name"].to_list(), ["Robert Salita", "Robert Salita"]
            )

    def test_session_lookup_from_payloads_uses_stem_without_id(self) -> None:
        lookup = builder.session_lookup_from_payloads(
            [("77", {"date": "2024-02-03"}), ("x", {"id": 78})]
        )
        self.assertEqual(lookup["session_id"].to_list(), ["77", "78"])
        self.assertEqual(lookup["Date"].to_list(), [datetime.date(2024, 2, 3), None])

    def test_club_fragment_writer_overlays_lookup_and_skips_dropped(self) -> None:
        class Session:
            def __init__(self, session_id: str) -> None:
                self.session_id = session_id
                self.session_date = "2024-03-01"

        augmented = pl.DataFrame(
            {
                "session_id": ["99"],
                "Declarer_Direction": ["N"],
                "Player_ID_N": ["1"],
                "Player_ID_E": ["2"],
                "Player_ID_S": ["3"],
                "Player_ID_W": ["4"],
                "PBN": ["N:AK..."],
                "Board": [7],
            }
        )
        lookup = builder.session_lookup_from_payloads(
            [("99", {"id": 99, "date": "2024-03-02"})]
        ).with_columns(pl.lit("750001").alias("Club"), pl.lit("Paris").alias("club_name"))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            writer = builder.ClubFragmentWriter(out, lookup)
            writer(Session("99"), augmented)
            dropped = next(iter(builder.DROPPED_SESSION_IDS))
            writer(Session(dropped), augmented)
            boards, hands = builder.read_club_fragments(out, ["99", dropped])
            assert boards is not None and hands is not None
            self.assertEqual(boards["Club"].to_list(), ["750001"])
            self.assertEqual(boards["Date"].to_list(), [datetime.date(2024, 3, 2)])
            self.assertFalse(builder._fragment_paths(out, dropped)[0].exists())

    def test_club_outputs_are_current_until_candidates_or_fragments_change(self) -> None:
        boards, hands, players, clubs = builder.demo_frames()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            builder.write_session_fragments(out, "s1", boards, hands)
            builder.write_outputs(out, boards, hands, players, clubs)
            current, reason = builder._club_outputs_are_current(out, ["s1", "s2"])
            self.assertFalse(current, reason)
            (out / builder.CLUB_MANIFEST_FILENAME).write_text(
                json.dumps({"candidates": ["s1", "s2"], "kept": ["s1"]}), encoding="utf-8"
            )
            self.assertTrue(builder._club_outputs_are_current(out, ["s1", "s2"])[0])
            self.assertFalse(builder._club_outputs_are_current(out, ["s1", "s2", "s3"])[0])
            board_output = out / builder.BOARD_FILENAME
            built_at = board_output.stat().st_mtime
            fragment = builder._fragment_paths(out, "s1")[0]
            import os

            os.utime(fragment, (built_at + 10, built_at + 10))
            current, reason = builder._club_outputs_are_current(out, ["s1", "s2"])
            self.assertFalse(current)
            self.assertIn("s1", reason)

    def test_skipped_session_is_picked_up_when_its_fragment_appears(self) -> None:
        import os

        boards, hands, players, clubs = builder.demo_frames()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            builder.write_session_fragments(out, "s1", boards, hands)
            builder.write_outputs(out, boards, hands, players, clubs)
            # Last build kept s1 and skipped s2.
            (out / builder.CLUB_MANIFEST_FILENAME).write_text(
                json.dumps({"candidates": ["s1", "s2"], "kept": ["s1"]}), encoding="utf-8"
            )
            built_at = (out / builder.BOARD_FILENAME).stat().st_mtime
            os.utime(builder._fragment_paths(out, "s1")[0], (built_at - 10, built_at - 10))
            os.utime(builder._fragment_paths(out, "s1")[1], (built_at - 10, built_at - 10))
            self.assertTrue(builder._club_outputs_are_current(out, ["s1", "s2"])[0])
            # A fragment for s2 older than the build (it kept failing) does not force a rebuild.
            builder.write_session_fragments(out, "s2", boards, hands)
            for path in builder._fragment_paths(out, "s2"):
                os.utime(path, (built_at - 5, built_at - 5))
            self.assertTrue(builder._club_outputs_are_current(out, ["s1", "s2"])[0])
            # A fragment written after the build does.
            for path in builder._fragment_paths(out, "s2"):
                os.utime(path, (built_at + 10, built_at + 10))
            current, reason = builder._club_outputs_are_current(out, ["s1", "s2"])
            self.assertFalse(current)
            self.assertIn("s2", reason)


if __name__ == "__main__":
    unittest.main()
