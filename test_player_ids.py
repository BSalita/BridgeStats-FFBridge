"""A number names one player; the files store his Classic id only (invented people)."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import polars as pl

import bridgestatslib as lib

# player A: license 1000001, Lancelot id 500, Classic id 900
# player B: license 1000002, Lancelot id 501, Classic id 500  (A's Lancelot id)
# player C: license 600,     Lancelot id 502, Classic id 901
# player D: license 1000004, Lancelot id 503, Classic id 600  (C's license)
# player E: Classic id 700, not in the person index; 700 is also F's Lancelot id
# player F: license 1000006, Lancelot id 700, Classic id 902
PERSONS = pl.DataFrame(
    {
        "license_number": ["1000001", "1000002", "600", "1000004", "1000006"],
        "lancelot_person_id": ["500", "501", "502", "503", "700"],
        "classic_person_id": ["900", "500", "901", "600", "902"],
    }
)
PLAYERS = pl.DataFrame(
    {
        "player_id": ["900", "500", "901", "600", "700", "902"],
        "first_name": ["Anna", "Bruno", "Carla", "David", "Emma", "Felix"],
        "last_name": ["Aubert", "Blanc", "Carre", "Dupuis", "Evrard", "Faure"],
    }
)
BOARDS = pl.DataFrame(
    {
        "Player_ID_N": ["900", "500", "901", "600"],
        "Player_ID_S": ["901", "600", "900", "500"],
        "Player_ID_E": ["1", "1", "1", "1"],
        "Player_ID_W": ["2", "2", "2", "2"],
        "Declarer": ["900", "500", "901", "600"],
        "Dummy": ["901", "600", "900", "500"],
    }
)


class StoredPlayerIdTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        PLAYERS.write_parquet(Path(folder.name) / "ffbridge_player_info.parquet")
        for patcher in (
            patch.object(lib, "load_person_aliases_df", return_value=PERSONS),
            patch.object(lib, "resolve_data_file", side_effect=lambda name, **_: Path(folder.name) / name),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _boards(self, **who) -> list[str]:
        frame = lib.apply_filters(BOARDS, [], who.get("players", []), who.get("pairs", []), None, None)
        return sorted(frame["Declarer"].to_list())

    def test_a_license_returns_only_that_players_boards(self) -> None:
        # Player A's Lancelot id is player B's Classic id.
        self.assertEqual(self._boards(players=["1000001"]), ["900", "901"])
        self.assertEqual(self._boards(players=["900"]), ["900", "901"])
        self.assertEqual(self._boards(players=["lancelot:500"]), ["900", "901"])
        self.assertEqual(self._boards(players=["1000002"]), ["500", "600"])

    def test_pairs_and_macros_use_the_stored_ids(self) -> None:
        self.assertEqual(self._boards(pairs=["1000001_license:600"]), ["900", "901"])
        meta = lib.build_report_meta(players=["1000001"], pairs=["1000001_license:600"])
        self.assertEqual(meta["Players"], "'900'")
        self.assertIn("'900_901'", meta["Pair_Filter"])
        self.assertNotIn("500", meta["Player_Filter"] + meta["Pair_Filter"])

    def test_a_number_of_two_players_is_refused(self) -> None:
        for number, choices in (
            ("500", "lancelot:500 or classic:500"),
            ("600", "license:600 or classic:600"),
            ("700", "lancelot:700 or classic:700"),
        ):
            with self.assertRaisesRegex(ValueError, f"belongs to 2 players. Write {choices}"):
                lib.stored_player_ids([number])
        exact = ["license:600", "lancelot:700", "classic:700", "classic:500"]
        self.assertEqual(lib.stored_player_ids(exact), ["901", "902", "700", "500"])
        self.assertEqual(lib.stored_player_ids(["12345", "license:12345"]), ["12345", "license:12345"])
        with self.assertRaisesRegex(ValueError, "license:<number>"):
            lib.stored_player_ids(["licence:600"])

    def test_a_player_without_statistics_does_not_get_another_player_s(self) -> None:
        # Player C has no games in the files; his license is player D's Classic id.
        players = PLAYERS.filter(pl.col("player_id") != "901")
        with patch.object(lib, "_player_ids_in_files", return_value=set(players["player_id"])):
            with self.assertRaisesRegex(ValueError, "belongs to 2 players"):
                lib.stored_player_ids(["600"])
            self.assertEqual(lib.stored_player_ids(["license:600", "classic:600"]), ["901", "600"])

    def test_the_lookup_lists_every_player_with_the_number(self) -> None:
        lookup = lambda number: sorted(
            lib.filter_players_by_number(PLAYERS, number, "player_id")["first_name"].to_list()
        )
        self.assertEqual(lookup("1000001"), ["Anna"])
        self.assertEqual(lookup("600"), ["Carla", "David"])
        self.assertEqual(lookup("license:600"), ["Carla"])
        self.assertEqual(lookup("700"), ["Emma", "Felix"])
        self.assertEqual(lookup("classic:700 1000001"), ["Anna", "Emma"])

    def test_unknown_players(self) -> None:
        self.assertEqual(lib.unknown_players(["1000001", "license:600", "77", "license:500"]), ["77", "license:500"])


if __name__ == "__main__":
    unittest.main()
