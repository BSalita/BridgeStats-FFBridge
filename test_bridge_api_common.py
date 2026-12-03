from __future__ import annotations

import os
import unittest
from pathlib import Path

import bridge_api_common as api_common


class BridgeApiCommonTests(unittest.TestCase):
    def setUp(self) -> None:
        self._previous = os.environ.pop(api_common.DATA_ROOT_ENV, None)

    def tearDown(self) -> None:
        if self._previous is None:
            os.environ.pop(api_common.DATA_ROOT_ENV, None)
        else:
            os.environ[api_common.DATA_ROOT_ENV] = self._previous

    def test_prepare_sql_rejects_forbidden_and_qualifies_from(self) -> None:
        sql, limit = api_common.prepare_sql("SELECT 1", "club_board_results", 12)
        self.assertEqual(sql, "FROM self SELECT 1")
        self.assertEqual(limit, 12)
        with self.assertRaises(ValueError):
            api_common.prepare_sql("PRAGMA show_tables", "club_board_results")

    def test_sql_reading_another_registered_table_is_not_prefixed(self) -> None:
        recent = ("recent_club_games",)
        sql, _ = api_common.prepare_sql(
            "SELECT * FROM recent_club_games", "club_board_results", other_tables=recent
        )
        self.assertEqual(sql, "SELECT * FROM recent_club_games")
        sql, _ = api_common.prepare_sql(
            "SELECT extract(year FROM Date) AS y", "club_board_results", other_tables=recent
        )
        self.assertEqual(sql, "FROM self SELECT extract(year FROM Date) AS y")

    def test_run_duckdb_sql_caps_threads(self) -> None:
        frame = api_common.run_duckdb_sql(
            "SELECT current_setting('threads') AS threads", lambda con: None
        )
        self.assertEqual(frame["threads"][0], api_common.DUCKDB_THREADS)

    def test_caller_sql_cannot_read_other_files(self) -> None:
        """Audit S1 (2026-12-03): table functions in a subquery passed the statement guard."""
        import tempfile

        import polars as pl

        with tempfile.TemporaryDirectory() as tmp:
            own = Path(tmp) / "own.parquet"
            other = Path(tmp) / "other.parquet"
            secret = Path(tmp) / "secret.txt"
            pl.DataFrame({"a": [1, 2]}).write_parquet(own)
            pl.DataFrame({"b": [3]}).write_parquet(other)
            secret.write_text("private", encoding="utf-8")
            own_sql = str(own).replace("'", "''")

            def setup(con) -> None:
                con.execute(f"CREATE VIEW self AS SELECT * FROM read_parquet('{own_sql}')")

            frame = api_common.run_duckdb_sql("SELECT SUM(a) AS s FROM self", setup, allowed_paths=[str(own)])
            self.assertEqual(frame["s"][0], 3)
            for probe in (
                f"SELECT (SELECT content FROM read_text('{secret}')) AS x FROM self",
                f"SELECT (SELECT COUNT(*) FROM glob('{tmp}/*')) AS x FROM self",
                f"SELECT (SELECT COUNT(*) FROM read_parquet('{other}')) AS x FROM self",
                f"SELECT (SELECT COUNT(*) FROM read_csv('{secret}')) AS x FROM self",
                "SELECT current_setting('enable_external_access') AS x FROM self",
            ):
                with self.subTest(probe=probe[:40]):
                    try:
                        result = api_common.run_duckdb_sql(probe, setup, allowed_paths=[str(own)])
                    except Exception:
                        continue
                    self.assertFalse(bool(result["x"][0]), probe)    # only the setting probe answers: false
            with self.assertRaises(Exception):
                api_common.run_duckdb_sql(
                    "SELECT 1 FROM self; SET enable_external_access = true", setup, allowed_paths=[str(own)]
                )

    def test_registered_frames_still_query_after_lock(self) -> None:
        import polars as pl

        frame = pl.DataFrame({"a": [1, 2, 3]})
        result = api_common.run_duckdb_sql("SELECT COUNT(*) AS n FROM self", lambda con: con.register("self", frame))
        self.assertEqual(result["n"][0], 3)

    def test_data_root_search_paths(self) -> None:
        os.environ[api_common.DATA_ROOT_ENV] = "/data"
        self.assertEqual(
            api_common.data_root_search_paths("ffbridge")[0],
            Path("/data/stats/ffbridge"),
        )


if __name__ == "__main__":
    unittest.main()
