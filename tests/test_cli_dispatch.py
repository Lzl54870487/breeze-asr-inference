import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from breeze_stt.cli import main


class CliDispatchTest(unittest.TestCase):
    def test_users_and_delete(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "users.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "users": {
                            "alice": {
                                "embeddings": [[1.0, 0.0]],
                                "threshold": 0.6,
                                "keyword": "xiao_jiang",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            out = io.StringIO()
            with patch.object(sys, "argv", ["breeze-stt", "--users", "--data-dir", directory]):
                with redirect_stdout(out):
                    self.assertEqual(main(), 0)
            self.assertIn("alice", out.getvalue())

            with patch.object(
                sys,
                "argv",
                ["breeze-stt", "--delete-user", "missing", "--data-dir", directory],
            ):
                self.assertEqual(main(), 1)

    def test_wake_without_users(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                sys,
                "argv",
                ["breeze-stt", "--wake", "--data-dir", directory],
            ):
                self.assertEqual(main(), 1)

    def test_invalid_mode_combination(self):
        with patch.object(sys, "argv", ["breeze-stt", "--users", "--wake"]):
            with self.assertRaises(SystemExit):
                main()


if __name__ == "__main__":
    unittest.main()
