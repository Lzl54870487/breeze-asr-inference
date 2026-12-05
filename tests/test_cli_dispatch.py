import io
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from breeze_stt.cli import _resolve_keywords, main
from breeze_stt.voiceprint import UserStore
from breeze_stt.wake_engine import load_wake_words, tokenize_wake_word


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

    def test_new_wake_without_users(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                sys,
                "argv",
                ["breeze-stt", "wake", "--data-dir", directory],
            ):
                self.assertEqual(main(), 1)

    def test_new_users_command(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                sys,
                "argv",
                ["breeze-stt", "users", "--data-dir", directory],
            ):
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(main(), 0)

    def test_multiple_registered_keywords_are_listened_together(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "users.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "users": {
                            "alice": {"keyword": "xiao_jiang"},
                            "bob": {"keyword": "ni_hao_xiaobu"},
                        },
                    }
                ),
                encoding="utf-8",
            )
            store = UserStore(Path(directory) / "users.json")
            words = load_wake_words(Path(directory))
            selected = _resolve_keywords(Namespace(keyword=None), store, words)
            self.assertIsNotNone(selected)
            self.assertEqual(
                [word.key for word in selected or []],
                ["ni_hao_xiaobu", "xiao_jiang"],
            )

    def test_keywords_add_list_and_delete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kws_dir = root / "kws"
            kws_dir.mkdir()
            tokens = tokenize_wake_word("小愛小愛").split()
            (kws_dir / "tokens.txt").write_text(
                "".join(f"{token} {index}\n" for index, token in enumerate(dict.fromkeys(tokens))),
                encoding="utf-8",
            )

            with patch("breeze_stt.cli.ModelManager") as manager:
                manager.return_value.ensure_kws.return_value = kws_dir
                with patch.object(
                    sys,
                    "argv",
                    ["breeze-stt", "keywords", "add", "小愛小愛", "--data-dir", directory],
                ):
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(main(), 0)

            with patch.object(
                sys,
                "argv",
                ["breeze-stt", "keywords", "--data-dir", directory],
            ):
                with redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(main(), 0)
            self.assertIn("xiao_ai_xiao_ai", output.getvalue())

            with patch.object(
                sys,
                "argv",
                ["breeze-stt", "keywords", "delete", "xiao_ai_xiao_ai", "--data-dir", directory],
            ):
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(main(), 0)

    def test_no_command_dispatches_to_mic(self):
        with patch.object(sys, "argv", ["breeze-stt"]):
            with patch("breeze_stt.cli.run_microphone", return_value=0) as runner:
                self.assertEqual(main(), 0)
        runner.assert_called_once()

    def test_unknown_command_is_rejected(self):
        with patch.object(sys, "argv", ["breeze-stt", "unknown"]):
            with self.assertRaises(SystemExit):
                main()

    def test_new_command_errors_are_reported_without_traceback(self):
        with patch.object(sys, "argv", ["breeze-stt", "wake"]):
            with patch("breeze_stt.cli.run_wake", side_effect=RuntimeError("boom")):
                with redirect_stderr(io.StringIO()) as error:
                    self.assertEqual(main(), 1)
        self.assertIn("錯誤：boom", error.getvalue())

    def test_invalid_mode_combination(self):
        with patch.object(sys, "argv", ["breeze-stt", "--users", "--wake"]):
            with self.assertRaises(SystemExit):
                main()


if __name__ == "__main__":
    unittest.main()
