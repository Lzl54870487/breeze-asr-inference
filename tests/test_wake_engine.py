import tempfile
import unittest
from pathlib import Path

from breeze_stt.wake_engine import WAKE_WORDS, ModelManager, write_keyword_file


class KeywordFileTest(unittest.TestCase):
    def test_writes_selected_keyword(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_keyword_file(Path(directory), "ni_hao_xiaobu")
            content = path.read_text(encoding="utf-8")
            self.assertIn("@NI_HAO_XIAOBU", content)
            self.assertTrue(content.startswith(WAKE_WORDS["ni_hao_xiaobu"].tokens))

    def test_rejects_unknown_keyword(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                write_keyword_file(Path(directory), "unknown")

    def test_writes_xiao_jiang_keyword(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_keyword_file(Path(directory), "xiao_jiang")
            content = path.read_text(encoding="utf-8")
            self.assertIn("@XIAO_JIANG", content)
            self.assertTrue(content.startswith(WAKE_WORDS["xiao_jiang"].tokens))

    def test_model_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = ModelManager(Path(directory))
            self.assertEqual(manager.kws_dir.parent, Path(directory))
            self.assertEqual(manager.speaker_model.parent, Path(directory))


if __name__ == "__main__":
    unittest.main()
