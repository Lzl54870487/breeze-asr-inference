import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from breeze_stt.wake_engine import WAKE_WORDS, ModelManager, _safe_extract, write_keyword_file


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

    def test_safe_extract_accepts_normal_files(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "model.tar.bz2"
            with tarfile.open(archive, "w:bz2") as bundle:
                content = b"ok"
                info = tarfile.TarInfo("ok.txt")
                info.size = len(content)
                bundle.addfile(info, io.BytesIO(content))

            destination = Path(directory) / "models"
            with tarfile.open(archive, "r:bz2") as bundle:
                _safe_extract(bundle, destination)
            self.assertEqual((destination / "ok.txt").read_bytes(), b"ok")

    def test_safe_extract_rejects_parent_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "model.tar.bz2"
            with tarfile.open(archive, "w:bz2") as bundle:
                content = b"escape"
                info = tarfile.TarInfo("../escape.txt")
                info.size = len(content)
                bundle.addfile(info, io.BytesIO(content))

            destination = Path(directory) / "models"
            with tarfile.open(archive, "r:bz2") as bundle:
                with self.assertRaises(RuntimeError):
                    _safe_extract(bundle, destination)
            self.assertFalse((Path(directory) / "escape.txt").exists())


if __name__ == "__main__":
    unittest.main()
