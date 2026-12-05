import io
import json
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

from breeze_stt.wake_engine import (
    WAKE_WORDS,
    ModelManager,
    ModelPaths,
    WakeWordEngine,
    WakeWordStore,
    _safe_extract,
    tokenize_wake_word,
    validate_wake_tokens,
    write_keyword_file,
)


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

    def test_writes_multiple_keywords(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_keyword_file(
                Path(directory),
                [WAKE_WORDS["xiao_jiang"], WAKE_WORDS["ni_hao_xiaobu"]],
            )
            content = path.read_text(encoding="utf-8")
            self.assertIn("@XIAO_JIANG", content)
            self.assertIn("@NI_HAO_XIAOBU", content)
            self.assertEqual(len(content.strip().splitlines()), 2)

    def test_tokenizes_custom_chinese_word(self):
        self.assertEqual(tokenize_wake_word("小愛小愛"), "x iǎo ài x iǎo ài")

    def test_custom_wake_word_store_persists(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokens = tokenize_wake_word("小愛小愛").split()
            tokens_path = root / "tokens.txt"
            tokens_path.write_text(
                "".join(f"{token} {index}\n" for index, token in enumerate(dict.fromkeys(tokens))),
                encoding="utf-8",
            )

            store = WakeWordStore(root / "wake_words.json")
            word = store.add("小愛小愛", tokens_path=tokens_path)
            self.assertEqual(word.key, "xiao_ai_xiao_ai")
            self.assertEqual(word.tag, "CUSTOM_XIAO_AI_XIAO_AI")

            reloaded = WakeWordStore(root / "wake_words.json")
            self.assertEqual(reloaded.words[word.key], word)
            with self.assertRaises(ValueError):
                reloaded.add("小愛小愛", tokens_path=tokens_path)
            self.assertFalse(reloaded.remove("xiao_jiang"))
            self.assertTrue(reloaded.remove(word.key))

    def test_validate_rejects_unknown_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            tokens_path = Path(directory) / "tokens.txt"
            tokens_path.write_text("x 0\niǎo 1\n", encoding="utf-8")
            validate_wake_tokens("x iǎo", tokens_path)
            with self.assertRaises(ValueError):
                validate_wake_tokens("x unknown", tokens_path)

    def test_custom_store_rejects_invalid_tag(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wake_words.json"
            path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "words": {
                            "custom_word": {
                                "tokens": "x",
                                "tag": "WRONG_TAG",
                                "display": "自訂",
                            }
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                WakeWordStore(path)

    def test_kws_variant_and_decoder_options_are_passed_through(self):
        class FakeSpotter:
            calls: ClassVar[list[dict]] = []

            def __init__(self, **kwargs):
                self.kwargs = kwargs
                FakeSpotter.calls.append(kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kws_dir = root / "kws"
            kws_dir.mkdir()
            (kws_dir / "tokens.txt").write_text(
                "x 0\niǎo 1\nj 2\niǎng 3\n",
                encoding="utf-8",
            )
            for name in [
                "encoder-epoch-13-avg-2-chunk-16-left-64.onnx",
                "decoder-epoch-13-avg-2-chunk-16-left-64.onnx",
                "joiner-epoch-13-avg-2-chunk-16-left-64.onnx",
            ]:
                (kws_dir / name).write_bytes(b"fake")

            module = types.ModuleType("sherpa_onnx")
            module.KeywordSpotter = FakeSpotter
            with patch.dict("sys.modules", {"sherpa_onnx": module}):
                WakeWordEngine(
                    model_paths=ModelPaths(kws_dir=kws_dir, speaker_model=root / "speaker.onnx"),
                    data_dir=root,
                    keyword="xiao_jiang",
                    chunk_size=16,
                    precision="fp32",
                    max_active_paths=6,
                    keywords_score=1.5,
                    keywords_threshold=0.4,
                    num_trailing_blanks=2,
                )

        self.assertIn("chunk-16-left-64.onnx", FakeSpotter.calls[-1]["encoder"])
        self.assertEqual(FakeSpotter.calls[-1]["max_active_paths"], 6)
        self.assertEqual(FakeSpotter.calls[-1]["keywords_score"], 1.5)
        self.assertEqual(FakeSpotter.calls[-1]["keywords_threshold"], 0.4)
        self.assertEqual(FakeSpotter.calls[-1]["num_trailing_blanks"], 2)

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
