import unittest
from unittest.mock import patch

import numpy as np

from breeze_stt.asr import AsrEngine, clean_transcript


class AsrEngineTest(unittest.TestCase):
    def test_clean_transcript(self):
        self.assertEqual(clean_transcript("  你好  \n\n 世界 \n"), "你好\n世界")

    def test_empty_audio_does_not_load_model(self):
        engine = AsrEngine()
        self.assertEqual(engine.transcribe(np.zeros(0, dtype=np.float32)), "")
        self.assertFalse(engine.loaded)

    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            AsrEngine(compute_type="bad")
        with self.assertRaises(ValueError):
            AsrEngine(cpu_threads=0)
        with self.assertRaises(ValueError):
            AsrEngine(beam_size=0)

    def test_prompt_options(self):
        engine = AsrEngine(initial_prompt="開會", hotwords="Breeze ASR 25")
        self.assertEqual(engine.initial_prompt, "開會")
        self.assertEqual(engine.hotwords, "Breeze ASR 25")

    def test_missing_faster_whisper_is_reported_as_runtime_error(self):
        engine = AsrEngine()
        with patch("builtins.__import__", side_effect=ImportError("missing")):
            with self.assertRaisesRegex(RuntimeError, "faster-whisper"):
                engine.load()


if __name__ == "__main__":
    unittest.main()
