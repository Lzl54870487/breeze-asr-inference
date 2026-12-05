import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from breeze_stt.audio import CommandRecorder, load_audio, resample, rms


class FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    def read(self, block):
        if self._chunks:
            chunk = self._chunks.pop(0)
        else:
            chunk = np.zeros(block, dtype=np.float32)
        return chunk.reshape(-1, 1), False


class AudioTest(unittest.TestCase):
    def test_resample_downsample_length_and_finiteness(self):
        samples = np.sin(np.linspace(0, 2 * np.pi * 440, 48000)).astype(np.float32)
        result = resample(samples, 48000, 16000)
        self.assertEqual(result.size, 16000)
        self.assertTrue(np.isfinite(result).all())

    def test_resample_edge_cases(self):
        self.assertEqual(resample(np.zeros(0, dtype=np.float32), 48000).size, 0)
        self.assertEqual(resample(np.array([0.5], dtype=np.float32), 48000).size, 1)

    def test_rms(self):
        self.assertAlmostEqual(rms(np.array([0.5, -0.5], dtype=np.float32)), 0.5)
        self.assertEqual(rms(np.zeros(0, dtype=np.float32)), 0.0)

    def test_load_audio_resamples_stereo(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stereo.wav"
            signal = np.zeros((48000, 2), dtype=np.float32)
            signal[:, 0] = 0.1
            signal[:, 1] = 0.1
            sf.write(path, signal, 48000)
            audio = load_audio(path)
            self.assertEqual(audio.ndim, 1)
            self.assertAlmostEqual(audio.size, 16000, delta=2)

    def test_command_recorder_stops_after_silence(self):
        speech = np.full(1600, 0.1, dtype=np.float32)
        silence = np.zeros(1600, dtype=np.float32)
        stream = FakeStream([speech, speech, speech] + [silence] * 10)
        recorder = CommandRecorder(silence=0.3, max_seconds=2.0, wait_seconds=1.0)
        audio, spoke = recorder.record(stream, np.zeros(1600, dtype=np.float32))
        self.assertTrue(spoke)
        self.assertGreater(audio.size, 1600)


if __name__ == "__main__":
    unittest.main()
