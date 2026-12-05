import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from breeze_stt.audio import (
    AudioStreamError,
    CommandRecorder,
    load_audio,
    open_input_stream,
    resample,
    rms,
)


class FakePortAudioError(Exception):
    """PortAudio failure used by fake input streams."""


class FakeInputStream:
    def __init__(self, owner, *, samplerate, **_kwargs):
        self.owner = owner
        self.samplerate = samplerate
        self.read_frames = []

    def __enter__(self):
        if self.samplerate in self.owner.fail_rates:
            raise FakePortAudioError(f"{self.samplerate} unsupported")
        return self

    def __exit__(self, *_args):
        return False

    def read(self, frames):
        self.read_frames.append(frames)
        return np.zeros((frames, 1), dtype=np.float32), False


class FakeSoundDevice:
    PortAudioError = FakePortAudioError

    def __init__(self, fail_rates=()):
        self.fail_rates = set(fail_rates)
        self.streams = []

    def InputStream(self, **kwargs):
        stream = FakeInputStream(self, **kwargs)
        self.streams.append(stream)
        return stream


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

    def test_open_input_stream_falls_back_and_resamples(self):
        sounddevice = FakeSoundDevice(fail_rates={16000})
        with patch("breeze_stt.audio._sounddevice", return_value=sounddevice):
            with patch("breeze_stt.audio.get_input_samplerate", return_value=48000):
                with open_input_stream(device=3) as stream:
                    audio, overflow = stream.read(1600)

        self.assertFalse(overflow)
        self.assertEqual(audio.shape, (1600, 1))
        self.assertEqual([item.samplerate for item in sounddevice.streams], [16000, 48000])
        self.assertEqual(sounddevice.streams[1].read_frames, [4800])

    def test_open_input_stream_reports_when_all_rates_fail(self):
        sounddevice = FakeSoundDevice(fail_rates={16000, 48000})
        with patch("breeze_stt.audio._sounddevice", return_value=sounddevice):
            with patch("breeze_stt.audio.get_input_samplerate", return_value=48000):
                with self.assertRaises(AudioStreamError):
                    with open_input_stream():
                        pass

    def test_open_input_stream_uses_requested_rate_first(self):
        sounddevice = FakeSoundDevice()
        with patch("breeze_stt.audio._sounddevice", return_value=sounddevice):
            with patch("breeze_stt.audio.get_input_samplerate", return_value=48000):
                with open_input_stream(target_samplerate=48000) as stream:
                    stream.read(4800)

        self.assertEqual([item.samplerate for item in sounddevice.streams], [48000])

    def test_open_input_stream_reports_portaudio_import_error(self):
        with patch("breeze_stt.audio._sounddevice", side_effect=OSError("missing")):
            with self.assertRaisesRegex(AudioStreamError, "PortAudio"):
                with open_input_stream():
                    pass


if __name__ == "__main__":
    unittest.main()
