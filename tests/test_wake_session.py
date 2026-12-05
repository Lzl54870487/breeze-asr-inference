import threading
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from breeze_stt.ack import AckNotifier
from breeze_stt.audio import AudioStreamError
from breeze_stt.wake_engine import WAKE_WORDS
from breeze_stt.wake_session import WakeSession, normalize_digits


class FakeStream:
    def __init__(self, chunks, check=None):
        self.chunks = list(chunks)
        self.position = 0
        self.check = check

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, block):
        if self.position >= len(self.chunks):
            raise KeyboardInterrupt
        if self.check is not None:
            self.check(self.position)
        chunk = self.chunks[self.position]
        self.position += 1
        return chunk.reshape(-1, 1), False


class FakeEngine:
    def __init__(self, hit_after=6):
        self.calls = 0
        self.hit_after = hit_after
        self.reset_calls = 0

    def accept(self, samples, sample_rate=16000):
        self.calls += 1
        return "XIAO_JIANG" if self.calls == self.hit_after else ""

    def reset(self):
        self.reset_calls += 1


class FakeVerifier:
    def embed(self, samples, sample_rate=16000):
        return np.array([1.0, 0.0], dtype=np.float32)


class FakeStore:
    def __init__(self, identified=True):
        self.users = {"alice": {}}
        self.identified = identified

    def identify(self, embedding, threshold=None, margin=0.1):
        if not self.identified:
            return None, 0.3, {"alice": 0.3}
        return "alice", 0.9, {"alice": 0.9}


class FakeAsr:
    loaded = True

    def __init__(self):
        self.texts = []

    def load(self):
        self.loaded = True

    def transcribe(self, audio):
        self.texts.append("測試")
        return "測試"


class PreloadAsr(FakeAsr):
    loaded = False

    def __init__(self):
        super().__init__()
        self.load_calls = 0
        self.started = threading.Event()

    def load(self):
        self.load_calls += 1
        self.started.set()
        self.loaded = True


class ChallengeAsr(FakeAsr):
    loaded = False

    def __init__(self):
        super().__init__()
        self.responses = ["一二三四", "測試"]

    def load(self):
        self.loaded = True

    def transcribe(self, audio):
        text = self.responses.pop(0)
        self.texts.append(text)
        return text


class WakeSessionTest(unittest.TestCase):
    def _run_session(
        self,
        store,
        chunks,
        asr=None,
        stream_check=None,
        challenge="none",
        wake_words=None,
    ):
        @contextmanager
        def fake_open_input_stream(**_kwargs):
            yield FakeStream(chunks, stream_check)

        engine = FakeEngine()
        asr = asr or FakeAsr()
        session = WakeSession(
            engine=engine,
            verifier=FakeVerifier(),
            store=store,
            asr=asr,
            wake_word=None if wake_words else WAKE_WORDS["xiao_jiang"],
            wake_words=wake_words,
            ack=AckNotifier("none"),
            threshold=0.55,
            silence=0.5,
            max_command=1.0,
            wait_command=1.0,
            challenge=challenge,
        )
        with patch("breeze_stt.wake_session.open_input_stream", fake_open_input_stream):
            with self.assertRaises(KeyboardInterrupt):
                session.run()
        return engine, asr

    def test_accepted_trigger_runs_asr(self):
        chunks = [np.zeros(1600, dtype=np.float32) for _ in range(10)] + [
            np.full(1600, 0.1, dtype=np.float32) for _ in range(25)
        ]
        engine, asr = self._run_session(FakeStore(), chunks)
        self.assertEqual(asr.texts, ["測試"])
        self.assertGreaterEqual(engine.reset_calls, 1)

    def test_rejected_speaker_skips_asr(self):
        chunks = [np.zeros(1600, dtype=np.float32) for _ in range(10)] + [
            np.full(1600, 0.1, dtype=np.float32) for _ in range(25)
        ]
        _engine, asr = self._run_session(FakeStore(identified=False), chunks)
        self.assertEqual(asr.texts, [])

    def test_accepts_multiple_wake_words(self):
        chunks = [np.zeros(1600, dtype=np.float32) for _ in range(10)] + [
            np.full(1600, 0.1, dtype=np.float32) for _ in range(25)
        ]
        _engine, asr = self._run_session(
            FakeStore(),
            chunks,
            wake_words=[
                WAKE_WORDS["xiao_jiang"],
                WAKE_WORDS["ni_hao_xiaobu"],
            ],
        )
        self.assertEqual(asr.texts, ["測試"])

    def test_asr_preload_starts_before_command_recording(self):
        chunks = [np.zeros(1600, dtype=np.float32) for _ in range(10)] + [
            np.full(1600, 0.1, dtype=np.float32) for _ in range(25)
        ]
        asr = PreloadAsr()

        def check(position):
            if position == 6:
                self.assertTrue(asr.started.wait(0.5))

        _engine, _asr = self._run_session(
            FakeStore(),
            chunks,
            asr=asr,
            stream_check=check,
        )
        self.assertEqual(asr.load_calls, 1)
        self.assertEqual(asr.texts, ["測試"])

    def test_normalize_digits(self):
        self.assertEqual(normalize_digits("一 二 3 四"), "1234")
        self.assertEqual(normalize_digits("號碼是 1 2 3 4"), "1234")

    def test_challenge_flow(self):
        zero = np.zeros(1600, dtype=np.float32)
        speech = np.full(1600, 0.1, dtype=np.float32)
        chunks = [zero] * 10 + [speech] * 10 + [zero] * 7
        chunks += [speech] * 10 + [zero] * 7
        asr = ChallengeAsr()
        with patch("breeze_stt.wake_session.secrets.choice", side_effect=list("1234")):
            _engine, _asr = self._run_session(
                FakeStore(),
                chunks,
                asr=asr,
                challenge="digits",
            )
        self.assertEqual(asr.texts, ["一二三四", "測試"])

    def test_audio_stream_error_returns_error(self):
        with patch(
            "breeze_stt.wake_session.open_input_stream",
            side_effect=AudioStreamError("no mic"),
        ):
            with patch("breeze_stt.wake_session.sys.stderr"):
                session = WakeSession(
                    engine=FakeEngine(),
                    verifier=FakeVerifier(),
                    store=FakeStore(),
                    asr=FakeAsr(),
                    wake_word=WAKE_WORDS["xiao_jiang"],
                    ack=AckNotifier("none"),
                )
                self.assertEqual(session.run(), 1)

    def test_no_users_returns_error(self):
        with patch("breeze_stt.wake_session.sys.stderr"):
            session = WakeSession(
                engine=FakeEngine(),
                verifier=FakeVerifier(),
                store=type("EmptyStore", (), {"users": {}})(),
                asr=FakeAsr(),
                wake_word=WAKE_WORDS["xiao_jiang"],
                ack=AckNotifier("none"),
            )
            self.assertEqual(session.run(), 1)


if __name__ == "__main__":
    unittest.main()
