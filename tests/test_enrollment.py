import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from breeze_stt.enrollment import EnrollmentService
from breeze_stt.voiceprint import UserStore
from breeze_stt.wake_engine import WAKE_WORDS


class FakeVerifier:
    def embed(self, samples, sample_rate=16000):
        return np.array([1.0, 0.0], dtype=np.float32)


class EnrollmentServiceTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.paths = []
        for index in range(2):
            path = Path(self.directory.name) / f"{index}.wav"
            sf.write(path, np.zeros(16000, dtype=np.float32), 16000)
            self.paths.append(str(path))

    def tearDown(self):
        self.directory.cleanup()

    def _service(self):
        return EnrollmentService(
            verifier=FakeVerifier(),
            store=UserStore(Path(self.directory.name) / "users.json"),
            wake_word=WAKE_WORDS["xiao_jiang"],
            count=2,
            threshold=0.55,
        )

    def test_enroll_from_files(self):
        self.assertEqual(self._service().enroll("alice", self.paths), 0)
        store = UserStore(Path(self.directory.name) / "users.json")
        self.assertIn("alice", store.users)

    def test_enroll_requires_two_files(self):
        self.assertEqual(self._service().enroll("alice", [self.paths[0]]), 1)

    def test_enroll_from_microphone(self):
        service = self._service()
        with patch("breeze_stt.enrollment.sys.stdin.isatty", return_value=True):
            with patch("breeze_stt.enrollment.select_device", return_value=0):
                with patch(
                    "breeze_stt.enrollment.record_audio",
                    return_value=np.zeros(16000, dtype=np.float32),
                ):
                    with patch("breeze_stt.enrollment.input", return_value=""):
                        self.assertEqual(service.enroll("bob"), 0)
        self.assertIn("bob", UserStore(Path(self.directory.name) / "users.json").users)


if __name__ == "__main__":
    unittest.main()
