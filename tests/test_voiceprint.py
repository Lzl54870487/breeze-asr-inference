import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from breeze_stt.voiceprint import UserStore, normalize_embedding


class UserStoreTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "users.json"
        self.store = UserStore(self.path)

    def tearDown(self):
        self.directory.cleanup()

    def test_add_and_identify(self):
        self.store.add("alice", [[1.0, 0.0, 0.0]], threshold=0.6)
        self.store.add("bob", [[0.0, 1.0, 0.0]], threshold=0.6)

        user, score, scores = self.store.identify(
            np.array([0.9, 0.1, 0.0]), threshold=0.6, margin=0.1
        )
        self.assertEqual(user, "alice")
        self.assertAlmostEqual(score, 0.9939, places=3)
        self.assertAlmostEqual(scores["bob"], 0.1104, places=3)

    def test_rejects_when_margin_is_too_small(self):
        self.store.add("alice", [[1.0, 0.0]], threshold=0.6)
        self.store.add("bob", [[1.0, 0.0]], threshold=0.6)
        user, _score, _scores = self.store.identify(
            np.array([1.0, 0.0]), threshold=0.6, margin=0.1
        )
        self.assertIsNone(user)

    def test_remove(self):
        self.store.add("alice", [[1.0, 0.0]], threshold=0.6)
        self.assertTrue(self.store.remove("alice"))
        self.assertFalse(self.store.remove("alice"))
        self.assertFalse(self.store.users)

    def test_per_user_threshold_and_override(self):
        self.store.add("alice", [[1.0, 0.0]], threshold=0.9)
        user, _score, _scores = self.store.identify(
            np.array([0.8, 0.6], dtype=np.float32)
        )
        self.assertIsNone(user)

        user, _score, _scores = self.store.identify(
            np.array([0.8, 0.6], dtype=np.float32), threshold=0.5
        )
        self.assertEqual(user, "alice")

    def test_persists_json(self):
        self.store.add("alice", [[1.0, 0.0]], threshold=0.65, keyword="hey_breeze")
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(data["users"]["alice"]["threshold"], 0.65)
        self.assertEqual(data["users"]["alice"]["keyword"], "hey_breeze")

    def test_normalize_rejects_zero_vector(self):
        with self.assertRaises(ValueError):
            normalize_embedding([0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
