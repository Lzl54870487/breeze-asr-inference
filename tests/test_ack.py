import unittest

from breeze_stt.ack import AckNotifier


class AckNotifierTest(unittest.TestCase):
    def test_text_and_none_modes(self):
        AckNotifier("text").notify("在")
        AckNotifier("none").notify("在")

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            AckNotifier("unknown")

    def test_invalid_duration(self):
        with self.assertRaises(ValueError):
            AckNotifier("text", duration_ms=100)


if __name__ == "__main__":
    unittest.main()
