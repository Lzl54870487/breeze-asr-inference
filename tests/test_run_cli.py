import unittest

from run import build_parser


class RunCliTest(unittest.TestCase):
    def test_wake_defaults(self):
        args = build_parser().parse_args(["--wake"])
        self.assertTrue(args.wake)
        self.assertIsNone(args.keyword)
        self.assertIsNone(args.threshold)
        self.assertEqual(args.beam_size, 5)

    def test_voiceprint_options(self):
        args = build_parser().parse_args(
            [
                "--enroll",
                "alice",
                "--keyword",
                "ni_hao_xiaobu",
                "--threshold",
                "0.65",
                "--sv-threads",
                "2",
            ]
        )
        self.assertEqual(args.enroll, "alice")
        self.assertEqual(args.keyword, "ni_hao_xiaobu")
        self.assertAlmostEqual(args.threshold, 0.65)
        self.assertEqual(args.sv_threads, 2)


if __name__ == "__main__":
    unittest.main()
