import unittest

from breeze_stt.cli import build_parser


class RunCliTest(unittest.TestCase):
    def test_wake_defaults(self):
        args = build_parser().parse_args(["wake"])
        self.assertEqual(args.command, "wake")
        self.assertIsNone(args.keyword)
        self.assertIsNone(args.threshold)
        self.assertEqual(args.beam_size, 5)
        self.assertEqual(args.ack, "toast")

    def test_voiceprint_options(self):
        args = build_parser().parse_args(
            [
                "enroll",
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

    def test_xiao_jiang_keyword(self):
        args = build_parser().parse_args(["wake", "--keyword", "xiao_jiang"])
        self.assertEqual(args.keyword, "xiao_jiang")

    def test_asr_prompt_options(self):
        args = build_parser().parse_args(
            ["file", "a.wav", "--initial-prompt", "開會", "--hotwords", "Breeze"]
        )
        self.assertEqual(args.initial_prompt, "開會")
        self.assertEqual(args.hotwords, "Breeze")

    def test_no_command_has_mic_option_defaults(self):
        args = build_parser().parse_args([])
        self.assertIsNone(args.command)
        self.assertIsNone(args.device)
        self.assertIsNone(args.duration)
        self.assertEqual(args.compute_type, "float16")


if __name__ == "__main__":
    unittest.main()
