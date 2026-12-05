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

    def test_wake_kws_options(self):
        args = build_parser().parse_args(
            [
                "wake",
                "--kws-profile",
                "low-power",
                "--kws-chunk-size",
                "16",
                "--kws-score",
                "1.2",
                "--kws-threshold",
                "0.3",
                "--challenge",
                "digits",
            ]
        )
        self.assertEqual(args.kws_profile, "low-power")
        self.assertEqual(args.kws_chunk_size, 16)
        self.assertAlmostEqual(args.kws_score, 1.2)
        self.assertAlmostEqual(args.kws_threshold, 0.3)
        self.assertEqual(args.challenge, "digits")

    def test_keywords_add_parser(self):
        args = build_parser().parse_args(
            [
                "keywords",
                "add",
                "小愛小愛",
                "--tokens",
                "x iǎo ài x iǎo ài",
                "--key",
                "xiao_ai_xiao_ai",
            ]
        )
        self.assertEqual(args.keyword_action, "add")
        self.assertEqual(args.keyword_text, "小愛小愛")
        self.assertEqual(args.keyword_tokens, "x iǎo ài x iǎo ài")
        self.assertEqual(args.keyword_key, "xiao_ai_xiao_ai")


if __name__ == "__main__":
    unittest.main()
