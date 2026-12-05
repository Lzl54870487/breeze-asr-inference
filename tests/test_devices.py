import unittest

from breeze_stt.devices import AudioDevice, AudioDeviceError, AudioDeviceManager


def device(index, name, hostapi="Windows MME", channels=1):
    return AudioDevice(index, name, hostapi, channels, 44100.0)


class AudioDeviceManagerTest(unittest.TestCase):
    def setUp(self):
        self.devices = [
            device(0, "Microsoft 音效對應表 - Input"),
            device(1, "Headset (soundcore Liberty 4 NC)"),
            device(2, "Microphone Array (Intel Smart Sound)"),
            device(3, "Microphone Array (Intel Smart Sound)", "Windows WASAPI"),
            device(4, "SteelSeries Sonar - Microphone"),
            device(5, "Headset (soundcore Liberty 4 NC)", "Windows WASAPI"),
            device(6, "Microphone (Realtek HD Audio)", "Windows WDM-KS"),
        ]
        self.manager = AudioDeviceManager(self.devices, default_input=1)

    def test_default_and_index(self):
        self.assertEqual(self.manager.resolve(None).index, 1)
        self.assertEqual(self.manager.resolve("default").index, 1)
        self.assertEqual(self.manager.resolve("2").index, 2)
        self.assertEqual(self.manager.resolve(3).index, 3)

    def test_laptop_prefers_builtin_microphone(self):
        self.assertEqual(self.manager.resolve("laptop").index, 2)

    def test_headset_prefers_wasapi(self):
        self.assertEqual(self.manager.resolve("headset").index, 5)

    def test_name_fragment(self):
        self.assertEqual(self.manager.resolve("Realtek").index, 6)

    def test_invalid_choices(self):
        with self.assertRaises(AudioDeviceError):
            self.manager.resolve("99")
        with self.assertRaises(AudioDeviceError):
            self.manager.resolve("does-not-exist")

    def test_no_inputs(self):
        with self.assertRaises(AudioDeviceError):
            AudioDeviceManager([]).resolve("laptop")


if __name__ == "__main__":
    unittest.main()
