"""Audio device discovery and stable selection."""

from __future__ import annotations

from dataclasses import dataclass


class AudioDeviceError(ValueError):
    """Raised when an input device cannot be resolved."""


@dataclass(frozen=True)
class AudioDevice:
    """One sounddevice input endpoint.

    Attributes:
        index: sounddevice device index.
        name: Endpoint name reported by PortAudio.
        hostapi: Host API name, such as ``MME`` or ``Windows WASAPI``.
        max_input_channels: Number of available input channels.
        default_samplerate: Preferred input rate reported by PortAudio.
    """

    index: int
    name: str
    hostapi: str
    max_input_channels: int
    default_samplerate: float

    @property
    def label(self) -> str:
        """Return a human-readable device label."""
        return f"[{self.index}] {self.name} ({self.hostapi})"


_BLUETOOTH_TOKENS = (
    "headset",
    "hands-free",
    "bthhfenum",
    "bluetooth",
    "soundcore",
    "airpods",
)
_VIRTUAL_TOKENS = (
    "virtual",
    "sound mapper",
    "音效對應表",
    "主要音效擷取",
    "stereo mix",
    "sonar",
    " vac",
    "intelligo",
    "sound tune",
    "stream",
)


def _matches(name: str, tokens: tuple[str, ...]) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in tokens)


def _host_priority(hostapi: str, role: str) -> int:
    hostapi = hostapi.lower()
    if role == "headset":
        order = ("wasapi", "directsound", "mme", "wdm-ks")
    else:
        order = ("mme", "directsound", "wasapi", "wdm-ks")
    for position, token in enumerate(order):
        if token in hostapi:
            return len(order) - position
    return 0


def _laptop_score(device: AudioDevice) -> int:
    lowered = device.name.lower()
    score = _host_priority(device.hostapi, "laptop") * 10
    if "microphone array" in lowered:
        score += 20
    if "realtek" in lowered:
        score += 15
    if "intel" in lowered:
        score += 10
    if "microphone" in lowered:
        score += 5
    return score


class AudioDeviceManager:
    """Resolve an input device by index, name fragment, or role."""

    def __init__(
        self,
        devices: list[AudioDevice] | None = None,
        default_input: int | None = None,
    ) -> None:
        """Create a manager from an explicit or previously enumerated device list.

        Args:
            devices: Optional pre-built list, useful for tests.
            default_input: Optional default input index.
        """
        self.inputs = list(devices or [])
        self.default_input = default_input

    @classmethod
    def from_sounddevice(cls) -> AudioDeviceManager:
        """Enumerate input devices from the running sounddevice/PortAudio host."""
        import sounddevice as sd

        hostapis = sd.query_hostapis()
        devices = []
        for index, item in enumerate(sd.query_devices()):
            if item["max_input_channels"] <= 0:
                continue
            devices.append(
                AudioDevice(
                    index=index,
                    name=str(item["name"]),
                    hostapi=str(hostapis[item["hostapi"]]["name"]),
                    max_input_channels=int(item["max_input_channels"]),
                    default_samplerate=float(item["default_samplerate"]),
                )
            )
        try:
            default_input = int(sd.default.device[0])
        except (TypeError, ValueError, IndexError):
            default_input = None
        return cls(devices, default_input)

    @property
    def default_device(self) -> AudioDevice | None:
        """Return the system default input device when it is available."""
        if self.default_input is None:
            return None
        return next(
            (device for device in self.inputs if device.index == self.default_input),
            None,
        )

    def resolve(self, spec: str | int | None) -> AudioDevice:
        """Resolve an index, name fragment, role, or ``default`` to a device.

        Args:
            spec: Device index, name fragment, ``laptop``, ``headset`` or ``default``.

        Returns:
            The matching input device.

        Raises:
            AudioDeviceError: If no input device matches.
        """
        if not self.inputs:
            raise AudioDeviceError("找不到任何音訊輸入裝置")

        if spec is None or str(spec).strip().lower() in {"", "auto", "default", "system"}:
            return self.default_device or self.inputs[0]

        text = str(spec).strip()
        if text.isdigit():
            index = int(text)
            for device in self.inputs:
                if device.index == index:
                    return device
            raise AudioDeviceError(f"裝置編號 {index} 不是可用的輸入裝置")

        lowered = text.lower()
        if lowered in {"laptop", "builtin", "internal"}:
            candidates = [
                device
                for device in self.inputs
                if not _matches(device.name, _BLUETOOTH_TOKENS)
                and not _matches(device.name, _VIRTUAL_TOKENS)
            ]
            if candidates:
                return max(candidates, key=_laptop_score)
            raise AudioDeviceError("找不到筆電／內建麥克風")

        if lowered in {"headset", "bluetooth", "bt"}:
            candidates = [
                device for device in self.inputs if _matches(device.name, _BLUETOOTH_TOKENS)
            ]
            if candidates:
                return max(
                    candidates,
                    key=lambda device: _host_priority(device.hostapi, "headset"),
                )
            raise AudioDeviceError("找不到藍牙／耳機麥克風")

        matches = [device for device in self.inputs if lowered in device.name.lower()]
        if len(matches) == 1:
            return matches[0]
        if matches:
            if self.default_device in matches:
                return self.default_device
            return matches[0]

        choices = ", ".join(device.label for device in self.inputs)
        raise AudioDeviceError(f"找不到符合「{spec}」的輸入裝置。可用裝置：{choices}")
