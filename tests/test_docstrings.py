import dataclasses
import importlib
import inspect
import unittest

MODULES = [
    "breeze_stt",
    "breeze_stt.ack",
    "breeze_stt.asr",
    "breeze_stt.audio",
    "breeze_stt.cli",
    "breeze_stt.devices",
    "breeze_stt.enrollment",
    "breeze_stt.voiceprint",
    "breeze_stt.wake_engine",
    "breeze_stt.wake_session",
]


class DocstringTest(unittest.TestCase):
    def test_modules_and_public_objects_have_docstrings(self):
        for module_name in MODULES:
            module = importlib.import_module(module_name)
            self.assertTrue(module.__doc__, f"{module_name} module docstring")

            for name, obj in inspect.getmembers(module):
                if name.startswith("_") or getattr(obj, "__module__", None) != module.__name__:
                    continue

                if inspect.isfunction(obj):
                    self.assertTrue(obj.__doc__, f"{module_name}.{name} docstring")
                elif inspect.isclass(obj):
                    self.assertTrue(obj.__doc__, f"{module_name}.{name} docstring")
                    for method_name, method in inspect.getmembers(obj):
                        if method_name.startswith("_") and method_name != "__init__":
                            continue
                        if method_name == "__init__" and "__init__" not in obj.__dict__:
                            continue
                        if method_name == "__init__" and dataclasses.is_dataclass(obj):
                            continue
                        if isinstance(method, property):
                            self.assertTrue(
                                method.fget.__doc__,
                                f"{module_name}.{name}.{method_name} docstring",
                            )
                        elif inspect.isfunction(method):
                            self.assertTrue(
                                method.__doc__,
                                f"{module_name}.{name}.{method_name} docstring",
                            )


if __name__ == "__main__":
    unittest.main()
