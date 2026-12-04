"""Official strategy parser checks. Competing QUERY_STRATEGY names are retired."""
import importlib
import sys
import types
import unittest
from pathlib import Path

_VIDEO = Path(__file__).resolve().parents[1]


def _install_pkg(name: str, path: Path) -> None:
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    module.__package__ = name
    sys.modules[name] = module


def _load_revis_modules():
    if "revis.modeling.proposed_query_strategy" not in sys.modules:
        _install_pkg("revis", _VIDEO / "revis")
        _install_pkg("revis.modeling", _VIDEO / "revis" / "modeling")
        _install_pkg("revis.modeling.backbone", _VIDEO / "revis" / "modeling" / "backbone")
        _install_pkg("revis.modeling.decoders", _VIDEO / "revis" / "modeling" / "decoders")
        _install_pkg("revis.utils", _VIDEO / "revis" / "utils")
    importlib.import_module("revis.modeling.proposed_query_strategy")


_load_revis_modules()

from revis.modeling.proposed_query_strategy import parse_query_strategy  # noqa: E402


class ParseTest(unittest.TestCase):
    def test_parse_query_strategy(self):
        self.assertEqual(parse_query_strategy("revis"), "revis")
        self.assertEqual(parse_query_strategy("adaptive_pareto"), "revis")
        self.assertEqual(parse_query_strategy("pmt"), "revis")
        with self.assertRaises(ValueError):
            parse_query_strategy("original")
        with self.assertRaises(ValueError):
            parse_query_strategy("proposed")
        with self.assertRaises(ValueError):
            parse_query_strategy("fixed_correction")


if __name__ == "__main__":
    unittest.main()
