"""Regression tests for the no-EVA, no-Stage-2 SNAP continuation."""
import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
ROUNDING_ONLY = ROOT / "recovery/experiment008/rounding_only.py"
APPEND_ADAPTER = ROOT / "recovery/experiment008/append_rounding_results.py"


class RoundingOnlyTests(unittest.TestCase):
    def test_continuation_calls_only_the_rounding_runner(self):
        tree = ast.parse(ROUNDING_ONLY.read_text(encoding="utf-8"))
        imported = set()
        called = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    called.add(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    called.add(node.func.attr)

        forbidden = {
            "solve_eva", "verify_published_graph", "verify_campaign",
            "run_campaign", "run_worker", "run_graph",
        }
        self.assertFalse(forbidden.intersection(imported))
        self.assertFalse(forbidden.intersection(called))
        self.assertIn("run_rounding", imported)
        self.assertIn("GraphBackup", imported)
        self.assertIn("save_rounding_checkpoint", imported)

    def test_publication_restore_does_not_recompute_cut_objective(self):
        tree = ast.parse(APPEND_ADAPTER.read_text(encoding="utf-8"))
        graph_backup = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "GraphBackup"
        )
        validate = next(
            node for node in graph_backup.body
            if isinstance(node, ast.FunctionDef) and node.name == "validate"
        )
        called = {
            node.func.id for node in ast.walk(validate)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertNotIn("cut_weight", called)


if __name__ == "__main__":
    unittest.main()
