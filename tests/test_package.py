"""Keep the source submission usable without bundling local experiment data."""

import ast
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from src.package import package


class SubmissionTest(unittest.TestCase):
    def test_code_archive_is_self_contained_and_has_no_run_artifacts(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "code.zip"
            package("code", path)
            with self.assertRaises(FileExistsError):
                package("code", path)
            with ZipFile(path) as archive:
                names = set(archive.namelist())
                self.assertTrue(
                    {
                        "app.py",
                        "requirements.txt",
                        "README.md",
                        "src/prepare_data.py",
                        "src/run_p2.py",
                        "configs/models.yaml",
                        "report/variants.py",
                    }
                    <= names
                )
                for name in names:
                    self.assertFalse(name.startswith(("runs/", "outputs/", "data/", "dataset/raw/")))
                    self.assertNotIn("__pycache__", name)
                    self.assertIn(Path(name).suffix, {"", ".py", ".md", ".yaml", ".txt", ".ipynb"})
                    if name.endswith(".ipynb"):
                        for cell in json.loads(archive.read(name))["cells"]:
                            self.assertFalse(cell.get("outputs"))
                            self.assertIsNone(cell.get("execution_count"))
                            if cell["cell_type"] == "code":
                                code = "".join(
                                    line for line in cell["source"] if not line.startswith("%")
                                )
                                ast.parse(code, filename=name)
