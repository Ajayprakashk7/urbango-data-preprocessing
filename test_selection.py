from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from input_selection import select_input

class Selection(unittest.TestCase):
    def test_multiple_raw_files(self):
        with TemporaryDirectory() as root:
            for name in ("a.csv","b.csv","UrbanGo_A1_cleaned.csv"):
                (Path(root)/name).touch()
            with self.assertRaises(ValueError):
                select_input(root)
            self.assertEqual(select_input(root,"a.csv"),str(Path(root)/"a.csv"))
            with self.assertRaises(ValueError):
                select_input(root,"UrbanGo_A1_cleaned.csv")

    def test_no_submission_materials(self):
        from subprocess import check_output
        tracked = check_output(["git","ls-files"]).decode().splitlines()
        for name in ("Part3_scorecard.txt","Assignment1_Report.docx","profiling_report.html","UrbanGo_A1_cleaned.csv"):
            self.assertNotIn(name, tracked)
        for name in ("README.md","Assignment_A1_solution.py"):
            self.assertNotIn("@wilp.", Path(name).read_text())
