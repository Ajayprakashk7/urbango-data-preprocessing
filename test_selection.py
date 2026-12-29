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
