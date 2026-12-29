from pathlib import Path


def select_input(directory, name=None):
    root = Path(directory)
    files = [p for p in root.glob("*.csv") if p.is_file() and p.name != "UrbanGo_A1_cleaned.csv"]
    if name:
        files = [p for p in files if p.name == name]
    if len(files) != 1:
        raise ValueError("Select one raw CSV with URBANGO_INPUT")
    return str(files[0])
