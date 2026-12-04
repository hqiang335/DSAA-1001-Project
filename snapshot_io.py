"""Read and verify the historical snapshot from the project data directory."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


def metadata_path(directory):
    directory = Path(directory)
    submission = directory / "download_metadata.json"
    return submission if submission.is_file() else directory / "snapshot_metadata.json"


def read_historical_csv(directory, *, usecols=None):
    directory = Path(directory)
    metadata = json.loads(metadata_path(directory).read_text(encoding="utf-8"))
    filename = metadata["csv_file"]
    if filename != Path(filename).name:
        raise ValueError("The historical CSV must be inside the project data directory.")
    path = directory / filename
    with ExitStack() as resources:
        if path.is_file():
            source = resources.enter_context(path.open("rb"))
        else:
            archive = resources.enter_context(ZipFile(directory / "food_inspections_snapshot.zip"))
            source = resources.enter_context(archive.open(filename))
        digest = sha256()
        for block in iter(lambda: source.read(2**20), b""):
            digest.update(block)
        if digest.hexdigest() != metadata["csv_sha256"]:
            raise ValueError("The historical CSV does not match its recorded checksum.")
        source.seek(0)
        frame = pd.read_csv(source, usecols=usecols, dtype="string")
    if len(frame) != metadata["row_count"]:
        raise ValueError("The historical CSV does not match its recorded row count.")
    return frame, metadata
