"""Find the competition files in a folder, or download them with the official Kaggle CLI.

Downloading needs the ``kaggle`` package and an API token (``~/.kaggle/kaggle.json`` or the KAGGLE_USERNAME and
KAGGLE_KEY environment variables) and the competition's rules accepted on kaggle.com. NeuroForge never submits
for you: it writes ``submission.csv`` and prints the command to submit it yourself.
"""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

TABLE = (".csv", ".tsv", ".parquet")


@dataclass
class CompetitionFiles:
    folder: Path
    train: Path
    test: Path | None
    sample: Path | None
    target: str | None
    id_col: str | None

    def to_dict(self) -> dict[str, str | None]:
        return {k: (str(v) if v is not None else None) for k, v in self.__dict__.items()}


def _pick(files: list[Path], *words: str) -> Path | None:
    for w in words:
        for f in files:
            if f.stem.lower() == w:
                return f
    for w in words:
        for f in files:
            if w in f.stem.lower():
                return f
    return None


def find_files(folder: str | Path, target: str | None = None) -> CompetitionFiles:
    d = Path(folder)
    files = sorted(p for p in d.rglob("*") if p.suffix.lower() in TABLE)
    train = _pick(files, "train", "training")
    if train is None:
        raise FileNotFoundError(f"no train file in {d} (looked for train.csv)")
    sample = _pick(
        [f for f in files if f != train], "sample_submission", "samplesubmission", "sample", "submission"
    )
    test = _pick([f for f in files if f not in (train, sample)], "test", "testing")
    id_col = None
    if sample is not None:
        cols = list(pd.read_csv(sample, nrows=1).columns)
        id_col = cols[0]
        if target is None and len(cols) == 2:
            target = cols[1]
    if target is None:
        tr_cols = list(pd.read_csv(train, nrows=1).columns) if train.suffix == ".csv" else []
        te_cols = (
            list(pd.read_csv(test, nrows=1).columns) if test is not None and test.suffix == ".csv" else []
        )
        only = [c for c in tr_cols if c not in te_cols]
        if len(only) == 1:
            target = only[0]
    return CompetitionFiles(d, train, test, sample, target, id_col)


def download(competition: str, folder: str | Path) -> Path:
    exe = shutil.which("kaggle")
    if exe is None:
        raise RuntimeError("the Kaggle CLI is not installed: pip install kaggle, then add your API token")
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [exe, "competitions", "download", "-c", competition, "-p", str(d)],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            (proc.stderr or proc.stdout).strip()[:400]
            + "\n(Check your API token and that you accepted the competition rules on kaggle.com.)"
        )
    for z in d.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(d)
    return d


def submit_command(competition: str, path: str | Path, message: str = "NeuroForge Competition mode") -> str:
    return f'kaggle competitions submit -c {competition} -f "{path}" -m "{message}"'
