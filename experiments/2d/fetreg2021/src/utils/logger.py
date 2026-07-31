from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping


class ExperimentLogger:
    def __init__(self, out_dir: str | Path, csv_log: bool = True) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.csv_log = bool(csv_log)
        self.csv_path = self.out_dir / "metrics.csv"
        self._fieldnames: list[str] | None = None

    def log(self, epoch: int, metrics: Mapping[str, float]) -> None:
        if not self.csv_log:
            return
        row = {"epoch": int(epoch), **{k: float(v) for k, v in metrics.items()}}
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self._fieldnames)
                writer.writeheader()
        else:
            for key in row:
                if key not in self._fieldnames:
                    self._fieldnames.append(key)
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames)
            writer.writerow(row)
