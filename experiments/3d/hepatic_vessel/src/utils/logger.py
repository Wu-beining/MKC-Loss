from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Optional

SummaryWriter = None


class ExperimentLogger:
    def __init__(self, out_dir: Path, use_tensorboard: bool = True, use_csv: bool = True) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.use_csv = bool(use_csv)
        self.csv_path = self.out_dir / "metrics.csv"
        self._csv_file = None
        self._csv_writer = None
        self._fieldnames = None

        self.tb_writer = None
        if use_tensorboard:
            global SummaryWriter
            if SummaryWriter is None:
                try:
                    from torch.utils.tensorboard import SummaryWriter as TorchSummaryWriter

                    SummaryWriter = TorchSummaryWriter
                except ModuleNotFoundError:
                    SummaryWriter = False
            if SummaryWriter:
                self.tb_writer = SummaryWriter(log_dir=str(self.out_dir / "tb"))

    def _init_csv(self, metrics: Dict[str, float]) -> None:
        if not self.use_csv or self._csv_writer is not None:
            return
        self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._fieldnames = ["epoch"] + sorted(metrics.keys())
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._fieldnames)
        self._csv_writer.writeheader()

    def _expand_csv_headers_if_needed(self, metrics: Dict[str, float]) -> None:
        if not self.use_csv or self._csv_writer is None or self._fieldnames is None:
            return

        missing = sorted(k for k in metrics.keys() if k not in self._fieldnames)
        if not missing:
            return

        existing_rows = []
        if self.csv_path.exists():
            with self.csv_path.open("r", newline="", encoding="utf-8") as f:
                existing_rows = list(csv.DictReader(f))

        if self._csv_file is not None:
            self._csv_file.close()

        self._fieldnames = ["epoch"] + sorted(set(self._fieldnames[1:]) | set(metrics.keys()))
        self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._fieldnames)
        self._csv_writer.writeheader()
        for row in existing_rows:
            self._csv_writer.writerow(row)
        self._csv_file.flush()

    def log(self, epoch: int, metrics: Dict[str, float]) -> None:
        self._init_csv(metrics)
        self._expand_csv_headers_if_needed(metrics)

        if self.use_csv and self._csv_writer is not None:
            row = {"epoch": epoch}
            row.update({k: float(v) for k, v in metrics.items()})
            self._csv_writer.writerow(row)
            self._csv_file.flush()

        if self.tb_writer is not None:
            for k, v in metrics.items():
                self.tb_writer.add_scalar(k, float(v), epoch)

    def close(self) -> None:
        if self.tb_writer is not None:
            self.tb_writer.close()
        if self._csv_file is not None:
            self._csv_file.close()
