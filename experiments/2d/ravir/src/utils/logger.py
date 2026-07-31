from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Optional

try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:
    SummaryWriter = None


class ExperimentLogger:
    def __init__(
        self,
        out_dir: Path,
        use_tensorboard: bool = True,
        use_csv: bool = True,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.use_csv = use_csv
        self.csv_path = self.out_dir / "metrics.csv"
        self._csv_file = None
        self._csv_writer = None

        self.tb_writer = SummaryWriter(log_dir=str(self.out_dir / "tb")) if use_tensorboard and SummaryWriter else None

    def _init_csv_if_needed(self, metrics: Dict[str, float]) -> None:
        if not self.use_csv:
            return
        if self._csv_writer is None:
            self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
            headers = ["epoch"] + sorted(metrics.keys())
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=headers)
            self._csv_writer.writeheader()

    def log(self, epoch: int, metrics: Dict[str, float]) -> None:
        self._init_csv_if_needed(metrics)

        if self.use_csv and self._csv_writer is not None:
            row = {"epoch": epoch}
            row.update({k: float(v) for k, v in metrics.items()})
            self._csv_writer.writerow(row)
            self._csv_file.flush()

        if self.tb_writer is not None:
            for key, value in metrics.items():
                self.tb_writer.add_scalar(key, float(value), global_step=epoch)

    def close(self) -> None:
        if self.tb_writer is not None:
            self.tb_writer.close()
        if self._csv_file is not None:
            self._csv_file.close()
