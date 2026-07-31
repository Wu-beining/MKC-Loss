from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_shared_cape_module():
    experiments_root = Path(__file__).resolve().parents[4]
    cape_path = experiments_root / "2d" / "halvs" / "src" / "losses" / "cape_loss.py"
    if not cape_path.exists():
        raise FileNotFoundError(f"Shared 2D CAPE implementation not found: {cape_path}")

    spec = importlib.util.spec_from_file_location("_mkc_loss_shared_cape2d", cape_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import shared CAPE implementation from {cape_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CAPE2DLoss = _load_shared_cape_module().CAPE2DLoss

__all__ = ["CAPE2DLoss"]
