from __future__ import annotations

from pathlib import Path

_LUNG_SRC = Path(__file__).resolve().parents[2] / "lung_vessel_3d" / "src"
if _LUNG_SRC.exists():
    __path__.append(str(_LUNG_SRC))
