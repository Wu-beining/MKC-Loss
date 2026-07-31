from __future__ import annotations

from pathlib import Path

_LUNG_LOSSES = Path(__file__).resolve().parents[3] / "lung_vessel_3d" / "src" / "losses"
if _LUNG_LOSSES.exists():
    __path__.append(str(_LUNG_LOSSES))
