from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


class AttrDict(dict):
    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc
        if isinstance(value, dict) and not isinstance(value, AttrDict):
            value = AttrDict(value)
            self[item] = value
        if isinstance(value, list):
            value = [AttrDict(v) if isinstance(v, dict) else v for v in value]
            self[item] = value
        return value

    __setattr__ = dict.__setitem__


def _to_attr(obj: Any) -> Any:
    if isinstance(obj, dict):
        return AttrDict({k: _to_attr(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_attr(v) for v in obj]
    if isinstance(obj, str):
        return os.path.expandvars(obj)
    return obj


def load_config(path: str | Path) -> AttrDict:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return _to_attr(data)
