"""Прогноз дневного спроса на 14 дней"""

import json
from pathlib import Path


def load_config(path=None):
    """Общие параметры и настройки каждой сети"""
    source = Path(path) if path is not None else Path(__file__).resolve().parents[1] / "config.json"
    cfg = json.loads(source.read_text(encoding="utf-8"))
    models = cfg.pop("models")
    return cfg, models
