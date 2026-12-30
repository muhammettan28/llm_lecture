"""Resolve the exact Hugging Face snapshots recorded with the experiments."""
import json
from pathlib import Path

_LOCK = Path(__file__).resolve().parents[2] / 'config/models.json'

def revision(model_id):
    models = json.loads(_LOCK.read_text(encoding='utf-8'))
    for item in models.values():
        if item['repository'] == model_id:
            return item['revision']
    raise ValueError(f'Unpinned model {model_id!r}; add its immutable revision to config/models.json first.')
