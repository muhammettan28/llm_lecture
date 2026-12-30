import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()

def environment(command):
    versions = {}
    for name in ['numpy','pandas','pyarrow','scikit-learn','scipy','torch','transformers','peft','bitsandbytes','accelerate']:
        try: versions[name] = version(name)
        except PackageNotFoundError: pass
    try:
        p = subprocess.run(['git','rev-parse','HEAD'], cwd=ROOT, capture_output=True, text=True)
        commit = p.stdout.strip() if p.returncode == 0 else None
    except OSError: commit = None
    return dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), command=command,
                python=sys.version, platform=platform.platform(), packages=versions, git_commit=commit,
                model_lock=json.loads((ROOT/'config/models.json').read_text()),
                seeds=json.loads((ROOT/'config/seeds.json').read_text()))
