#!/usr/bin/env python3
"""Verify and record the local Ollama server and base-model manifest digest."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from project.ollama_backend import request_json
from project.provenance import ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',default='http://127.0.0.1:11434')
    p.add_argument('--model',default='gemma3:4b')
    a=p.parse_args()
    lock=json.loads((ROOT/'config/ollama.json').read_text())
    version=request_json(a.host,'/api/version')
    if version.get('version')!=lock['version']:
        raise SystemExit(f"Ollama version mismatch: expected {lock['version']}, found {version.get('version')}")
    tags=request_json(a.host,'/api/tags')
    match=next((x for x in tags['models'] if x.get('name')==a.model or x.get('model')==a.model),None)
    if match is None:raise SystemExit(f'Model {a.model} is missing. Run ollama pull {a.model}.')
    if match['digest']!=lock['base_manifest_digest']:
        raise SystemExit(f"Base model digest changed: expected {lock['base_manifest_digest']}, found {match['digest']}. Do not silently compare different weights.")
    folder=ROOT/'outputs/setup';folder.mkdir(parents=True,exist_ok=True)
    (folder/'ollama_runtime.json').write_text(json.dumps(dict(version=version,model=match),indent=2))
    print('Verified Ollama server version and exact base-model digest.')

if __name__=='__main__':main()
