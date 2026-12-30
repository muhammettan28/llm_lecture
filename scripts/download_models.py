#!/usr/bin/env python3
"""Download exact Hugging Face snapshots; authentication uses hf auth login/HF_TOKEN."""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',nargs='+',choices=['gemma4b','gemma12b','qwen8b','bge','roberta'],default=['gemma4b'])
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();lock=json.loads((ROOT/'config/models.json').read_text())
    for alias in a.models:
        item=lock[alias]
        print(f"{alias}: {item['repository']} @ {item['revision']}",flush=True)
        if item['gated']:print('Accept the Gemma license on Hugging Face and run hf auth login first.',flush=True)
        if not a.dry_run:
            from huggingface_hub import snapshot_download
            print(snapshot_download(repo_id=item['repository'],revision=item['revision']),flush=True)

if __name__=='__main__':main()
