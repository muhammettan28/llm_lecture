#!/usr/bin/env python3
"""English command-line interface for the Large Language Models final project."""
import argparse
import contextlib
import json
from itertools import combinations
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

from project.metrics import LABELS, summarize, save_metrics, print_metrics
from project.provenance import ROOT, digest, environment

CONDITIONS = {'none':'yok', 'read':'oku', 'retrieve':'getir', 'generate':'uret'}
MODELS = {'4b':'google/gemma-3-4b-it', '12b':'google/gemma-3-12b-it', 'roberta':'FacebookAI/roberta-large'}

class Tee:
    def __init__(self, terminal, log): self.terminal, self.log = terminal, log
    def write(self, text): self.terminal.write(text); self.log.write(text); return len(text)
    def flush(self): self.terminal.flush(); self.log.flush()
    def isatty(self): return False

def child(script, args=(), data=None, results=None, dry=False):
    command = [sys.executable, '-u', str(ROOT/'deneyler/src'/script), *map(str,args)]
    print('$ ' + shlex.join(command), flush=True)
    if dry: return
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    env['TOKENIZERS_PARALLELISM'] = 'false'
    env['CBRT_DATA_DIR'] = str(data or ROOT/'deneyler/veri')
    env['CBRT_RESULTS_DIR'] = str(results or ROOT/'outputs/training')
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
        for line in proc.stdout: print(line, end='', flush=True)
        code = proc.wait()
    if code: raise RuntimeError(f'{script} exited with status {code}. The full output is saved in the run log.')

def training_tag(seed, multi=False):
    return '_'.join(x for x in ['cokgorev' if multi else '', f'tohum{seed}' if seed else ''] if x)

def adapter_path(a):
    if getattr(a, 'adapter', None): return Path(a.adapter).resolve()
    model = MODELS[a.model].split('/')[-1].lower()
    tag = training_tag(a.seed, getattr(a,'multi_task',False))
    split = f'k{a.fold}' + (f'_{tag}' if tag else '')
    return ROOT/'outputs/training'/model/CONDITIONS[a.condition]/split/'adaptor'

def verify(_):
    import pandas as pd
    manifest = json.loads((ROOT/'config/artifact-manifest.json').read_text())
    errors = []
    for name, expected in manifest['sha256'].items():
        p = ROOT/name
        if not p.is_file() or digest(p) != expected: errors.append(name)
    if errors: raise ValueError('Missing/modified archived artifacts: ' + ', '.join(errors[:20]))
    data = pd.read_parquet(ROOT/'deneyler/veri/cumleler.parquet')
    assert len(data) == 1000 and data.wcb_id.nunique() == 1000
    assert data.durus.value_counts().to_dict() == dict(hawkish=452,dovish=261,neutral=257,irrelevant=30)
    for fold in range(5):
        role = data[f'rol_k{fold}']; train = data[role=='egitim']; test = data[role=='test']
        assert set(role)=={'egitim','dogrulama','test'}, f'Invalid roles in k{fold}'
        for left, right in combinations(['egitim','dogrulama','test'], 2):
            a, b = data[role==left], data[role==right]
            assert not set(a.toplanti) & set(b.toplanti), f'Meeting leakage in k{fold}: {left}/{right}'
            assert not set(a.wcb_id) & set(b.wcb_id), f'ID leakage in k{fold}: {left}/{right}'
        print(f'k{fold}: training={len(train)}, validation={(role=="dogrulama").sum()}, test={len(test)}; no meeting overlap')
    print(f"Verified {len(manifest['sha256'])} archived files; 1,000 unique labeled sentences; five grouped folds.")

def replay(a):
    import pandas as pd
    for size in (['4b','12b'] if a.model=='both' else [a.model]):
        folder = ROOT/f'deneyler/degerlendirme/gemma-3-{size}-it/yok/k0'
        frame = pd.read_csv(folder/'tahminler.csv')
        data = pd.read_parquet(ROOT/'deneyler/veri/cumleler.parquet')
        test = data[data.rol_k0=='test'].set_index('wcb_id')
        assert len(frame)==200 and not frame.wcb_id.duplicated().any()
        assert set(frame.wcb_id)==set(test.index)
        assert frame.gercek.tolist()==test.loc[frame.wcb_id].durus.tolist()
        print(f'\nGemma 3 {size.upper()} — archived k0 / None predictions (no new inference)')
        for i,row in enumerate(frame.itertuples(),1):
            if not a.quiet:
                flag = 'CORRECT' if row.gercek==row.tahmin else 'WRONG'
                print(f'[{i:3}/200] {flag:7s} true={row.gercek:10s} predicted={row.tahmin:10s} id={row.wcb_id}\n  {row.cumle}')
        result = summarize(frame.gercek.tolist(),frame.tahmin.tolist())
        expected = json.loads((folder/'metrikler.json').read_text())
        for key in ['accuracy','macro_f1','weighted_f1']:
            assert abs(result[key]-expected[key])<1e-12,(size,key)
        result.update(backend='archived_hf_qlora',model=MODELS[size],fold='k0',condition='none',
                      source_sha256=digest(folder/'tahminler.csv'))
        dest = ROOT/f'outputs/replay/gemma-3-{size}-it'
        save_metrics(result,dest)
        frame.to_csv(dest/'predictions.csv',index=False)
        print_metrics(result)
        print(f'Saved: {dest}')

def prepare(a):
    import pandas as pd
    dest = ROOT/'outputs/prepared'
    dest.mkdir(parents=True,exist_ok=True)
    child('veri_hazirla.py', data=dest)
    child('bolunme.py', data=dest)
    original = pd.read_parquet(ROOT/'deneyler/veri/cumleler.parquet').sort_values('wcb_id').reset_index(drop=True)
    rebuilt = pd.read_parquet(dest/'cumleler.parquet').sort_values('wcb_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(rebuilt[original.columns], original, check_dtype=False)
    print('Rebuilt sentence matching, labels, context, and grouped splits match the archived data.')
    print('Retrieve/Generate features remain available in the archived context files. See docs/REPRODUCIBILITY.md to regenerate them.')

def train(a):
    if a.epochs is not None and a.epochs < 1: raise ValueError('--epochs must be positive')
    if a.model=='roberta' and a.condition not in ['none','read']:
        raise ValueError('The RoBERTa study uses only none and read.')
    if a.model=='roberta' and a.multi_task: raise ValueError('Multi-task applies to Gemma only.')
    args = ['--model',MODELS[a.model],'--kosul',CONDITIONS[a.condition],
            '--ayar',f'k{a.fold}','--tohum',a.seed]
    tag=training_tag(a.seed,a.multi_task)
    if tag: args += ['--etiket',tag]
    if a.epochs: args += ['--epoch',a.epochs]
    if a.batch_size: args += ['--batch',a.batch_size]
    if a.multi_task: args += ['--cok-gorev']
    child('egit_roberta.py' if a.model=='roberta' else 'egit_qlora.py',args,dry=a.dry_run)
    if not a.dry_run: print('Training finished. Gemma adapter:',adapter_path(a))

def evaluate(a):
    if a.model=='roberta': raise ValueError('RoBERTa metrics are produced by the training command; replay requires saved Gemma adapters.')
    adapter = adapter_path(a)
    if not adapter.is_dir(): raise ValueError(f'Adapter not found: {adapter}. Run the matching train command first or pass --adapter.')
    dest=ROOT/f'outputs/evaluation/gemma-3-{a.model}-it'/a.condition/f'k{a.fold}_seed{a.seed}'
    child('degerlendir.py',['--adaptor',adapter,'--cikti',dest])
    import pandas as pd
    frame=pd.read_csv(dest/'tahminler.csv')
    result=summarize(frame.gercek.tolist(),frame.tahmin.tolist())
    result.update(backend='fresh_hf_qlora',adapter=str(adapter),seed=a.seed)
    save_metrics(result,dest)
    print_metrics(result)

def predict(a):
    adapter=adapter_path(a)
    if not adapter.is_dir(): raise ValueError(f'Adapter not found: {adapter}. Train it first or pass --adapter.')
    args=['--adaptor',adapter,'--cumle',a.sentence]
    if a.previous: args += ['--onceki',a.previous]
    if a.following: args += ['--sonraki',a.following]
    if a.retrieved: args += ['--gecmis',a.retrieved]
    if a.continuation: args += ['--devam',a.continuation]
    child('inference.py',args)

def ollama_predict(a):
    from project.ollama_backend import classify,unload
    try:
        result=classify(a.sentence,a.ollama_model,a.host,a.previous,a.following,a.condition)
        print(json.dumps(dict(backend='ollama_base',model=a.ollama_model,**result),ensure_ascii=False,indent=2))
    finally:
        try: unload(a.ollama_model,a.host)
        except RuntimeError as exc: print(f'Warning: could not unload model: {exc}', file=sys.stderr)

def ollama_evaluate(a):
    import pandas as pd
    from project.ollama_backend import classify,request_json,unload
    data=pd.read_parquet(ROOT/'deneyler/veri/cumleler.parquet')
    data=data[data.rol_k0=='test'].sort_values('wcb_id')
    if a.limit: data=data.head(a.limit)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    dest=ROOT/'outputs/ollama'/stamp;dest.mkdir(parents=True)
    metadata=dict(backend='ollama_base',model=a.ollama_model,condition=a.condition,seed=0,
                  version=request_json(a.host,'/api/version'),tags=request_json(a.host,'/api/tags'),
                  note='New zero-shot Ollama run; not the archived fine-tuned Hugging Face results.')
    (dest/'runtime.json').write_text(json.dumps(metadata,indent=2))
    records=[]
    try:
        with (dest/'raw_responses.jsonl').open('w',encoding='utf-8') as raw:
            for i,row in enumerate(data.to_dict('records'),1):
                response=classify(row['cumle'],a.ollama_model,a.host,row['onceki'],row['sonraki'],a.condition)
                record=dict(wcb_id=int(row['wcb_id']),sentence=row['cumle'],true_label=row['durus'],
                            prediction=response['prediction'],raw_response=response['raw_response'])
                raw.write(json.dumps(dict(**record,response=response['response']),ensure_ascii=False)+'\n');raw.flush()
                records.append(record)
                print(f"[{i:3}/{len(data)}] true={record['true_label']:10s} predicted={record['prediction']:10s}\n  {row['cumle']}",flush=True)
    finally:
        try: unload(a.ollama_model,a.host)
        except RuntimeError as exc: print(f'Warning: could not unload model: {exc}', file=sys.stderr)
    frame=pd.DataFrame(records);frame.to_csv(dest/'predictions.csv',index=False)
    result=summarize(frame.true_label.tolist(),frame.prediction.tolist());result.update(metadata)
    save_metrics(result,dest);print_metrics(result);print('Saved:',dest)

def model_arguments(parser, allow_roberta=False):
    parser.add_argument('--model',choices=['4b','12b']+(['roberta'] if allow_roberta else []),default='4b')
    parser.add_argument('--condition',choices=list(CONDITIONS),default='none')
    parser.add_argument('--fold',type=int,choices=range(5),default=0)
    parser.add_argument('--seed',type=int,choices=range(5),default=0)
    parser.add_argument('--multi-task',action='store_true')

def parse_args():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='command',required=True)
    subs.add_parser('verify',help='Check archived checksums, labels, and meeting separation.')
    p=subs.add_parser('replay',help='Recompute report metrics from included predictions; no GPU or model download.')
    p.add_argument('--model',choices=['4b','12b','both'],default='both');p.add_argument('--quiet',action='store_true')
    subs.add_parser('prepare',help='Rebuild matching and grouped splits from included raw data.')
    p=subs.add_parser('train',help='Train an adapter from the pinned Hugging Face base model.')
    model_arguments(p,True);p.add_argument('--epochs',type=int);p.add_argument('--batch-size',type=int);p.add_argument('--dry-run',action='store_true')
    p=subs.add_parser('evaluate',help='Test a trained adapter, one sentence at a time.');model_arguments(p);p.add_argument('--adapter')
    p=subs.add_parser('predict',help='Classify one sentence with a trained adapter.');model_arguments(p);p.add_argument('--adapter')
    p.add_argument('--sentence',required=True);p.add_argument('--previous',default='');p.add_argument('--following',default='')
    p.add_argument('--retrieved',default='',help='Past context for a retrieve adapter.')
    p.add_argument('--continuation',default='',help='Generated continuation for a generate adapter.')
    for command in ['ollama-predict','ollama-evaluate']:
        p=subs.add_parser(command,help='Run the separate base-model Ollama control.')
        p.add_argument('--ollama-model',default='cbrt-gemma3-baseline');p.add_argument('--host',default='http://127.0.0.1:11434')
        p.add_argument('--condition',choices=['none','read'],default='none')
        if command=='ollama-predict':
            p.add_argument('--sentence',required=True);p.add_argument('--previous',default='');p.add_argument('--following',default='')
        else: p.add_argument('--limit',type=int,default=0,help='0 means all 200 held-out sentences.')
    return parser.parse_args()

def main():
    a=parse_args()
    if getattr(a,'limit',0)<0: raise SystemExit('--limit cannot be negative')
    folder=ROOT/'outputs/logs';folder.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    log=folder/f'{stamp}_{a.command}.log';meta=folder/f'{stamp}_{a.command}.json'
    record=environment(sys.argv);record.update(status='running',log=str(log.relative_to(ROOT)))
    meta.write_text(json.dumps(record,indent=2))
    commands={'verify':verify,'replay':replay,'prepare':prepare,'train':train,'evaluate':evaluate,'predict':predict,
              'ollama-predict':ollama_predict,'ollama-evaluate':ollama_evaluate}
    status=0
    with log.open('w',encoding='utf-8') as stream, contextlib.redirect_stdout(Tee(sys.stdout,stream)), contextlib.redirect_stderr(Tee(sys.stderr,stream)):
        print(f'Command: {shlex.join(sys.argv)}\nLog: {log}',flush=True)
        try: commands[a.command](a);record['status']='completed'
        except Exception:
            traceback.print_exc();record['status']='failed';status=1
        finally: meta.write_text(json.dumps(record,indent=2))
    return status

if __name__=='__main__': raise SystemExit(main())
