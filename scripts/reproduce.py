#!/usr/bin/env python3
"""Plan or execute the repeated CV experiments, sequentially, with recorded seeds."""
import argparse
from pathlib import Path
import subprocess
import sys
import shlex

ROOT=Path(__file__).resolve().parents[1]

def commands(suite):
    jobs=[]
    groups=[]
    if suite in ['4b','all']:groups.append(('4b',['none','read','retrieve','generate'],range(5),False))
    if suite in ['12b','all']:groups.append(('12b',['none','read'],range(5),False))
    if suite in ['roberta','all']:groups.append(('roberta',['none','read'],range(3),False))
    if suite in ['multi-task','all']:groups.append(('4b',['none','read'],range(5),True))
    for model,conditions,seeds,multi in groups:
        for seed in seeds:
            for fold in range(5):
                for condition in conditions:
                    cmd=[sys.executable,'-u',str(ROOT/'run.py'),'train','--model',model,'--condition',condition,'--fold',str(fold),'--seed',str(seed)]
                    if multi:cmd+=['--multi-task']
                    jobs.append(cmd)
    return jobs

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=['4b','12b','roberta','multi-task','all'],default='4b')
    p.add_argument('--execute',action='store_true',help='Actually train. Without this flag, print the plan only.')
    a=p.parse_args();jobs=commands(a.suite)
    print(f'{len(jobs)} sequential training runs. Execution enabled: {a.execute}')
    for i,cmd in enumerate(jobs,1):
        print(f'[{i}/{len(jobs)}] {shlex.join(cmd)}',flush=True)
        if a.execute:subprocess.run(cmd,cwd=ROOT,check=True)

if __name__=='__main__':main()
