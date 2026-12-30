"""H1–H3 için tohum ortalamalı toplantı bootstrap (Bölüm 5.1, Tablo 4–5). Çalıştır: cd deneyler/src; python tohum_boot.py"""
import numpy as np, pandas as pd, os
from ortak import ETIKETLER, SONUC
G4="gemma-3-4b-it"; KAT=[f"k{i}" for i in range(5)]
def tt(c,t):
    return pd.concat([pd.read_parquet(os.path.join(SONUC,G4,c,k+(f"_tohum{t}" if t else ""),"tahminler.parquet")).query("rol=='test'") for k in KAT]).set_index("wcb_id")
P={(c,t):tt(c,t) for c in ["yok","oku","getir","uret"] for t in range(5)}
ix=P[("yok",0)].index; top=P[("yok",0)].toplanti.values
M,inv=np.unique(top,return_inverse=True)
def C(t):
    X=np.zeros((len(M),4,3))
    for j,e in enumerate(ETIKETLER):
        g=t.loc[ix].durus.values==e; p=t.loc[ix].tahmin.values==e
        np.add.at(X[:,j,0],inv,g&p); np.add.at(X[:,j,1],inv,~g&p); np.add.at(X[:,j,2],inv,g&~p)
    return X
def f1(X,s=4):
    tp,fp,fn=X[...,:s,0],X[...,:s,1],X[...,:s,2]; d=2*tp+fp+fn
    return np.where(d>0,2*tp/np.maximum(d,1),0).mean(-1)
rng=np.random.default_rng(0); B=2000
W=np.stack([np.bincount(rng.integers(0,len(M),len(M)),minlength=len(M)) for _ in range(B)])
CC={k:C(v) for k,v in P.items()}
def boot(c,s=4):
    return np.mean([f1(np.einsum("bm,mjk->bjk",W,CC[(c,t)]),s) for t in range(5)],0), np.mean([f1(CC[(c,t)].sum(0),s) for t in range(5)])
res={}
for c in ["yok","oku","getir","uret"]:
    for s in (4,3):
        b,p=boot(c,s); res[(c,s)]=(b,p)
        print(c,s,f"{p:.3f} [{np.percentile(b,2.5):.3f},{np.percentile(b,97.5):.3f}]")
pl=[]
for a,b_ in [("oku","yok"),("oku","uret"),("getir","yok"),("uret","yok"),("oku","getir")]:
    for s in (4,3):
        d=res[(a,s)][0]-res[(b_,s)][0]; d0=res[(a,s)][1]-res[(b_,s)][1]
        p=min(1,2*min(np.mean(d<=0),np.mean(d>=0)))
        print(f"{a}-{b_} s{s}: {d0:+.3f} [{np.percentile(d,2.5):+.3f},{np.percentile(d,97.5):+.3f}] p={p:.3f}")
# per-seed uret-yok, per class F1 seed-mean
for c in ["yok","oku","getir","uret"]:
    from sklearn.metrics import f1_score
    f=np.mean([f1_score(P[(c,t)].durus,P[(c,t)].tahmin,labels=ETIKETLER,average=None,zero_division=0) for t in range(5)],0)
    acc=np.mean([np.mean(P[(c,t)].durus==P[(c,t)].tahmin) for t in range(5)])
    print(c,ETIKETLER,np.round(f,3),"acc",round(acc,3))
