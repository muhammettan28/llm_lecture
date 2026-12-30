"""Ezber kontrolü: üretilen devam ile gerçek sonraki cümle arasında ROUGE-L (token LCS F) ve embedding kosinüsü.
Çıktı: deneyler/veri/ezber_<uretici>.parquet ve özet yazdırır. CPU'da çalışır.
"""
import os
import re
import sys

import numpy as np
import pandas as pd
from model_revisions import revision
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.dirname(__file__))
from ortak import VERI  # noqa: E402


def rouge_l(a, b):
    x, y = re.findall(r"\w+", a.lower()), re.findall(r"\w+", b.lower())
    if not x or not y:
        return 0.0
    dp = [0] * (len(y) + 1)
    for xi in x:
        onceki = 0
        for j, yj in enumerate(y, 1):
            gecici = dp[j]
            dp[j] = onceki + 1 if xi == yj else max(dp[j], dp[j - 1])
            onceki = gecici
    lcs = dp[-1]
    p, r = lcs / len(x), lcs / len(y)
    return 0.0 if lcs == 0 else 2 * p * r / (p + r)


def main(uretici="qwen3-8b"):
    d = pd.read_parquet(os.path.join(VERI, "cumleler.parquet"))
    u = pd.read_parquet(os.path.join(VERI, f"uretim_devam_{uretici}.parquet"))
    d = d.merge(u[["wcb_id", "devam"]], on="wcb_id")
    d = d[d.sonraki.str.len() > 0].copy()
    d["rouge_l"] = [rouge_l(a, b) for a, b in zip(d.devam, d.sonraki)]
    m = SentenceTransformer("BAAI/bge-base-en-v1.5", revision=revision("BAAI/bge-base-en-v1.5"), device="cpu")
    a = m.encode(d.devam.tolist(), normalize_embeddings=True, batch_size=64)
    b = m.encode(d.sonraki.tolist(), normalize_embeddings=True, batch_size=64)
    d["emb_kosinus"] = (a * b).sum(1)
    # referans: aynı toplantıdan rastgele başka bir cümleyle benzerlik yerine, rastgele eşleşmiş çiftler
    rng = np.random.default_rng(0)
    karisik = rng.permutation(len(d))
    d["emb_kosinus_rastgele"] = (a * b[karisik]).sum(1)
    d[["wcb_id", "devam", "sonraki", "rouge_l", "emb_kosinus", "emb_kosinus_rastgele", "toplanti_tarihi"]].to_parquet(
        os.path.join(VERI, f"ezber_{uretici}.parquet"), index=False)
    print(d[["rouge_l", "emb_kosinus", "emb_kosinus_rastgele"]].describe().round(3))
    print("ROUGE-L > 0.5:", (d.rouge_l > 0.5).sum(), " > 0.7:", (d.rouge_l > 0.7).sum())
    print("\nEn yüksek ROUGE-L örnekleri:")
    for r in d.nlargest(4, "rouge_l").itertuples():
        print(f"  {r.rouge_l:.2f} | ÜRETİLEN: {r.devam[:110]}\n       | GERÇEK:   {r.sonraki[:110]}")


if __name__ == "__main__":
    main(*sys.argv[1:])
