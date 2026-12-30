"""Stres testleri (plan 4.4): eğitilmiş CV adaptörleri, kat dışı (test) cümlelerde değiştirilmiş girdilerle.

Örnek: python deneyler/src/stres.py --ayar k0
Çıktı: deneyler/sonuclar/gemma-3-4b-it/stres/<ayar>.parquet  (uzun biçim: wcb_id, adaptor, test, p_*, tahmin)

Testler (her biri ilgili adaptörün aynı koşuldaki "orijinal" tahminiyle karşılaştırılır):
  yok   : yanlis_baglam (Oku biçiminde yanlış komşular), yonlu_* (Üret biçiminde yönlü devam)  -> H4 için taban
  oku   : yanlis_baglam, yalniz_onceki, yalniz_sonraki, ters, yonlu_* (sonraki cümle yerine yönlü devam)
  getir : rastgele (en benzer 3 yerine geçmişten rastgele 3)
  uret  : yonlu_*, takas (devam yerine gerçek sonraki cümle), yalniz_devam (hedef cümle yok)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from peft import PeftModel, prepare_model_for_kbit_training

from egit_qlora import model_yukle
from ortak import ETIKETLER, SONUC, VERI, etiket_olasiliklari, girdi, sohbet, yukle_veri

YONLER = ["hawkish", "dovish", "neutral"]


def testler(r, yanlis, yonlu, ayar):
    """adaptör -> [(test adı, kosul biçimi, degisiklik)]"""
    yb = dict(onceki=yanlis["onceki"], sonraki=yanlis["sonraki"])
    t = {
        "yok": [("orijinal", "yok", None), ("yanlis_baglam", "oku", yb)]
               + [(f"yonlu_{y}", "uret", dict(devam=yonlu[y])) for y in YONLER],
        "oku": [("orijinal", "oku", None), ("yanlis_baglam", "oku", yb),
                ("yalniz_onceki", "oku", dict(sonraki="")), ("yalniz_sonraki", "oku", dict(onceki="")),
                ("ters", "oku", dict(onceki=r["sonraki"], sonraki=r["onceki"]))]
               + [(f"yonlu_{y}", "oku", dict(sonraki=yonlu[y])) for y in YONLER],
        "getir": [("orijinal", "getir", None), ("rastgele", "getir", dict(getir=r.get(f"rastgele_{ayar}", "")))],
        "uret": [("orijinal", "uret", None), ("takas", "uret", dict(devam=r["sonraki"])),
                 ("yalniz_devam", "uret", dict(cumle="(none)"))]
                + [(f"yonlu_{y}", "uret", dict(devam=yonlu[y])) for y in YONLER],
    }
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ayar", required=True, help="k0..k4")
    ap.add_argument("--model", default="google/gemma-3-4b-it")
    ap.add_argument("--tohum", type=int, default=0)
    a = ap.parse_args()
    kisa = a.model.split("/")[-1].lower()
    cikti = os.path.join(SONUC, kisa, "stres")
    os.makedirs(cikti, exist_ok=True)
    rng = np.random.default_rng(1000 + int(a.ayar[1:]) + a.tohum)

    d = yukle_veri()
    yon = pd.read_parquet(os.path.join(VERI, "uretim_yonlu_qwen3-8b.parquet")).pivot(
        index="wcb_id", columns="yon", values="devam")
    test = d[d[f"rol_{a.ayar}"] == "test"].reset_index(drop=True)
    # yanlış gerçek bağlam: başka rejimden rastgele bir toplantının rastgele bir cümlesinin komşuları
    yanlis = []
    for _, r in test.iterrows():
        aday = d[(d.rejim != r.rejim) & d.onceki.notna() & d.sonraki.notna()]
        toplanti = rng.choice(aday.toplanti.unique())
        yanlis.append(aday[aday.toplanti == toplanti].sample(1, random_state=int(rng.integers(1 << 31))).iloc[0])

    tok, model = model_yukle(a.model)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)  # eğitimdeki sayısal yolun aynısı
    adaptorler = ["yok", "oku", "getir", "uret"]
    yol = lambda k: os.path.join(SONUC, kisa, k, a.ayar, "adaptor")
    model = PeftModel.from_pretrained(model, yol(adaptorler[0]), adapter_name=adaptorler[0])
    for k in adaptorler[1:]:
        model.load_adapter(yol(k), adapter_name=k)

    kayit = []
    t0 = time.time()
    for k in adaptorler:
        model.set_adapter(k)
        isler = {}
        for i, r in test.iterrows():
            for ad, kosul, deg in testler(r, yanlis[i], yon.loc[r.wcb_id], a.ayar)[k]:
                isler.setdefault((ad, kosul), []).append(sohbet(tok, girdi(r, kosul, a.ayar, deg)))
        for (ad, kosul), istemler in isler.items():
            P = etiket_olasiliklari(model, tok, istemler)
            t = test[["wcb_id", "durus", "rejim", "toplanti"]].copy()
            t["adaptor"], t["test"] = k, ad
            for j, e in enumerate(ETIKETLER):
                t[f"p_{e}"] = P[:, j]
            t["tahmin"] = [ETIKETLER[x] for x in P.argmax(1)]
            kayit.append(t)
            print(f"{a.ayar} {k:5s} {ad:15s} doğruluk {np.mean(t.tahmin == t.durus):.3f}  ({time.time() - t0:.0f} sn)",
                  flush=True)
    s = pd.concat(kayit, ignore_index=True)
    s.to_parquet(os.path.join(cikti, f"{a.ayar}.parquet"), index=False)
    # tutarlılık: yeniden hesaplanan orijinal ile eğitim sonundaki tahminler
    for k in adaptorler:
        o = pd.read_parquet(os.path.join(SONUC, kisa, k, a.ayar, "tahminler.parquet"))
        o = o[o.rol == "test"].set_index("wcb_id").tahmin
        y = s[(s.adaptor == k) & (s.test == "orijinal")].set_index("wcb_id").tahmin
        print(f"  tutarlılık {k}: orijinal tahminlerle uyum {np.mean(o.loc[y.index].values == y.values):.3f}")


if __name__ == "__main__":
    main()
