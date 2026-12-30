"""RoBERTa-Large karşılaştırması (Yok ve Oku), aynı bölünmelerle.

Örnek: python deneyler/src/egit_roberta.py --kosul oku --ayar k0
Çıktı: deneyler/sonuclar/roberta-large/<kosul>/<ayar>/{tahminler.parquet, ozet.json}
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from model_revisions import revision
from egit_qlora import roller
from ortak import ETIKETLER, SONUC, metrikler, yukle_veri


def metin(r, kosul):
    bos = lambda s: s if isinstance(s, str) and s.strip() else "(none)"
    if kosul == "yok":
        return f"[TARGET] {r['cumle']}"
    return f"[CONTEXT] {bos(r['onceki'])} [TARGET] {r['cumle']} [CONTEXT] {bos(r['sonraki'])}"


@torch.no_grad()
def olasilik(model, enc, idx, batch=64):
    model.eval()
    out = []
    for b in range(0, len(idx), batch):
        i = idx[b:b + batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=enc["input_ids"][i].cuda(), attention_mask=enc["attention_mask"][i].cuda()).logits
        out.append(torch.softmax(lg.float(), -1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kosul", required=True, choices=["yok", "oku"])
    ap.add_argument("--ayar", required=True)
    ap.add_argument("--model", default="FacebookAI/roberta-large")
    ap.add_argument("--epoch", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--etiket", default="", help="çıktı klasörüne ek (ör. tohum1)")
    a = ap.parse_args()
    random.seed(a.tohum); np.random.seed(a.tohum); torch.manual_seed(a.tohum)

    cikti = os.path.join(SONUC, "roberta-large", a.kosul, a.ayar + (f"_{a.etiket}" if a.etiket else ""))
    os.makedirs(cikti, exist_ok=True)
    d = yukle_veri()
    d["rol"] = roller(d, a.ayar)
    y = torch.tensor(d.durus.map({e: i for i, e in enumerate(ETIKETLER)}).values)
    tok = AutoTokenizer.from_pretrained(a.model, revision=revision(a.model))
    enc = tok([metin(r, a.kosul) for r in d.to_dict("records")], truncation=True, max_length=256,
              padding=True, return_tensors="pt")
    model = AutoModelForSequenceClassification.from_pretrained(a.model, revision=revision(a.model), num_labels=4).cuda()

    eg = np.flatnonzero(d.rol.values == "egitim")
    dg = np.flatnonzero(d.rol.values == "dogrulama")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    adim = int(np.ceil(len(eg) / a.batch)) * a.epoch
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * adim), adim)
    t0, en_iyi, en_iyi_durum, gecmis = time.time(), -1, None, []
    for ep in range(a.epoch):
        model.train()
        sira = np.random.permutation(eg)
        for b in range(0, len(sira), a.batch):
            i = sira[b:b + a.batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=enc["input_ids"][i].cuda(), attention_mask=enc["attention_mask"][i].cuda(),
                            labels=y[i].cuda())
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        f1 = metrikler(d.durus.values[dg], olasilik(model, enc, dg))["macro_f1"]
        gecmis.append(dict(epoch=ep + 1, dogrulama_macro_f1=f1))
        print(f"  epoch {ep + 1}: doğrulama macro-F1 {f1:.4f} ({time.time() - t0:.0f} sn)", flush=True)
        if f1 > en_iyi:
            en_iyi, en_iyi_durum = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(en_iyi_durum)

    hedef = np.flatnonzero(d.rol.values != "egitim")
    P = olasilik(model, enc, hedef)
    t = d.iloc[hedef][["wcb_id", "rol", "durus", "rejim", "toplanti"]].copy()
    for j, e in enumerate(ETIKETLER):
        t[f"p_{e}"] = P[:, j]
    t["tahmin"] = [ETIKETLER[i] for i in P.argmax(1)]
    t.to_parquet(os.path.join(cikti, "tahminler.parquet"), index=False)
    ozet = dict(vars(a), sure_sn=time.time() - t0, gecmis=gecmis)
    for rol_adi in ["test", "dogrulama"]:
        s = t[t.rol == rol_adi]
        ozet[rol_adi] = metrikler(s.durus.values, s[[f"p_{e}" for e in ETIKETLER]].values)
    if a.ayar == "rejim":
        for rj in ["R2", "R3"]:
            s = t[(t.rol == "test") & (t.rejim == rj)]
            ozet[f"test_{rj}"] = metrikler(s.durus.values, s[[f"p_{e}" for e in ETIKETLER]].values)
    json.dump(ozet, open(os.path.join(cikti, "ozet.json"), "w"), indent=2, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in ozet.items() if k.startswith(("test", "dogrulama"))}, indent=1))


if __name__ == "__main__":
    main()
