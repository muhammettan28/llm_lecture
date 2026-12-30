"""Ortak parçalar: veri yükleme, girdi biçimleri, etiket olasılığı ile sınıflama, metrikler."""
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

KOK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VERI = os.environ.get("CBRT_DATA_DIR", os.path.join(KOK, "deneyler", "veri"))
SONUC = os.environ.get("CBRT_RESULTS_DIR", os.path.join(KOK, "deneyler", "sonuclar"))
ETIKETLER = ["hawkish", "dovish", "neutral", "irrelevant"]

TALIMAT = (
    "You classify the monetary policy stance of the TARGET sentence from a monetary policy committee summary "
    "of the Central Bank of the Republic of Turkiye.\n"
    "- hawkish: implies upward pressure on inflation, or tighter monetary policy\n"
    "- dovish: implies downward pressure on inflation, weaker economic activity, or looser monetary policy\n"
    "- neutral: related to the economy or policy but implies neither direction\n"
    "- irrelevant: unrelated to monetary policy or the economy\n"
    "Any text outside the TARGET sentence is context only; do not classify it.\n"
    "Answer with one word: hawkish, dovish, neutral or irrelevant."
)


def yukle_veri(uretici="qwen3-8b"):
    """cumleler + getirme + üretilen devamları tek tabloda birleştir."""
    d = pd.read_parquet(os.path.join(VERI, "cumleler.parquet"))
    g = os.path.join(VERI, "getir.parquet")
    if os.path.exists(g):
        g = pd.read_parquet(g).pivot(index="wcb_id", columns="ayar", values=["getir", "rastgele"])
        g.columns = [f"{a}_{b}" for a, b in g.columns]
        d = d.join(g, on="wcb_id")
    u = os.path.join(VERI, f"uretim_devam_{uretici}.parquet")
    if os.path.exists(u):
        d = d.merge(pd.read_parquet(u)[["wcb_id", "devam"]], on="wcb_id", how="left")
    return d


def girdi(r, kosul, ayar, degisiklik=None):
    """Bir satır için modele giden kullanıcı metni. degisiklik: stres testlerinde bağlamı değiştirmek için dict."""
    x = dict(onceki=r["onceki"], sonraki=r["sonraki"], cumle=r["cumle"],
             getir=r.get(f"getir_{ayar if ayar in ('k0','k1','k2','k3','k4','rejim') else 'rejim'}", ""),
             devam=r.get("devam", ""))
    if degisiklik:
        x.update(degisiklik)
    bos = lambda s: s if isinstance(s, str) and s.strip() else "(none)"
    if kosul == "yok":
        govde = f"[TARGET] {x['cumle']}"
    elif kosul == "oku":
        govde = f"[CONTEXT] {bos(x['onceki'])}\n[TARGET] {x['cumle']}\n[CONTEXT] {bos(x['sonraki'])}"
    elif kosul == "getir":
        govde = f"[HISTORY] {bos(x['getir'])}\n[TARGET] {x['cumle']}"
    elif kosul == "uret":
        govde = f"[TARGET] {x['cumle']}\n[CONT] {bos(x['devam'])}"
    else:
        raise ValueError(kosul)
    return f"{TALIMAT}\n\n{govde}"


def sohbet(tok, kullanici, cevap=None):
    # enable_thinking=False: Qwen3'te düşünme bloğunu boş geçer; Gemma ve phi-4 şablonlarında etkisiz
    p = tok.apply_chat_template([{"role": "user", "content": kullanici}], tokenize=False, add_generation_prompt=True,
                                enable_thinking=False)
    return p if cevap is None else (p, cevap)


def sola_doldur(diziler, pad_id):
    """Sola doldurma: cevap token'ları her satırda sonda olur. position_ids maskeden hesaplanır."""
    L = max(map(len, diziler))
    ids = torch.full((len(diziler), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(diziler), L), dtype=torch.long)
    for j, s in enumerate(diziler):
        ids[j, L - len(s):] = torch.tensor(s)
        mask[j, L - len(s):] = 1
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    return ids, mask, pos


@torch.no_grad()
def etiket_olasiliklari(model, tok, istemler, batch=4):
    """Her istem için 4 etiketin dizi log-olasılığı -> softmax. Dönen: (n, 4) olasılık matrisi."""
    model.eval()
    aday_ids = [tok(e, add_special_tokens=False)["input_ids"] for e in ETIKETLER]
    sonuc = []
    for i in range(0, len(istemler), batch):
        parca = istemler[i:i + batch]
        dizi, bilgi = [], []
        for p in parca:
            pid = tok(p, add_special_tokens=False)["input_ids"]
            for a in aday_ids:
                dizi.append(pid + a)
                bilgi.append((len(pid), len(a)))
        ids, mask, pos = sola_doldur(dizi, tok.pad_token_id)
        K = max(la for _, la in bilgi) + 1  # yalnızca son K pozisyonun logit'i (262k'lık sözlükte bellek)
        lg = model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device),
                   position_ids=pos.to(model.device), logits_to_keep=K).logits
        logp = torch.log_softmax(lg.float(), dim=-1)
        skor = []
        L = ids.shape[1]
        for j, (lp, la) in enumerate(bilgi):
            hedef = ids[j, L - la:].to(model.device)
            # logp[:, t] -> (L-K+t)'inci pozisyonun bir sonraki token tahmini
            bas = (L - la - 1) - (L - K)
            skor.append(logp[j, bas:bas + la].gather(-1, hedef[:, None]).sum().item())
        skor = torch.tensor(skor).view(len(parca), len(ETIKETLER))
        sonuc.append(torch.softmax(skor, dim=-1).numpy())
    return np.concatenate(sonuc)


def metrikler(gercek, olasilik):
    tahmin = [ETIKETLER[i] for i in olasilik.argmax(1)]
    return dict(
        macro_f1=f1_score(gercek, tahmin, labels=ETIKETLER, average="macro", zero_division=0),
        weighted_f1=f1_score(gercek, tahmin, labels=ETIKETLER, average="weighted", zero_division=0),
        macro_f1_3sinif=f1_score(gercek, tahmin, labels=ETIKETLER[:3], average="macro", zero_division=0),
        dogruluk=float(np.mean(np.array(tahmin) == np.array(gercek))),
        n=len(gercek))
