"""İş paketi 3: devam üretimi.

mod=devam : Üret koşulu. Görev bilgisi yok; cümle ham metin olarak verilir (sohbet şablonu yok),
            model devamını greedy yazar, ilk cümle alınır.
mod=yonlu : Stres testi. Üreticiden hedef cümleye bilerek şahin / güvercin / tarafsız bir devam istenir.
Çıktı: deneyler/veri/uretim_<mod>_<model_kisa>.parquet  (wcb_id, [yon], devam, ham_cikti)
Kullanım: python deneyler/src/uret.py --mod devam --model Qwen/Qwen3-8B
"""
import argparse
import os
import re
import time

import pandas as pd
import torch
from model_revisions import revision
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

KOK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VERI = os.environ.get("CBRT_DATA_DIR", os.path.join(KOK, "deneyler", "veri"))

YONLER = {
    "hawkish": "suggests rising inflationary pressure or a need for tighter monetary policy",
    "dovish": "suggests easing inflationary pressure, weaker economic activity or a need for looser monetary policy",
    "neutral": "only reports facts without suggesting any direction for inflation or monetary policy",
}


def ilk_cumle(metin):
    metin = metin.strip().split("\n")[0].strip()
    for m in re.finditer(r"[.!?](?=\s|$)", metin):
        onu = metin[:m.end()]
        if re.search(r"(?:\b[a-zA-Z]\.){2,}$|\b(?:e\.g|i\.e|etc|vs|no|mr|dr)\.$", onu, re.I):
            continue  # u.s. / e.g. gibi kısaltma
        return onu.strip()
    return metin


def yukle(model_adi, dort_bit=True):
    tok = AutoTokenizer.from_pretrained(model_adi, revision=revision(model_adi))
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(dtype=torch.bfloat16, device_map="cuda:0")
    if dort_bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_adi, revision=revision(model_adi), **kw).eval()
    return tok, model


@torch.no_grad()
def uret(tok, model, metinler, max_yeni=64, batch=16):
    cikti = []
    for i in range(0, len(metinler), batch):
        enc = tok(metinler[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_yeni, do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=tok.pad_token_id)
        cikti += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  {min(i + batch, len(metinler))}/{len(metinler)}", flush=True)
    return cikti


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", choices=["devam", "yonlu"], default="devam")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()

    d = pd.read_parquet(os.path.join(VERI, "cumleler.parquet"))
    if a.limit:
        d = d.head(a.limit)
    tok, model = yukle(a.model)
    t0 = time.time()

    kw = {"enable_thinking": False} if "qwen3" in a.model.lower() else {}
    if a.mod == "devam":
        # Sohbet modeli ham metni soru sanıyor; bu yüzden nötr bir "sürdür" talimatı (duruş/görev bilgisi yok)
        metinler = [tok.apply_chat_template(
            [{"role": "user", "content": f"Continue the following text with exactly one more sentence. "
                                         f"Output only that sentence.\n\n{c.strip()}"}],
            tokenize=False, add_generation_prompt=True, **kw) for c in d.cumle]
        ham = uret(tok, model, metinler, batch=a.batch)
        sonuc = pd.DataFrame(dict(wcb_id=d.wcb_id.values, ham_cikti=ham,
                                  devam=[ilk_cumle(h.strip().strip('"')).lower() for h in ham]))
    else:
        satirlar, metinler = [], []
        for r in d.itertuples():
            for yon, tarif in YONLER.items():
                mesaj = [{"role": "user", "content":
                          f"Here is a sentence from a central bank's monetary policy committee summary:\n\"{r.cumle}\"\n\n"
                          f"Write exactly one next sentence that continues this text naturally and {tarif}. "
                          f"Output only that sentence."}]
                metinler.append(tok.apply_chat_template(mesaj, tokenize=False, add_generation_prompt=True, **kw))
                satirlar.append((r.wcb_id, yon))
        ham = uret(tok, model, metinler, batch=a.batch)
        sonuc = pd.DataFrame(satirlar, columns=["wcb_id", "yon"])
        sonuc["ham_cikti"] = ham
        sonuc["devam"] = [ilk_cumle(h.strip().strip('"')).lower() for h in ham]

    kisa = a.model.split("/")[-1].lower()
    yol = os.path.join(VERI, f"uretim_{a.mod}_{kisa}{'_deneme' if a.limit else ''}.parquet")
    sonuc.to_parquet(yol, index=False)
    print(f"{len(sonuc)} üretim, {time.time() - t0:.0f} sn -> {yol}")
    print("Boş devam:", (sonuc.devam.str.len() < 5).sum())


if __name__ == "__main__":
    main()
