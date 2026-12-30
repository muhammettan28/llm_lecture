"""QLoRA eğitimi ve değerlendirme (çekirdek deneyler) + zero-shot.

Örnek:
  python deneyler/src/egit_qlora.py --kosul oku --ayar k0                # CV katı 0
  python deneyler/src/egit_qlora.py --kosul yok --ayar rejim             # R1'de eğit, R2/R3 test
  python deneyler/src/egit_qlora.py --kosul oku --ayar wcb_5768          # WCB rastgele bölünmesi (sızıntı)
  python deneyler/src/egit_qlora.py --kosul getir --ayar k0 --zero-shot  # eğitimsiz
  python deneyler/src/egit_qlora.py --kosul oku --ayar k0 --cok-gorev --etiket cokgorev  # duruş+zaman+kesinlik
Çıktı: deneyler/sonuclar/<model>/<kosul>/<ayar>[_zs]/{tahminler.parquet, ozet.json, adaptor/}
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from model_revisions import revision
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from ortak import ETIKETLER, SONUC, etiket_olasiliklari, girdi, metrikler, sohbet, sola_doldur, yukle_veri


TEK = "Answer with one word: hawkish, dovish, neutral or irrelevant."
COK = ("Answer in the format '<stance>; <time>; <certainty>', where stance is hawkish, dovish, neutral or irrelevant; "
       "time is forward looking or not forward looking; certainty is certain or uncertain.")


def roller(d, ayar):
    if ayar.startswith("k"):
        return d[f"rol_{ayar}"].values
    if ayar == "rejim":
        return d["rol_rejim"].values
    if ayar.startswith("wcb_"):
        return d[ayar].map({"train": "egitim", "val": "dogrulama", "test": "test"}).values
    raise ValueError(ayar)


def model_yukle(ad):
    tok = AutoTokenizer.from_pretrained(ad, revision=revision(ad))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        ad, revision=revision(ad), dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="eager",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
    return tok, model


def tur_sonu(tok):
    """Asistan cevabını bitiren token: Gemma'da <end_of_turn>, Qwen3 ve phi-4'te <|im_end|> (eos)."""
    return "<end_of_turn>" if "<end_of_turn>" in tok.get_vocab() else tok.eos_token


def toplu_kodla(tok, ornekler, max_len):
    """(istem, cevap) çiftleri -> sola doldurulmuş giriş; kayıp yalnızca sondaki cevap token'larında."""
    ids_l, cevap_l = [], []
    son = tur_sonu(tok)
    for p, c in ornekler:
        pid = tok(p, add_special_tokens=False)["input_ids"]
        cid = tok(c + son, add_special_tokens=False)["input_ids"]
        ids_l.append(pid[-(max_len - len(cid)):] + cid)
        cevap_l.append(cid)
    ids, mask, pos = sola_doldur(ids_l, tok.pad_token_id)
    K = max(map(len, cevap_l))
    lab = torch.full((len(ids_l), K), -100)
    for i, c in enumerate(cevap_l):
        lab[i, K - len(c):] = torch.tensor(c)
    return ids, mask, pos, lab


def kayip(model, ids, mask, pos, lab):
    K = lab.shape[1]
    lg = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), position_ids=pos.cuda(),
               logits_to_keep=K + 1).logits[:, :-1]  # son K+1 pozisyon; son pozisyonun tahmini gereksiz
    return torch.nn.functional.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), lab.cuda().reshape(-1),
                                             ignore_index=-100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kosul", required=True, choices=["yok", "oku", "getir", "uret"])
    ap.add_argument("--ayar", required=True)
    ap.add_argument("--model", default="google/gemma-3-4b-it")
    ap.add_argument("--zero-shot", action="store_true")
    ap.add_argument("--epoch", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--etiket", default="", help="çıktı klasörüne ek (ör. pilot)")
    ap.add_argument("--cok-gorev", action="store_true",
                    help="cevap 'duruş; zamansallık; kesinlik'. Duruş ilk sırada; değerlendirme aynı (duruş olasılığı)")
    a = ap.parse_args()

    random.seed(a.tohum); np.random.seed(a.tohum); torch.manual_seed(a.tohum)
    kisa = a.model.split("/")[-1].lower()
    cikti = os.path.join(SONUC, kisa, a.kosul, a.ayar + ("_zs" if a.zero_shot else "") + (f"_{a.etiket}" if a.etiket else ""))
    os.makedirs(cikti, exist_ok=True)

    d = yukle_veri()
    d["rol"] = roller(d, a.ayar)
    satirlar = d.to_dict("records")

    tok, model = model_yukle(a.model)
    istemler = [sohbet(tok, girdi(r, a.kosul, a.ayar).replace(TEK, COK) if a.cok_gorev else girdi(r, a.kosul, a.ayar))
                for r in satirlar]
    if a.cok_gorev:
        assert all(COK in p for p in istemler)
    cevaplar = (d.durus + "; " + d.zaman + "; " + d.kesinlik).values if a.cok_gorev else d.durus.values
    d["istem_uzunluk"] = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in istemler]
    print(f"{a.kosul}/{a.ayar}: rol {d.rol.value_counts().to_dict()}, istem token medyan {d.istem_uzunluk.median():.0f} "
          f"max {d.istem_uzunluk.max()}", flush=True)
    t0 = time.time()
    gecmis = []

    egit_idx = np.flatnonzero(d.rol.values == "egitim")
    dog_idx = np.flatnonzero(d.rol.values == "dogrulama")

    def dogrulama_f1(m):
        p = etiket_olasiliklari(m, tok, [istemler[i] for i in dog_idx])
        return metrikler(d.durus.values[dog_idx], p)["macro_f1"]

    if not a.zero_shot:
        if "4b" in kisa:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        else:
            # Büyük modeller: prepare_model_for_kbit_training donmuş embedding/lm_head/görüntü kulesini fp32'ye
            # çevirir (12B'de +4 GB, 14B'de +6 GB) ve 16 GB'a sığmaz. Donmuş ağırlıklar bf16 kalır.
            for p in model.parameters():
                p.requires_grad = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
            model.enable_input_require_grads()
        # Gemma 3 çok kipli: yalnızca dil modeli katmanları (görüntü kulesi hariç). Diğer aileler metin-only;
        # phi-4'te q/k/v ve gate/up birleşik (qkv_proj, gate_up_proj).
        if any("language_model" in n for n, _ in model.named_modules()):
            lora_hedef = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
        else:
            lora_hedef = r".*\.(q_proj|k_proj|v_proj|qkv_proj|o_proj|gate_proj|up_proj|gate_up_proj|down_proj)"
        cfg = LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules=lora_hedef)
        model = get_peft_model(model, cfg)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
        adim = math.ceil(len(egit_idx) / a.batch) * a.epoch
        sch = get_cosine_schedule_with_warmup(opt, int(0.06 * adim), adim)
        en_iyi, en_iyi_ep = -1, -1
        for ep in range(a.epoch):
            model.train()
            sira = np.random.permutation(egit_idx)
            kayiplar = []
            for b in range(0, len(sira), a.batch):
                idx = sira[b:b + a.batch]
                ids, mask, pos, lab = toplu_kodla(tok, [(istemler[i], cevaplar[i]) for i in idx], a.max_len)
                loss = kayip(model, ids, mask, pos, lab)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
                kayiplar.append(loss.item())
            f1 = dogrulama_f1(model)
            gecmis.append(dict(epoch=ep + 1, kayip=float(np.mean(kayiplar)), dogrulama_macro_f1=f1,
                               sure_sn=time.time() - t0))
            print(f"  epoch {ep + 1}: kayıp {np.mean(kayiplar):.4f}  doğrulama macro-F1 {f1:.4f}  "
                  f"({time.time() - t0:.0f} sn)", flush=True)
            if f1 > en_iyi:
                en_iyi, en_iyi_ep = f1, ep + 1
                model.save_pretrained(os.path.join(cikti, "adaptor"))
        # en iyi epoch'un adaptörünü geri yükle
        if en_iyi_ep != a.epoch:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(model, load_file(os.path.join(cikti, "adaptor", "adapter_model.safetensors")))
        print(f"  en iyi epoch: {en_iyi_ep}", flush=True)
        del opt, sch
        torch.cuda.empty_cache()

    # tüm cümleler için olasılık (test + doğrulama + eğitim; analizlerde rol'e göre süzülür)
    hedef = np.flatnonzero(d.rol.values != "egitim") if not a.zero_shot else np.arange(len(d))
    P = etiket_olasiliklari(model, tok, [istemler[i] for i in hedef])
    t = d.iloc[hedef][["wcb_id", "rol", "durus", "rejim", "toplanti"]].copy()
    for j, e in enumerate(ETIKETLER):
        t[f"p_{e}"] = P[:, j]
    t["tahmin"] = [ETIKETLER[i] for i in P.argmax(1)]
    t.to_parquet(os.path.join(cikti, "tahminler.parquet"), index=False)

    ozet = dict(vars(a), sure_sn=time.time() - t0, gecmis=gecmis,
                istem_token_medyan=float(d.istem_uzunluk.median()))
    for rol_adi in ["test", "dogrulama"]:
        s = t[t.rol == rol_adi]
        if len(s):
            ozet[rol_adi] = metrikler(s.durus.values, s[[f"p_{e}" for e in ETIKETLER]].values)
    if a.zero_shot:
        ozet["hepsi"] = metrikler(t.durus.values, t[[f"p_{e}" for e in ETIKETLER]].values)
    if a.ayar == "rejim":
        for rj in ["R2", "R3"]:
            s = t[(t.rol == "test") & (t.rejim == rj)]
            ozet[f"test_{rj}"] = metrikler(s.durus.values, s[[f"p_{e}" for e in ETIKETLER]].values)
    json.dump(ozet, open(os.path.join(cikti, "ozet.json"), "w"), indent=2, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in ozet.items() if k.startswith(("test", "dogrulama"))}, indent=1))


if __name__ == "__main__":
    main()
