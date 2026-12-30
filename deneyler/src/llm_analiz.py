"""LLM etiketleyiciler (ChatGPT, Claude; web arayüzü). Girdi: insan/llm/{gpt,claude}_dosya{1,3}.txt ve
insan/gizli/anahtar.csv. Çıktı: sonuclar/LLM_ETIKET.md.

Her LLM iki dosyayı ayrı geçici sohbetlerde etiketledi: dosya 1 = A bağlamsız + B bağlamlı, dosya 3 = D (B cümleleri)
bağlamsız + E (A cümleleri) bağlamlı. Böylece 200 cümlenin her biri aynı model tarafından hem bağlamsız hem bağlamlı
etiketlendi; bağlam etkisi eşleştirilmiş. Aralıklar toplantı kümesi bootstrap'ı (2.000 tekrar)."""
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

KOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LLM = os.path.join(KOK, "insan", "llm")
SONUC = os.path.join(KOK, "sonuclar")
L = ["hawkish", "dovish", "neutral", "irrelevant"]
B_SAY = 2000
BAGLAM = {"A": "yok", "B": "var", "D": "yok", "E": "var"}
CUMLE = {"A": "A", "B": "B", "D": "B", "E": "A"}
LLMLER = {"gpt": "ChatGPT", "claude": "Claude"}
MODELLER = [("gemma-3-4b-it", "yok"), ("gemma-3-4b-it", "oku"), ("gemma-3-12b-it", "yok"), ("gemma-3-12b-it", "oku"),
            ("roberta-large", "yok"), ("roberta-large", "oku")]


def oku_txt(f):
    """Yapıştırılmış yanıt: 'kod,etiket,not' satırları. Aynı kod birden çok kez geçerse sonuncusu alınır."""
    r = {}
    for l in open(f, encoding="utf-8"):
        m = re.match(r"\s*([A-E]\d{3})\s*,\s*([a-zA-Z]+)\s*(?:,|$)", l)
        if m:
            r[m.group(1)] = m.group(2).lower()
    s = pd.Series(r, name="etiket")
    bad = s[~s.isin(L)]
    assert bad.empty, f"{f}: geçersiz etiket {bad.to_dict()}"
    return s


def yukle():
    a = pd.read_csv(os.path.join(KOK, "insan", "gizli", "anahtar.csv"))
    a = a[(a.tur == 1) & a.kod.str[0].isin(list("ABDE"))].set_index("kod")
    a["kume"] = a.index.str[0]
    a["bag"] = a.kume.map(BAGLAM)
    a["cumle"] = a.kume.map(CUMLE)
    g = a[a.kume.isin(["A", "B"])].set_index("wcb_id")[["wcb_etiket", "toplanti", "rejim", "cumle"]].copy()
    for m in LLMLER:
        s = pd.concat([oku_txt(os.path.join(LLM, f"{m}_dosya{i}.txt")) for i in (1, 3)])
        eksik = sorted(set(a.index) - set(s.index))
        assert not eksik, f"{m}: eksik kodlar {eksik[:10]}"
        x = a.join(s, how="inner")
        for b in ("yok", "var"):
            g[f"{m}_{b}"] = x[x.bag == b].set_index("wcb_id").etiket
    for m, c in MODELLER:
        yol = [os.path.join(SONUC, m, c, f"k{i}", "tahminler.parquet") for i in range(5)]
        if all(os.path.exists(y) for y in yol):
            t = pd.concat([pd.read_parquet(y) for y in yol])
            g[f"{m}_{c}"] = t[t.rol == "test"].set_index("wcb_id").tahmin.reindex(g.index)
    assert g.notna().all().all(), g.isna().sum()[g.isna().sum() > 0]
    return g.reset_index()


def acc(s, c):
    return np.mean(s[c] == s.wcb_etiket)


def mf1(s, c):
    return f1_score(s.wcb_etiket, s[c], labels=L, average="macro", zero_division=0)


def boot(x, fn, rng):
    gr = x.groupby("toplanti").indices
    ms = list(gr)
    v = [fn(x.iloc[np.concatenate([gr[ms[i]] for i in rng.choice(len(ms), len(ms))])]) for _ in range(B_SAY)]
    return fn(x), np.percentile(v, [2.5, 97.5])


def ga(t, isaret=False):
    f = "+.3f" if isaret else ".3f"
    return f"{t[0]:{f}} [{t[1][0]:{f}}, {t[1][1]:{f}}]"


def main():
    rng = np.random.default_rng(0)
    g = yukle()
    yaz_ = []
    yaz = yaz_.append
    yaz("# LLM etiketleyiciler: ChatGPT ve Claude (web arayüzü)\n")
    yaz("_Otomatik üretildi (deneyler/src/llm_analiz.py). Aralıklar toplantı kümesi bootstrap'ı, 2.000 tekrar._\n")
    yaz(f"{len(g)} cümle ({g.toplanti.nunique()} toplantı), her biri her LLM tarafından bir kez bağlamsız, bir kez bağlamlı "
        "etiketlendi (ayrı geçici sohbetler, aynı istem, insan etiketçilerle aynı dosyalar ve kılavuz). "
        "Model ve ayarlar: insan/llm/kayit.txt. Ince ayarlı modellerin tahminleri 5 katlı toplantı-gruplu CV'nin "
        "test katlarından (tohum 0).\n")

    yaz("## 1. WCB etiketiyle uyum ve bağlamın etkisi\n")
    yaz("| Etiketleyici | Bağlam | Doğruluk [95% GA] | Macro-F1 [95% GA] |")
    yaz("|---|---|---|---|")
    for m, ad in LLMLER.items():
        for b in ("yok", "var"):
            c = f"{m}_{b}"
            yaz(f"| {ad} | {b} | {ga(boot(g, lambda s: acc(s, c), rng))} | {ga(boot(g, lambda s: mf1(s, c), rng))} |")
    yaz("\nBağlamlı − bağlamsız (aynı model, aynı cümleler):\n")
    yaz("| Etiketleyici | Δ doğruluk | Δ macro-F1 | Karar değişimi | yanlış→doğru | doğru→yanlış | Δ doğruluk A / B cümleleri |")
    yaz("|---|---|---|---|---|---|---|")
    for m, ad in LLMLER.items():
        y, v = f"{m}_yok", f"{m}_var"
        da = boot(g, lambda s: acc(s, v) - acc(s, y), rng)
        df = boot(g, lambda s: mf1(s, v) - mf1(s, y), rng)
        dg = boot(g, lambda s: np.mean(s[y] != s[v]), rng)
        yd = int(((g[y] != g.wcb_etiket) & (g[v] == g.wcb_etiket)).sum())
        dy = int(((g[y] == g.wcb_etiket) & (g[v] != g.wcb_etiket)).sum())
        yari = " / ".join(f"{acc(h, v) - acc(h, y):+.3f}" for _, h in g.groupby("cumle"))
        yaz(f"| {ad} | {ga(da, True)} | {ga(df, True)} | {ga(dg)} | {yd} | {dy} | {yari} |")

    yaz("\n## 2. ChatGPT–Claude uyumu\n")
    yaz("| Bağlam | uyum [95% GA] | Cohen κ [95% GA] |")
    yaz("|---|---|---|")
    for b in ("yok", "var"):
        yaz(f"| {b} | {ga(boot(g, lambda s: np.mean(s[f'gpt_{b}'] == s[f'claude_{b}']), rng))} | "
            f"{ga(boot(g, lambda s: cohen_kappa_score(s[f'gpt_{b}'], s[f'claude_{b}'], labels=L), rng))} |")
    k = lambda s, b: cohen_kappa_score(s[f"gpt_{b}"], s[f"claude_{b}"], labels=L)
    yaz(f"\nκ, bağlamlı − bağlamsız: {ga(boot(g, lambda s: k(s, 'var') - k(s, 'yok'), rng), True)}. "
        "Karşılaştırma: WCB'nin TCMB etiketçi çifti duruşta %54,2 uyum (Shah vd. 2025, Ek H.18).")
    for b in ("yok", "var"):
        o = g[g[f"gpt_{b}"] == g[f"claude_{b}"]]
        yaz(f"\nİki LLM'in anlaştığı cümlelerde ({b}, n={len(o)}) WCB uyumu: {acc(o, f'gpt_{b}'):.3f}; "
            f"anlaşmadıkları cümlelerde (n={len(g) - len(o)}) GPT {acc(g.drop(o.index), f'gpt_{b}'):.3f}, "
            f"Claude {acc(g.drop(o.index), f'claude_{b}'):.3f}.")

    yaz("\n## 3. Aynı 200 cümlede ince ayarlı modellerle karşılaştırma\n")
    yaz("| Sistem | Bağlam | Doğruluk | Macro-F1 |")
    yaz("|---|---|---|---|")
    for m, ad in LLMLER.items():
        for b in ("yok", "var"):
            yaz(f"| {ad} (sıfır atış, kılavuzlu) | {b} | {acc(g, f'{m}_{b}'):.3f} | {mf1(g, f'{m}_{b}'):.3f} |")
    for m, c in MODELLER:
        col = f"{m}_{c}"
        if col in g:
            yaz(f"| {m} (ince ayarlı) | {c} | {acc(g, col):.3f} | {mf1(g, col):.3f} |")
    yaz("\nBağlam kazancı (doğruluk), aynı 200 cümle: ince ayarlı model (oku − yok) ve sıfır atış LLM (bağlamlı − bağlamsız):\n")
    for m in ("gemma-3-4b-it", "gemma-3-12b-it", "roberta-large"):
        if f"{m}_oku" in g:
            yaz(f"- {m}: {ga(boot(g, lambda s: acc(s, f'{m}_oku') - acc(s, f'{m}_yok'), rng), True)}")
    for l, ad in LLMLER.items():
        if "gemma-3-4b-it_oku" in g:
            fn = lambda s: (acc(s, "gemma-3-4b-it_oku") - acc(s, "gemma-3-4b-it_yok")) - (acc(s, f"{l}_var") - acc(s, f"{l}_yok"))
            yaz(f"- Fark: Gemma 4B kazancı − {ad} kazancı: {ga(boot(g, fn, rng), True)}")
    for m, ad in LLMLER.items():
        if "gemma-3-4b-it_yok" in g:
            d = boot(g, lambda s: acc(s, "gemma-3-4b-it_yok") - acc(s, f"{m}_yok"), rng)
            yaz(f"\nGemma 4B (yok) − {ad} (yok), doğruluk: {ga(d, True)}")

    yaz("\n## 4. Etiket dağılımı\n")
    yaz("| Kaynak | " + " | ".join(L) + " |")
    yaz("|---|" + "---|" * len(L))
    for c in ["wcb_etiket"] + [f"{m}_{b}" for m in LLMLER for b in ("yok", "var")]:
        v = g[c].value_counts()
        yaz(f"| {c} | " + " | ".join(str(v.get(x, 0)) for x in L) + " |")

    cikti = os.path.join(SONUC, "LLM_ETIKET.md")
    with open(cikti, "w") as fh:
        fh.write("\n".join(yaz_) + "\n")
    print(cikti)


if __name__ == "__main__":
    main()
