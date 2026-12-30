"""İnsan etiketleme analizi (RQ4). Girdi: insan/doldurulan/etiketleme_tur{1,2}_{kisi|etiketci}N.xlsx ve
insan/gizli/anahtar.csv. Çıktı: sonuclar/INSAN.md.

Kümeler (kod öneki): A = A cümleleri bağlamsız, B = B cümleleri bağlamlı (çift 1, Tur 1);
D = B cümleleri bağlamsız, E = A cümleleri bağlamlı (çift 2, Tur 1, çapraz);
C = A cümleleri bağlamlı (çift 1, Tur 2, en az 7 gün sonra).
Çapraz tasarımda her cümle bir çift tarafından bağlamsız, öteki çift tarafından bağlamlı etiketlenir; çift farkı
iki cümle kümesinin ortalamasında dengelenir. Aralıklar toplantı kümesi bootstrap'ı (2.000 tekrar)."""
import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

KOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INSAN = os.path.join(KOK, "insan")
DOLDURULAN = os.environ.get("INSAN_DOLDURULAN", os.path.join(INSAN, "doldurulan"))
SONUC = os.path.join(KOK, "sonuclar")
CIKTI = os.environ.get("INSAN_CIKTI", os.path.join(SONUC, "INSAN.md"))
L = ["hawkish", "dovish", "neutral", "irrelevant"]
B_SAY = 2000
BAGLAM = {"A": "yok", "B": "var", "C": "var", "D": "yok", "E": "var"}
CUMLE = {"A": "A", "B": "B", "C": "A", "D": "B", "E": "A"}
TUR = {"A": 1, "B": 1, "C": 2, "D": 1, "E": 1}


def oku_dosya(f):
    xl = pd.ExcelFile(f)
    h = pd.concat([pd.read_excel(f, sheet_name=s)[["kod", "etiket", "not"]] for s in xl.sheet_names
                   if re.fullmatch(r"[A-E]_baglam(siz|li)", s)])
    h["etiket"] = h.etiket.astype(str).str.strip().str.lower().replace({"nan": np.nan})
    return h


def yukle():
    anahtar = pd.read_csv(os.path.join(INSAN, "gizli", "anahtar.csv"))
    uzun = []
    for f in sorted(glob.glob(os.path.join(DOLDURULAN, "etiketleme_tur*_*.xlsx"))):
        m = re.search(r"tur(\d)_(?:kisi|etiketci)(\d)", os.path.basename(f))
        if m:
            uzun.append(oku_dosya(f).assign(kisi=f"k{m.group(2)}"))
    h = pd.concat(uzun).dropna(subset=["etiket"])
    h = h.merge(anahtar[["kod", "wcb_id", "wcb_etiket", "rejim", "toplanti"]], on="kod")
    h["kume"] = h.kod.str[0]
    h["baglam"] = h.kume.map(BAGLAM)
    h["cumle_kumesi"] = h.kume.map(CUMLE)
    return h


def boot(x, fn, rng):
    """Toplantı kümesi bootstrap: nokta tahmini, %95 GA, dağılım. x: uzun tablo (toplanti sütunu olan)."""
    gr = x.groupby("toplanti").indices
    ms = list(gr)
    v = []
    for _ in range(B_SAY):
        sec = rng.choice(len(ms), len(ms))
        v.append(fn(x.iloc[np.concatenate([gr[ms[i]] for i in sec])]))
    return fn(x), np.percentile(v, [2.5, 97.5]), np.array(v)


def ga(t, isaret=False):
    f = "+.3f" if isaret else ".3f"
    return f"{t[0]:{f}} [{t[1][0]:{f}}, {t[1][1]:{f}}]"


def cift_kappa(s, kume):
    """Bir kümede iki etiketçinin κ'sı (bootstrap'ta tekrarlanan toplantılar ayrı satır sayılır)."""
    x = s[s.kume == kume]
    k = sorted(x.kisi.unique())
    if len(k) < 2:
        return np.nan
    x = x.assign(sira=x.groupby(["kisi", "wcb_id"]).cumcount())
    g = x.pivot_table(index=["wcb_id", "sira"], columns="kisi", values="etiket", aggfunc="first").dropna()
    return cohen_kappa_score(g[k[0]], g[k[1]], labels=L)


def cift_uyum(s, kume):
    x = s[s.kume == kume]
    k = sorted(x.kisi.unique())
    x = x.assign(sira=x.groupby(["kisi", "wcb_id"]).cumcount())
    g = x.pivot_table(index=["wcb_id", "sira"], columns="kisi", values="etiket", aggfunc="first").dropna()
    return np.mean(g[k[0]] == g[k[1]])


def main():
    rng = np.random.default_rng(0)
    h = yukle()
    kumeler = [k for k in "ABDEC" if k in set(h.kume)]
    yaz_ = []
    yaz = yaz_.append
    yaz("# İnsan etiketleme sonuçları (RQ4)\n")
    yaz("_Otomatik üretildi (deneyler/src/insan_analiz.py). Aralıklar toplantı kümesi bootstrap'ı, 2.000 tekrar._\n")
    yaz("Etiketler etiketçilerden kâğıt, form ya da mesajla toplandı ve betikle Excel'e aktarıldı. "
        "Çift 1 (k1, k2): A bağlamsız, B bağlamlı; Tur 2'de C = A cümleleri bağlamlı. "
        "Çift 2 (k3, k4), çapraz: D = B cümleleri bağlamsız, E = A cümleleri bağlamlı.\n")
    yaz("| Küme | Cümleler | Bağlam | Tur | Etiketçiler | n |")
    yaz("|---|---|---|---|---|---|")
    for k in kumeler:
        x = h[h.kume == k]
        yaz(f"| {k} | {CUMLE[k]} | {BAGLAM[k]} | {TUR[k]} | {', '.join(sorted(x.kisi.unique()))} | {x.wcb_id.nunique()} |")

    # 1. Etiketçiler arası uyum
    yaz("\n## 1. Etiketçiler arası uyum\n")
    yaz("WCB'nin kendi TCMB etiketçi çifti: duruşta %54,2 uyum (Shah vd. 2025, Ek H.18).\n")
    yaz("| Küme | Cümleler | Bağlam | Etiketçiler | uyum [95% GA] | Cohen κ [95% GA] |")
    yaz("|---|---|---|---|---|---|")
    bs = {}
    for k in kumeler:
        x = h[h.kume == k].reset_index(drop=True)
        if x.kisi.nunique() < 2:
            continue
        bs[k] = boot(x, lambda s, k=k: cift_kappa(s, k), rng)
        u = boot(x, lambda s, k=k: cift_uyum(s, k), rng)
        yaz(f"| {k} | {CUMLE[k]} | {BAGLAM[k]} | {', '.join(sorted(x.kisi.unique()))} | {ga(u)} | {ga(bs[k])} |")

    yaz("\nBağlamın etiketçiler arası κ'ya etkisi (bağlamlı − bağlamsız):\n")
    if {"A", "B"} <= set(bs):
        f = bs["B"][2] - bs["A"][2]
        yaz(f"- Çift 1, B − A (farklı cümleler): {bs['B'][0] - bs['A'][0]:+.3f} [{np.percentile(f, 2.5):+.3f}, {np.percentile(f, 97.5):+.3f}]")
    if {"A", "B", "D", "E"} <= set(bs):
        x = h[h.kume.isin(list("ABDE"))].reset_index(drop=True)
        capraz = lambda s: ((cift_kappa(s, "E") - cift_kappa(s, "A")) + (cift_kappa(s, "B") - cift_kappa(s, "D"))) / 2
        yaz(f"- A cümleleri, E − A (aynı cümleler, farklı çiftler): {bs['E'][0] - bs['A'][0]:+.3f}")
        yaz(f"- B cümleleri, B − D (aynı cümleler, farklı çiftler): {bs['B'][0] - bs['D'][0]:+.3f}")
        yaz(f"- **Çapraz tahmin** (iki kümenin ortalaması; çift farkı dengelenir): {ga(boot(x, capraz, rng), True)}")
    if {"A", "C"} <= set(bs):
        x = h[h.kume.isin(["A", "C"])].reset_index(drop=True)
        yaz(f"- Çift 1, C − A (aynı cümleler, aynı kişiler, Tur 2): "
            f"{ga(boot(x, lambda s: cift_kappa(s, 'C') - cift_kappa(s, 'A'), rng), True)}")

    # 2. WCB ile uyum
    yaz("\n## 2. WCB etiketiyle uyum\n")
    yaz("| Küme | Cümleler | Bağlam | " + " | ".join(sorted(h.kisi.unique())) + " |")
    yaz("|---|---|---|" + "---|" * h.kisi.nunique())
    for k in kumeler:
        x = h[h.kume == k]
        hucre = []
        for p in sorted(h.kisi.unique()):
            y = x[x.kisi == p]
            hucre.append(f"{np.mean(y.etiket == y.wcb_etiket):.3f} (κ {cohen_kappa_score(y.etiket, y.wcb_etiket, labels=L):.2f})"
                         if len(y) else "")
        yaz(f"| {k} | {CUMLE[k]} | {BAGLAM[k]} | " + " | ".join(hucre) + " |")
    t1 = h[h.kume.isin(list("ABDE"))].reset_index(drop=True)
    if {"D", "E"} <= set(t1.kume):
        fark = lambda s: np.mean(s[s.baglam == "var"].etiket == s[s.baglam == "var"].wcb_etiket) - \
            np.mean(s[s.baglam == "yok"].etiket == s[s.baglam == "yok"].wcb_etiket)
        yaz(f"\nWCB uyumu, bağlamlı − bağlamsız (Tur 1, dört etiketçi, 200 cümlenin her biri iki koşulda): "
            f"{ga(boot(t1, fark, rng), True)}")
    yaz("\nEtiket dağılımı (Tur 1):\n")
    yaz("| Kaynak | " + " | ".join(L) + " |")
    yaz("|---|" + "---|" * len(L))
    w = t1.drop_duplicates("wcb_id").wcb_etiket.value_counts()
    yaz("| WCB (200 cümle) | " + " | ".join(str(w.get(c, 0)) for c in L) + " |")
    for p in sorted(t1.kisi.unique()):
        v = t1[t1.kisi == p].etiket.value_counts()
        yaz(f"| {p} | " + " | ".join(str(v.get(c, 0)) for c in L) + " |")
    n = h.dropna(subset=["not"])
    if len(n):
        yaz("\nNot düşülen satırlarda WCB uyumu: " + ", ".join(
            f"{p} {np.mean(g.etiket == g.wcb_etiket):.3f} (n={len(g)}) / notsuz "
            f"{np.mean(h[(h.kisi == p) & h['not'].isna()].etiket == h[(h.kisi == p) & h['not'].isna()].wcb_etiket):.3f}"
            for p, g in n.groupby("kisi")) + ".")

    # 3. Modelleri WCB'ye ve insan ortak kararına göre puanlamak
    yaz("\n## 3. Modeller: WCB etiketine ve insan ortak kararına göre doğruluk\n")
    yaz("İnsan ortak kararı: bir kümede iki etiketçinin anlaştığı cümleler. Modeller WCB etiketleriyle eğitildi. "
        "Kümeler küçük ve irrelevant seyrek olduğu için macro-F1 yerine doğruluk verildi.\n")
    tah = {}
    for m, c in [("gemma-3-4b-it", "yok"), ("gemma-3-4b-it", "oku"), ("gemma-3-12b-it", "yok"),
                 ("gemma-3-12b-it", "oku"), ("roberta-large", "yok"), ("roberta-large", "oku")]:
        yol = [os.path.join(SONUC, m, c, f"k{i}", "tahminler.parquet") for i in range(5)]
        if all(os.path.exists(y) for y in yol):
            t = pd.concat([pd.read_parquet(y) for y in yol])
            tah[f"{m} {c}"] = t[t.rol == "test"].set_index("wcb_id").tahmin
    ortak = {}
    for k in kumeler:
        x = h[h.kume == k].pivot_table(index=["wcb_id", "wcb_etiket"], columns="kisi", values="etiket", aggfunc="first").dropna()
        if x.shape[1] >= 2:
            ortak[k] = x[x.iloc[:, 0] == x.iloc[:, 1]].iloc[:, 0].rename("insan").reset_index()
    if ortak:
        yaz("| Model | " + " | ".join(f"{k} ({BAGLAM[k]}, n={len(o)}): WCB / insan" for k, o in ortak.items()) + " |")
        yaz("|---|" + "---|" * len(ortak))
        for ad, p in tah.items():
            yaz(f"| {ad} | " + " | ".join(
                f"{np.mean(o.wcb_id.map(p) == o.wcb_etiket):.3f} / {np.mean(o.wcb_id.map(p) == o.insan):.3f}"
                for o in ortak.values()) + " |")

    # 4. Tur 2: aynı etiketçinin kararı bağlamla değişiyor mu
    if "C" in kumeler:
        yaz("\n## 4. Bağlamla karar değişimi (aynı etiketçi, A → C, aynı cümleler)\n")
        yaz("| Etiketçi | n | karar değişimi [95% GA] | WCB uyumu A | WCB uyumu C |")
        yaz("|---|---|---|---|---|")
        for p in sorted(h[h.kume == "C"].kisi.unique()):
            x = h[(h.kisi == p) & h.kume.isin(["A", "C"])].pivot_table(
                index=["wcb_id", "toplanti", "wcb_etiket"], columns="kume", values="etiket", aggfunc="first").dropna().reset_index()
            yaz(f"| {p} | {len(x)} | {ga(boot(x, lambda s: np.mean(s.A != s.C), rng))} | "
                f"{np.mean(x.A == x.wcb_etiket):.3f} | {np.mean(x.C == x.wcb_etiket):.3f} |")

    with open(CIKTI, "w") as fh:
        fh.write("\n".join(yaz_) + "\n")
    print(CIKTI)


if __name__ == "__main__":
    main()
