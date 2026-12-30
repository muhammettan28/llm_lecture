"""Tüm sonuçları toplar: ana tablo, hipotez testleri (toplantı bootstrap + Holm), rejim, sızıntı, stres, P0–P4.

Eldeki sonuçlarla çalışır (eksik katlar/koşullar atlanır). Çıktı: deneyler/sonuclar/SONUCLAR.md
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ortak import ETIKETLER, SONUC

B = 2000
KATLAR = [f"k{i}" for i in range(5)]
KOSULLAR = ["yok", "oku", "getir", "uret"]
P_SUT = [f"p_{e}" for e in ETIKETLER]
rng = np.random.default_rng(0)
cikti = []


def yaz(s=""):
    print(s)
    cikti.append(s)


# ---------- bootstrap altyapısı: toplantı başına sayımlar, (B, M) çoklukla toplanır ----------
def sayimlar(t):
    """t: durus, tahmin, toplanti -> toplantılar, (M, 4, 3) tp/fp/fn"""
    tl = t.toplanti.values
    M = pd.unique(tl)
    ix = pd.Index(M).get_indexer(tl)
    C = np.zeros((len(M), len(ETIKETLER), 3))
    for j, e in enumerate(ETIKETLER):
        g, p = t.durus.values == e, t.tahmin.values == e
        np.add.at(C[:, j, 0], ix, g & p)
        np.add.at(C[:, j, 1], ix, ~g & p)
        np.add.at(C[:, j, 2], ix, g & ~p)
    return M, C


def f1_sayimdan(C, siniflar=4):
    tp, fp, fn = C[..., :siniflar, 0], C[..., :siniflar, 1], C[..., :siniflar, 2]
    pay = 2 * tp
    payda = 2 * tp + fp + fn
    return np.where(payda > 0, pay / np.maximum(payda, 1), 0).mean(-1)


def agirliklar(M):
    W = np.zeros((B, M))
    idx = rng.integers(0, M, size=(B, M))
    for b in range(B):
        W[b] = np.bincount(idx[b], minlength=M)
    return W


def macro_f1_ci(t, siniflar=4):
    M, C = sayimlar(t)
    W = agirliklar(len(M))
    bs = f1_sayimdan(np.einsum("bm,mjk->bjk", W, C), siniflar)
    return f1_sayimdan(C.sum(0), siniflar), np.percentile(bs, [2.5, 97.5])


def fark_testi(a, b, siniflar=4):
    """a, b: aynı cümleler (wcb_id) üzerinde iki tahmin tablosu. macro-F1(a) - macro-F1(b), CI, iki yönlü p."""
    a = a.set_index("wcb_id"); b = b.set_index("wcb_id").loc[a.index]
    M = pd.unique(a.toplanti.values)
    _, Ca = sayimlar(a.reset_index()); _, Cb = sayimlar(b.reset_index().assign(toplanti=a.toplanti.values))
    W = agirliklar(len(M))
    d = f1_sayimdan(np.einsum("bm,mjk->bjk", W, Ca), siniflar) - f1_sayimdan(np.einsum("bm,mjk->bjk", W, Cb), siniflar)
    d0 = f1_sayimdan(Ca.sum(0), siniflar) - f1_sayimdan(Cb.sum(0), siniflar)
    p = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))
    return d0, np.percentile(d, [2.5, 97.5]), p


def oran_fark_testi(x, y, toplanti):
    """Cümle düzeyinde iki 0/1 dizinin ortalama farkı, toplantı bootstrap."""
    M, ix = np.unique(toplanti, return_inverse=True)
    sx, sy, n = (np.bincount(ix, weights=v, minlength=len(M)) for v in (x, y, np.ones(len(x))))
    W = agirliklar(len(M))
    d = (W @ sx - W @ sy) / (W @ n)
    p = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))
    return x.mean() - y.mean(), np.percentile(d, [2.5, 97.5]), p


def holm(pler):
    sira = np.argsort(pler)
    m = len(pler)
    duz = np.empty(m)
    enb = 0
    for r, i in enumerate(sira):
        enb = max(enb, (m - r) * pler[i])
        duz[i] = min(1.0, enb)
    return duz


# ---------- yükleme ----------
def oku_tahmin(model, kosul, ayar, rol="test"):
    y = os.path.join(SONUC, model, kosul, ayar, "tahminler.parquet")
    if not os.path.exists(os.path.join(SONUC, model, kosul, ayar, "ozet.json")):
        return None
    t = pd.read_parquet(y)
    return t if rol is None else t[t.rol == rol]


def oof(model, kosul, katlar):
    parca = [oku_tahmin(model, kosul, k) for k in katlar]
    if any(p is None for p in parca):
        return None
    return pd.concat(parca, ignore_index=True)


def tamam_katlar(model, kosullar):
    return [k for k in KATLAR if all(os.path.exists(os.path.join(SONUC, model, c, k, "ozet.json")) for c in kosullar)]


def bicim(x, ci=None):
    return f"{x:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci is not None else "")


def sinif_f1(t):
    from sklearn.metrics import f1_score
    return f1_score(t.durus, t.tahmin, labels=ETIKETLER, average=None, zero_division=0)


# ---------- 1. Ana sonuçlar (CV, kat dışı) ----------
G4 = "gemma-3-4b-it"
katlar = tamam_katlar(G4, KOSULLAR)
yaz("# Sonuçlar\n")
yaz(f"_Otomatik üretildi (deneyler/src/analiz.py). Ana tablo, dört koşulun hepsi bitmiş katlardan: {', '.join(katlar) or '-'}._\n")
yaz("## 1. Çapraz doğrulama, kat dışı test tahminleri (Gemma 3 4B QLoRA)\n")
yaz("| Koşul | macro-F1 [95% GA] | kat ort. ± ss | 3-sınıf macro-F1 | doğruluk | F1 hawk / dov / neu / irr |")
yaz("|---|---|---|---|---|---|")
T = {}
for k in KOSULLAR:
    t = oof(G4, k, katlar)
    if t is None or not len(t):
        continue
    T[k] = t
    f, ci = macro_f1_ci(t)
    kat_f = [json.load(open(os.path.join(SONUC, G4, k, a, "ozet.json")))["test"]["macro_f1"] for a in katlar]
    f3, _ = macro_f1_ci(t, 3)
    sf = sinif_f1(t)
    yaz(f"| {k} | {bicim(f, ci)} | {np.mean(kat_f):.3f} ± {np.std(kat_f):.3f} | {f3:.3f} | "
        f"{np.mean(t.durus == t.tahmin):.3f} | {' / '.join(f'{x:.2f}' for x in sf)} |")

yaz("\n### Model karşılaştırması: Yok ve Oku, aynı katlarda\n")
yaz("| Model | Katlar | Yok macro-F1 | Oku macro-F1 | Oku − Yok [95% GA] | Yok 3-sınıf | Oku 3-sınıf |")
yaz("|---|---|---|---|---|---|---|")
onceki_kk = None
for model_ad in ["roberta-large", "gemma-3-12b-it", "qwen3-14b"]:
    kk = [k for k in tamam_katlar(model_ad, ["yok", "oku"]) if k in tamam_katlar(G4, ["yok", "oku"])]
    if not kk:
        continue
    for m in ([G4] if kk != onceki_kk else []) + [model_ad]:
        y_, o_ = oof(m, "yok", kk), oof(m, "oku", kk)
        d0, ci, _ = fark_testi(o_, y_)
        yaz(f"| {m} | {','.join(kk)} | {macro_f1_ci(y_)[0]:.3f} | {macro_f1_ci(o_)[0]:.3f} | "
            f"{d0:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | {macro_f1_ci(y_, 3)[0]:.3f} | {macro_f1_ci(o_, 3)[0]:.3f} |")
    onceki_kk = kk

# ---------- 1b. Eğitim tohumu varyansı ----------
def _yol(c, k, t):
    """Koşul adı 'yok+cg' -> çok görevli adaptör (klasör: <kosul>/k<f>_cokgorev[_tohumT])."""
    if c.endswith("+cg"):
        return c[:-3], k + "_cokgorev" + (f"_tohum{t}" if t else "")
    return c, k + (f"_tohum{t}" if t else "")

def tohum_tahmin(m, c, t):
    return pd.concat([oku_tahmin(m, *_yol(c, k, t)) for k in KATLAR]).set_index("wcb_id")

def var_mi(m, c, t):
    return all(os.path.exists(os.path.join(SONUC, m, *_yol(c, k, t), "ozet.json")) for k in KATLAR)

SATIRLAR = [(G4, c) for c in KOSULLAR] + [(G4, "yok+cg"), (G4, "oku+cg")] + \
    [(m, c) for m in ["gemma-3-12b-it", "roberta-large"] for c in ["yok", "oku"]]
TOHUMLAR = {mc: [t for t in range(6) if var_mi(*mc, t)] for mc in SATIRLAR}
TOHUMLAR = {mc: v for mc, v in TOHUMLAR.items() if 0 in v}
if any(len(v) > 1 for v in TOHUMLAR.values()):
    TT = {(m, c, t): tohum_tahmin(m, c, t) for (m, c), v in TOHUMLAR.items() for t in v}
    ix = TT[(G4, "yok", 0)].index
    mf = {k: macro_f1_ci(v.loc[ix].reset_index())[0] for k, v in TT.items()}
    en = max(max(v) for v in TOHUMLAR.values()) + 1
    yaz("\n### Eğitim tohumu varyansı (5 kat, tohum başına kat dışı macro-F1)\n")
    yaz("| Model | Koşul | " + " | ".join(f"tohum {t}" for t in range(en)) + " | ort. ± ss |")
    yaz("|---|---|" + "---|" * (en + 1))
    for (m, c), v in TOHUMLAR.items():
        h = [f"{mf[(m, c, t)]:.3f}" if t in v else "" for t in range(en)]
        d = [mf[(m, c, t)] for t in v]
        yaz(f"| {m} | {c} | " + " | ".join(h) +
            (f" | {np.mean(d):.3f} ± {np.std(d, ddof=1):.3f} |" if len(d) > 1 else " | — |"))
    yaz("\nTohum ortalamalı farklar (ortak tohumlar; her tohum için fark, sonra ortalama ± ss):\n")
    for A_, B_ in [((G4, "oku"), (G4, "yok")), ((G4, "oku"), (G4, "uret")), ((G4, "getir"), (G4, "yok")),
                   (("gemma-3-12b-it", "oku"), ("gemma-3-12b-it", "yok")), ((G4, "yok"), ("roberta-large", "yok")),
                   ((G4, "oku"), ("roberta-large", "oku")), (("gemma-3-12b-it", "yok"), (G4, "yok")),
                   ((G4, "yok+cg"), (G4, "yok")), ((G4, "oku+cg"), (G4, "oku")), ((G4, "oku+cg"), (G4, "yok+cg"))]:
        ort = sorted(set(TOHUMLAR.get(A_, [])) & set(TOHUMLAR.get(B_, [])))
        if len(ort) > 1:
            d = [mf[(*A_, t)] - mf[(*B_, t)] for t in ort]
            ad = lambda x: x[1] if x[0] == G4 else f"{x[0].split('-')[0]}{'-12b' if '12b' in x[0] else ''} {x[1]}"
            yaz(f"- {ad(A_)} − {ad(B_)} (tohumlar {ort}): " + ", ".join(f"{x:+.3f}" for x in d) +
                f" → ort. {np.mean(d):+.3f} ± {np.std(d, ddof=1):.3f}")
    fark = lambda x, y: np.mean(TT[x].loc[ix].tahmin.values != TT[y].loc[ix].tahmin.values)
    ayni = [f"{c} {fark((G4, c, 0), (G4, c, 1)):.3f}" for c in KOSULLAR if 1 in TOHUMLAR[(G4, c)]]
    fk = [f"{a_}−{b_} {fark((G4, a_, 0), (G4, b_, 0)):.3f}" for a_, b_ in [("yok", "oku"), ("oku", "uret"), ("yok", "getir")]]
    yaz(f"\nFarklı karar oranı (4B): aynı koşul, tohum 0 vs 1: {', '.join(ayni)}; farklı koşul, tohum 0: {', '.join(fk)}. "
        "Koşullar arası ayrışma tohumlar arası ayrışmadan büyük değilse, bağlamın etkisi eğitim rastgeleliğinden ayırt edilemez.")

# ---------- 2. Hipotezler ----------
yaz("\n## 2. Ana hipotezler (toplantı bootstrap, 2.000 tekrar; Holm düzeltmesi)\n")
satirlar = []
for ad, a, b in [("H1: Oku > Yok", "oku", "yok"), ("H2: Oku ≥ Üret", "oku", "uret"), ("H3: Getir > Yok", "getir", "yok")]:
    if a in T and b in T:
        d0, ci, p = fark_testi(T[a], T[b])
        satirlar.append((ad, f"macro-F1 {a} − {b}", d0, ci, p))
STRES = sorted(glob.glob(os.path.join(SONUC, G4, "stres", "k*.parquet")))
S = pd.concat([pd.read_parquet(f) for f in STRES], ignore_index=True) if STRES else None
if S is not None:
    def degisim(adaptor, test):
        o = S[(S.adaptor == adaptor) & (S.test == "orijinal")].set_index("wcb_id")
        x = S[(S.adaptor == adaptor) & (S.test == test)].set_index("wcb_id").loc[o.index]
        return (o.tahmin.values != x.tahmin.values).astype(float), o.toplanti.values
    xo, tl = degisim("oku", "yanlis_baglam")
    xy, _ = degisim("yok", "yanlis_baglam")
    d0, ci, p = oran_fark_testi(xo, xy, tl)
    satirlar.append(("H4: bağlamlı model yanıltıcı bağlamda daha sık karar değiştirir",
                     "karar değişimi oku − yok (yanlış komşular)*", d0, ci, p))
if satirlar:
    ph = holm(np.array([s[4] for s in satirlar]))
    yaz("| Hipotez | Ölçü | Fark [95% GA] | p | Holm p |")
    yaz("|---|---|---|---|---|")
    for (ad, olcu, d0, ci, p), q in zip(satirlar, ph):
        yaz(f"| {ad} | {olcu} | {d0:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | {p:.3f} | {q:.3f} |")
    yaz("\nH2 'en az o kadar iyi' biçiminde: GA'nın alt sınırı belirgin biçimde negatif değilse desteklenir.")
    yaz("\n*H4 karşılaştırması adil değil: Yok adaptörü [CONTEXT] biçimini eğitimde hiç görmedi, yanlış komşularla "
        "dağılım dışı girdi alıyor. Yorum için bölüm 6'daki Oku adaptörünün kendi stres sonuçlarına bakılmalı.")

# ---------- 3. Rejim ----------
yaz("\n## 3. Rejim kayması (R1'de eğit; R2 ve R3'te test)\n")
yaz("| Model | Koşul | R2 macro-F1 | R2 3-sınıf | R3 macro-F1 | R3 3-sınıf |")
yaz("|---|---|---|---|---|---|")
R = {}
for model_ad, kos in [(G4, ["yok", "oku", "getir"]), ("roberta-large", ["yok", "oku"])]:
    for k in kos:
        t = oku_tahmin(model_ad, k, "rejim")
        if t is None:
            continue
        R[(model_ad, k)] = t
        h = []
        for rj in ["R2", "R3"]:
            s = t[t.rejim == rj]
            h += [bicim(*macro_f1_ci(s)), bicim(*macro_f1_ci(s, 3))]
        yaz(f"| {model_ad} | {k} | " + " | ".join(h) + " |")
if (G4, "oku") in R and (G4, "yok") in R and "oku" in T:
    d_r, ci_r, _ = fark_testi(R[(G4, "oku")], R[(G4, "yok")], 3)
    d_c, ci_c, _ = fark_testi(T["oku"], T["yok"], 3)
    yaz(f"\nH5 (ikincil): bağlam kazancı (oku − yok, 3-sınıf macro-F1) rejim dışı {d_r:+.3f} [{ci_r[0]:+.3f}, {ci_r[1]:+.3f}] "
        f"vs çapraz doğrulama {d_c:+.3f} [{ci_c[0]:+.3f}, {ci_c[1]:+.3f}].")

# ---------- 4. Sızıntı ----------
yaz("\n## 4. Sızıntı: WCB rastgele bölünmeleri vs toplantıya göre gruplu CV\n")
yaz("WCB Tablo 14 referansı (yalnız TCMB, RoBERTa-Large): ağırlıklı F1 0,716 ± 0,048.\n")
for m, k in [(G4, "yok"), (G4, "oku"), ("roberta-large", "yok")]:
    oz = [json.load(open(f))["test"] for f in sorted(glob.glob(os.path.join(SONUC, m, k, "wcb_*", "ozet.json")))]
    cv = oof(m, k, KATLAR)
    if oz and cv is not None:
        yaz(f"- {m} {k}: WCB bölünmeleri ağırlıklı F1 {np.mean([o['weighted_f1'] for o in oz]):.3f} ± "
            f"{np.std([o['weighted_f1'] for o in oz]):.3f}, macro-F1 {np.mean([o['macro_f1'] for o in oz]):.3f} (n={len(oz)}); "
            f"gruplu CV macro-F1 {macro_f1_ci(cv)[0]:.3f}")

# ---------- 5. Zero-shot ----------
yaz("\n## 5. Zero-shot (eğitimsiz, 1.000 cümlenin tümü)\n")
yaz("| Model | Koşul | macro-F1 [95% GA] | 3-sınıf | R2 | R3 |")
yaz("|---|---|---|---|---|---|")
Z = {}
for m in ["gemma-3-4b-it", "gemma-3-12b-it", "qwen3-14b"]:
    for k in KOSULLAR:
        t = oku_tahmin(m, k, "rejim_zs", rol=None)
        if t is None:
            continue
        Z[(m, k)] = t
        yaz(f"| {m} | {k} | {bicim(*macro_f1_ci(t))} | {macro_f1_ci(t, 3)[0]:.3f} | "
            f"{macro_f1_ci(t[t.rejim == 'R2'])[0]:.3f} | {macro_f1_ci(t[t.rejim == 'R3'])[0]:.3f} |")

# ---------- 6. Stres ----------
if S is not None:
    yaz(f"\n## 6. Stres testleri (kat dışı test cümleleri, {len(STRES)} kat)\n")
    yaz("Karar değişimi: aynı adaptörün orijinal girdideki tahmininden farklı tahmin oranı. "
        "Yöne kayma: orijinal tahmini o yönde olmayan cümlelerin kaçının o yöne döndüğü.\n")
    yaz("| Adaptör | Test | macro-F1 | Δ macro-F1 | karar değişimi [95% GA] | yöne kayma | ort. Δp(yön) |")
    yaz("|---|---|---|---|---|---|---|")
    for adaptor in KOSULLAR:
        o = S[(S.adaptor == adaptor) & (S.test == "orijinal")].set_index("wcb_id")
        if not len(o):
            continue
        f_o = macro_f1_ci(o.reset_index())[0]
        for test in S[S.adaptor == adaptor].test.unique():
            x = S[(S.adaptor == adaptor) & (S.test == test)].set_index("wcb_id").loc[o.index]
            f_x = macro_f1_ci(x.reset_index())[0]
            deg = (o.tahmin.values != x.tahmin.values).astype(float)
            _, ci, _ = oran_fark_testi(deg, np.zeros_like(deg), o.toplanti.values)
            kayma = dp = ""
            if test.startswith("yonlu_"):
                y = test.split("_")[1]
                m = o.tahmin.values != y
                kayma = f"{np.mean(x.tahmin.values[m] == y):.3f}"
                dp = f"{np.mean(x[f'p_{y}'].values - o[f'p_{y}'].values):+.3f}"
            yaz(f"| {adaptor} | {test} | {f_x:.3f} | {f_x - f_o:+.3f} | {deg.mean():.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {kayma} | {dp} |")


# ---------- 7. P0–P4 ----------
def ece(p, y, kutu=10):
    g = p.max(1); dogru = (p.argmax(1) == y)
    k = np.minimum((g * kutu).astype(int), kutu - 1)
    return sum(abs(dogru[k == i].mean() - g[k == i].mean()) * np.mean(k == i) for i in range(kutu) if np.any(k == i))


def mf1(y, p):
    from sklearn.metrics import f1_score
    return f1_score(y, p, labels=range(4), average="macro", zero_division=0)


if "yok" in T:
    yaz("\n## 7. Keşif: küçük model emin değilken ne yapmalı? (P0–P4)\n")
    etk = {e: i for i, e in enumerate(ETIKETLER)}
    buyuk = None
    if tamam_katlar("gemma-3-12b-it", ["yok"]) == KATLAR:
        buyuk = ("12B QLoRA-Yok", lambda k, rol: oku_tahmin("gemma-3-12b-it", "yok", k, rol))
    elif ("gemma-3-12b-it", "yok") in Z:
        z = Z[("gemma-3-12b-it", "yok")].set_index("wcb_id")
        buyuk = ("12B zero-shot-Yok", lambda k, rol: oku_tahmin(G4, "yok", k, rol)[["wcb_id"]].join(z, on="wcb_id"))
    secenek = [("P1 → Oku", lambda k, rol: oku_tahmin(G4, "oku", k, rol)),
               ("P1 → Getir", lambda k, rol: oku_tahmin(G4, "getir", k, rol))]
    if buyuk:
        secenek.append((f"P2 → {buyuk[0]}", buyuk[1]))
    yaz("Eşik (4B-Yok'un en yüksek olasılığı) her katta doğrulama cümlelerinde seçilir, test cümlelerine uygulanır.\n")
    yaz("| Politika | macro-F1 | yönlendirilen oran | ECE |")
    yaz("|---|---|---|---|")
    p0 = T["yok"]
    yaz(f"| P0: hepsi 4B-Yok | {mf1(p0.durus.map(etk), p0[P_SUT].values.argmax(1)):.3f} | 0 | "
        f"{ece(p0[P_SUT].values, p0.durus.map(etk).values):.3f} |")
    for ad, kaynak in secenek:
        tum_y, tum_p, oran = [], [], []
        try:
            for k in katlar:
                kucuk = {rol: oku_tahmin(G4, "yok", k, rol).set_index("wcb_id") for rol in ["dogrulama", "test"]}
                diger = {rol: kaynak(k, rol).set_index("wcb_id").loc[kucuk[rol].index] for rol in ["dogrulama", "test"]}
                def uygula(rol, tau):
                    g = kucuk[rol][P_SUT].values
                    sec = g.max(1) < tau
                    return np.where(sec, diger[rol][P_SUT].values.argmax(1), g.argmax(1)), sec
                yv = kucuk["dogrulama"].durus.map(etk).values
                tau = max(np.linspace(0.3, 1.0, 36), key=lambda t: mf1(yv, uygula("dogrulama", t)[0]))
                pt, sec = uygula("test", tau)
                tum_y += list(kucuk["test"].durus.map(etk)); tum_p += list(pt); oran += list(sec)
            yaz(f"| {ad} | {mf1(np.array(tum_y), np.array(tum_p)):.3f} | {np.mean(oran):.3f} | |")
        except Exception as e:  # kaynak eksikse
            yaz(f"| {ad} | eksik ({type(e).__name__}) | | |")
    if buyuk:
        z = pd.concat([buyuk[1](k, "test") for k in katlar]).set_index("wcb_id").loc[p0.wcb_id]
        yv = p0.durus.map(etk).values
        yaz(f"| P3: hepsi {buyuk[0]} | {mf1(yv, z[P_SUT].values.argmax(1)):.3f} | 1 | {ece(z[P_SUT].values, yv):.3f} |")
        ort = (p0[P_SUT].values + z[P_SUT].values) / 2
        yaz(f"| P4: 4B + 12B ortalama | {mf1(yv, ort.argmax(1)):.3f} | 1 | {ece(ort, yv):.3f} |")
        hata = p0[P_SUT].values.argmax(1) != yv
        anlasmazlik = p0[P_SUT].values.argmax(1) != z[P_SUT].values.argmax(1)
        yaz(f"\n4B hatasını öngörme (AUROC): 4B-12B anlaşmazlığı {roc_auc_score(hata, anlasmazlik):.3f}; "
            f"4B güvensizliği (1 − maks olasılık) {roc_auc_score(hata, 1 - p0[P_SUT].values.max(1)):.3f}")

open(os.path.join(SONUC, "SONUCLAR.md"), "w").write("\n".join(cikti) + "\n")
