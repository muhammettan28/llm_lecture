"""İş paketi 1a: etiketli cümleleri toplantılara eşle, ham metni cümlelere böl, bağlamı çıkar.

Çıktılar (deneyler/veri/):
  korpus.parquet   : ham metindeki tüm cümleler (toplantı, sıra, toplantı tarihi, rejim)
  cumleler.parquet : 1.000 etiketli cümle + toplantı, rejim, korpustaki konum, önceki/sonraki cümleler,
                     WCB bölünmelerindeki yerleri (seed_5768 vb.)
Çalıştırma: python deneyler/src/veri_hazirla.py
"""
import glob
import os
import re
from datetime import date, timedelta

import pandas as pd

KOK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HAM = os.path.join(KOK, "wcb_tcmb", "ham_toplanti_metinleri")
ETIKET = os.path.join(KOK, "wcb_tcmb", "etiketli")
CIKTI = os.environ.get("CBRT_DATA_DIR", os.path.join(KOK, "deneyler", "veri"))

AYLAR = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october november december".split())}

# Rejim sınırları (toplantı tarihine göre; TCMB faiz kararlarıyla teyit edilecek)
R2_BASI = date(2021, 9, 1)
R3_BASI = date(2023, 6, 1)


def rejim(t):
    return "R1" if t < R2_BASI else ("R2" if t < R3_BASI else "R3")


def norm(s):
    """Eşleştirme için: küçük harf, NBSP/boşlukları tekle."""
    s = s.replace(" ", " ").lower()
    return re.sub(r"\s+", " ", s).strip()


def yayin_tarihi(dosya):
    # ör. 2015_24_March_2015.txt -> 24 March 2015
    m = re.match(r"\d{4}_(\d{1,2})_([A-Za-z]+)_(\d{4})", os.path.basename(dosya))
    return date(int(m.group(3)), AYLAR[m.group(2).lower()], int(m.group(1)))


def toplanti_tarihi(metin, dosya):
    bas = metin[:600].replace(" ", " ")
    m = re.search(r"Meeting Date:\s*([0-9]{1,2})\s*([A-Za-z]+)\s*,?\s*([0-9]{4})", bas)
    if m and m.group(2).lower() in AYLAR:
        return date(int(m.group(3)), AYLAR[m.group(2).lower()], int(m.group(1))), "metin"
    m = re.search(r"Meeting Date:\s*([A-Za-z]+)\s+([0-9]{1,2}),?\s*([0-9]{4})", bas)
    if m and m.group(1).lower() in AYLAR:
        return date(int(m.group(3)), AYLAR[m.group(1).lower()], int(m.group(2))), "metin"
    # Tarih satırı yoksa: özet toplantıdan yaklaşık bir hafta sonra yayımlanır
    return yayin_tarihi(dosya) - timedelta(days=7), "yayin-7"


KISALTMA = re.compile(r"(?:\b(?:[A-Z]\.){2,}|\b(?:e\.g|i\.e|etc|vs|no|No|Mr|Ms|Dr|approx|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.)$")


def cumlelere_bol(paragraf):
    """Basit kural tabanlı bölücü: . ! ? sonrası boşluk + büyük harf/rakam/tırnak."""
    parcalar, bas = [], 0
    for m in re.finditer(r"[.!?][\"')\]]?\s+(?=[A-Z0-9\"'(])", paragraf):
        aday = paragraf[bas:m.end()].strip()
        if KISALTMA.search(aday):
            continue
        parcalar.append(aday)
        bas = m.end()
    son = paragraf[bas:].strip()
    if son:
        parcalar.append(son)
    return parcalar


def belge_cumleleri(metin):
    """Başlık satırlarını at, paragraf numaralarını sil, cümlelere böl."""
    out = []
    for satir in metin.replace(" ", " ").split("\n"):
        satir = satir.strip()
        if not satir:
            continue
        satir = re.sub(r"^\d{1,2}\.\s+", "", satir)  # "12. " paragraf numarası
        if not re.search(r"[.!?:;\"')]$", satir) or len(satir.split()) < 5:
            continue  # başlık, tarih, "No:2015-22" gibi satırlar
        if satir.lower().startswith("meeting date"):
            continue
        out.extend(cumlelere_bol(satir))
    return out


def esnek_desen(cumle):
    """Tarihleri silinmiş cümleler için: kelimeler arasında en fazla birkaç kelimelik boşluğa izin ver."""
    tokenler = cumle.split(" ")
    desen = re.escape(tokenler[0])
    for tok in tokenler[1:]:
        if re.match(r"^[.,;:]", tok):  # silinen tarih noktalamadan hemen önceydi: "on ." -> "on 5 may."
            desen += r"(?:\s+\S+?){0,4}?\s*" + re.escape(tok)
        else:
            desen += r"(?:\s+\S+){0,4}?\s+" + re.escape(tok)
    return re.compile(desen)


def main():
    os.makedirs(CIKTI, exist_ok=True)

    # --- Korpus ---
    satirlar = []
    for dosya in sorted(glob.glob(os.path.join(HAM, "*", "*.txt"))):
        metin = open(dosya, encoding="utf-8").read()
        tt, kaynak = toplanti_tarihi(metin, dosya)
        tid = os.path.splitext(os.path.basename(dosya))[0]
        for i, c in enumerate(belge_cumleleri(metin)):
            satirlar.append(dict(toplanti=tid, sira=i, cumle=c, cumle_norm=norm(c),
                                 toplanti_tarihi=tt, tarih_kaynagi=kaynak, rejim=rejim(tt)))
    korpus = pd.DataFrame(satirlar)
    print(f"Korpus: {korpus.toplanti.nunique()} toplantı, {len(korpus)} cümle "
          f"(WCB Tablo 7: 105 toplantı, 9.801 cümle); tarih kaynağı: "
          f"{korpus.drop_duplicates('toplanti').tarih_kaynagi.value_counts().to_dict()}")

    # --- Etiketli veri (3 seed aynı 1.000 cümle) ---
    parcalar = []
    for f in sorted(glob.glob(os.path.join(ETIKET, "*", "*.parquet"))):
        parcalar.append(pd.read_parquet(f).assign(seed=f.split(os.sep)[-2], bolum=os.path.basename(f)[:-8]))
    hepsi = pd.concat(parcalar, ignore_index=True).rename(columns={"__index_level_0__": "wcb_id"})
    tutarli = hepsi.groupby("wcb_id")[["sentences", "stance_label"]].nunique().max().max() == 1
    assert tutarli, "Seed'ler arasında cümle/etiket farkı var"
    et = hepsi.drop_duplicates("wcb_id").drop(columns=["seed", "bolum"]).reset_index(drop=True)
    for s, g in hepsi.groupby("seed"):
        et = et.merge(g[["wcb_id", "bolum"]].rename(columns={"bolum": f"wcb_{s}"}), on="wcb_id")
    et = et.rename(columns={"sentences": "cumle", "stance_label": "durus",
                            "time_label": "zaman", "certain_label": "kesinlik", "year": "yil"})

    # --- Eşleştirme: önce birebir alt dizgi, sonra esnek desen; aday toplantılar aynı yıl ± 1 ---
    belgeler = {t: g.sort_values("sira") for t, g in korpus.groupby("toplanti")}
    belge_metin = {}
    for t, g in belgeler.items():
        konum, parcalar_ = [], []
        p = 0
        for s in g.cumle_norm:
            konum.append(p)
            parcalar_.append(s)
            p += len(s) + 1
        belge_metin[t] = (" ".join(parcalar_), konum)

    tarih = korpus.drop_duplicates("toplanti").set_index("toplanti").toplanti_tarihi.to_dict()

    def bul(cumle, yil):
        """Cümlenin geçtiği tüm toplantıları bul. Kalıp cümleler birden çok toplantıda birebir geçer;
        WCB hangi toplantıdan seçtiğini vermediği için kural: etiket yılındaki toplantılar arasında
        cümlenin İLK geçtiği toplantı (yılda yoksa ±1 yıl)."""
        c = norm(cumle)
        for yil_farki in (0, 1):
            adaylar = [t for t in belge_metin if abs(int(t[:4]) - yil) <= yil_farki]
            for tur in ("birebir", "esnek"):
                isabet = []
                for t in adaylar:
                    metin, _ = belge_metin[t]
                    if tur == "birebir":
                        i = metin.find(c)
                        if i >= 0:
                            isabet.append((t, i, i + len(c)))
                    else:
                        m = esnek_desen(c).search(metin)
                        if m:
                            isabet.append((t, m.start(), m.end()))
                if isabet:
                    isabet.sort(key=lambda x: tarih[x[0]])
                    return isabet[0], tur, len(isabet)
        return None, "yok", 0

    sonuc = []
    for r in et.itertuples():
        isabet, tur, n = bul(r.cumle, r.yil)
        if isabet is None:
            sonuc.append(dict(toplanti=None, eslesme=tur, aday_toplanti=0, ilk_sira=-1, son_sira=-1))
            continue
        t, b, e = isabet
        _, konum = belge_metin[t]
        ilk = max(i for i, k in enumerate(konum) if k <= b)
        son = max(i for i, k in enumerate(konum) if k < e)
        sonuc.append(dict(toplanti=t, eslesme=tur, aday_toplanti=n, ilk_sira=ilk, son_sira=son))
    et = pd.concat([et, pd.DataFrame(sonuc)], axis=1)
    print("Eşleşme:", et.eslesme.value_counts().to_dict())
    print(f"Birden çok toplantıda geçen (kalıp) cümle: {(et.aday_toplanti > 1).sum()}")
    eslesmeyen = et[et.toplanti.isna()]
    if len(eslesmeyen):
        print("Eşleşmeyenler:\n", eslesmeyen[["wcb_id", "yil", "cumle"]].to_string())

    # --- Bağlam: önceki/sonraki 2 cümle (aynı toplantıdan) ---
    def baglam(r, kayma):
        if pd.isna(r.toplanti):
            return ""
        g = belgeler[r.toplanti]
        j = r.ilk_sira + kayma if kayma < 0 else r.son_sira + kayma
        return g.cumle.iloc[j].lower() if 0 <= j < len(g) else ""

    for ad, k in (("onceki2", -2), ("onceki", -1), ("sonraki", 1), ("sonraki2", 2)):
        et[ad] = [baglam(r, k) for r in et.itertuples()]
    meta = korpus.drop_duplicates("toplanti").set_index("toplanti")[["toplanti_tarihi", "rejim"]]
    et = et.join(meta, on="toplanti")

    print(f"Etiketli: {len(et)} cümle, {et.toplanti.nunique()} toplantı; "
          f"önceki cümlesi boş: {(et.onceki == '').sum()}, sonraki cümlesi boş: {(et.sonraki == '').sum()}")
    print("Rejim × duruş:\n", pd.crosstab(et.rejim, et.durus, margins=True))

    korpus.to_parquet(os.path.join(CIKTI, "korpus.parquet"), index=False)
    et.to_parquet(os.path.join(CIKTI, "cumleler.parquet"), index=False)


if __name__ == "__main__":
    main()
