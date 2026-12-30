"""İnsan etiketleme dosyalarını üretir (plan 4.5, RQ4). Model sonuçlarından bağımsız: yalnızca etiket ve rejime göre tabakalı.

Çıktılar (deneyler/insan/):
  etiketleme_tur1_etiketci{1,2}.xlsx  : A (100, bağlamsız) + B (100, bağlamlı)
  etiketleme_tur2_etiketci{1,2}.xlsx  : A'nın 100 cümlesi bu kez bağlamlı, yeni sırayla ve yeni kodlarla (en az 1 hafta sonra)
  etiketleme_tur1_etiketci{3,4}.xlsx  : çapraz çift: D = B'nin cümleleri bağlamsız, E = A'nın cümleleri bağlamlı
  gizli/anahtar.csv                   : kod -> wcb_id, grup, tur, WCB etiketi (etiketçiler AÇMAZ)
"""
import os

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from ortak import KOK, yukle_veri

CIKTI = os.path.join(KOK, "deneyler", "insan")
TOHUM = 2026
N = 200
ETIKETLER = ["hawkish", "dovish", "neutral", "irrelevant"]
YAZI = "Arial"


def ornekle(d, rng):
    """Etiket x rejim tabakalarından orantılı (en büyük kalan) 200 cümle; her tabaka sırayla A/B'ye bölünür."""
    tab = d.groupby(["durus", "rejim"]).size()
    pay = tab / tab.sum() * N
    adet = np.floor(pay).astype(int)
    kalan = N - adet.sum()
    adet[(pay - adet).sort_values(ascending=False).index[:kalan]] += 1
    secilen = []
    for (e, r), k in adet.items():
        s = d[(d.durus == e) & (d.rejim == r)].sample(k, random_state=int(rng.integers(1 << 31)))
        s = s.assign(grup=["A" if i % 2 == 0 else "B" for i in range(k)])
        secilen.append(s)
    s = pd.concat(secilen)
    # tek sayılı tabakalardan dolayı A/B dengesizliğini gider
    while (s.grup == "A").sum() > N // 2:
        s.loc[s[s.grup == "A"].sample(1, random_state=int(rng.integers(1 << 31))).index, "grup"] = "B"
    while (s.grup == "B").sum() > N // 2:
        s.loc[s[s.grup == "B"].sample(1, random_state=int(rng.integers(1 << 31))).index, "grup"] = "A"
    return s


def bag(x, yer):
    return x if isinstance(x, str) and x.strip() else f"(toplantı metninin {yer} cümlesi; bağlam yok)"


def sayfa(wb, ad, satirlar, baglamli):
    ws = wb.create_sheet(ad)
    bas = ["kod"] + (["onceki_cumle"] if baglamli else []) + ["HEDEF_CUMLE"] + (["sonraki_cumle"] if baglamli else []) \
        + ["etiket", "not"]
    ws.append(bas)
    for r in satirlar:
        ws.append([r["kod"]] + ([bag(r["onceki"], "ilk")] if baglamli else []) + [r["cumle"]]
                  + ([bag(r["sonraki"], "son")] if baglamli else []) + [None, None])
    gri, sari = PatternFill("solid", fgColor="EEEEEE"), PatternFill("solid", fgColor="FFF2CC")
    gen = {"kod": 8, "onceki_cumle": 45, "HEDEF_CUMLE": 70 if baglamli else 100, "sonraki_cumle": 45, "etiket": 13, "not": 30}
    for j, h in enumerate(bas, 1):
        col = ws.cell(1, j).column_letter
        ws.column_dimensions[col].width = gen[h]
        ws.cell(1, j).font = Font(name=YAZI, bold=True)
        for i in range(2, len(satirlar) + 2):
            c = ws.cell(i, j)
            c.font = Font(name=YAZI, size=10, bold=(h == "HEDEF_CUMLE"), color="777777" if h.endswith("_cumle") and h != "HEDEF_CUMLE" else "000000")
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if h in ("etiket", "not"):
                c.fill = sari
            elif h != "HEDEF_CUMLE" and h != "kod":
                c.fill = gri
    son = len(satirlar) + 1
    e_col = ws.cell(1, bas.index("etiket") + 1).column_letter
    dv = DataValidation(type="list", formula1='"' + ",".join(ETIKETLER) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Geçersiz etiket",
                        error="Yalnızca: hawkish, dovish, neutral, irrelevant")
    ws.add_data_validation(dv)
    dv.add(f"{e_col}2:{e_col}{son}")
    ws.freeze_panes = "A2"
    return ws, e_col, son


def nasil(wb, tur, sayfalar):
    ws = wb.active
    ws.title = "OKU_BENI"
    satir = [
        [f"İnsan etiketleme — Tur {tur}"],
        ["Ayrıntılı kılavuz: KILAVUZ.pdf. Etiket tanımları: 'Rehber' sayfası."],
        [],
        ["Neyi dolduracaksınız?", "Yalnızca SARI hücreler: 'etiket' (açılır listeden) ve isterseniz 'not'."],
        ["Neyi etiketleyeceksiniz?", "Yalnızca KALIN yazılı HEDEF_CUMLE. Gri önceki/sonraki cümleler sadece anlamak içindir."],
        ["Sıra", " → ".join(s for s, _, _ in sayfalar) + " (sayfa sırasıyla)."],
        ["Kurallar", "Diğer etiketçiyle konuşmayın; WCB etiketlerine, model çıktılarına ve LLM'lere bakmayın."],
        [],
        ["Örnek (biçim için; gerçek veri değil)", "", ""],
        ["kod", "HEDEF_CUMLE", "etiket", "not"],
        ["X000", "annual inflation rose markedly, driven by energy and food prices.", "hawkish",
         "fiyat artışı -> sıkılaştırma baskısı"],
        [],
        ["İlerleme", "Doldurulan", "Toplam"],
    ]
    for s in satir:
        ws.append(s)
    for ad, e_col, son in sayfalar:
        ws.append([ad, f"=COUNTA('{ad}'!{e_col}2:{e_col}{son})", son - 1])
    ws.column_dimensions["A"].width = 34
    ws.column_dimensions["B"].width = 95
    ws.column_dimensions["C"].width = 12
    ws.column_dimensions["D"].width = 35
    for row in ws.iter_rows():
        for c in row:
            c.font = Font(name=YAZI, size=11, bold=(c.column == 1 or row[0].row in (1, 10, 13)))
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws["A1"].font = Font(name=YAZI, size=14, bold=True)


def rehber(wb):
    ws = wb.create_sheet("Rehber")
    ws.append(["WCB TCMB etiketleme rehberi (Shah vd. 2025, Ek H.18, Tablo 83; özet çeviri). Tam metin (İngilizce): "
               "WCB_TCMB_rehberi_s177-181.pdf"])
    ws.append([])
    ws.append(["Kategori", "dovish (güvercin)", "hawkish (şahin)", "neutral (tarafsız)"])
    for s in [
        ["Ekonomik durum", "Enflasyon düşüyor, işsizlik artıyor ya da büyüme zayıf",
         "Enflasyon artıyor, işsizlik düşük, büyüme güçlü", "Göstergeler istikrarlı"],
        ["Döviz kuru (TL)", "TL belirgin değer kaybediyor (ithalat maliyeti ve enflasyon baskısı artıyor)*",
         "TL değer kazanıyor (ithalat maliyetleri düşüyor, olası sıkılaştırma sinyali)", "Kur istikrarlı"],
        ["Enflasyon", "Enflasyon yavaşlıyor; faiz indirimine alan var", "Enflasyon yükseliyor; daha sıkı politika gerekiyor",
         "Enflasyon hedef aralığında"],
        ["Para arzı", "Düşük para arzı, M2'de artış, kredi talebi yüksek", "Yüksek para arzı, mal talebi artıyor, kredi talebi düşüyor",
         "-"],
        ["Kamu borcu", "Borç belirgin artıyor (parasal destek beklentisi)", "Borç azalıyor (mali disiplin, sıkı politikaya alan)",
         "Borç düzeyi istikrarlı"],
        ["Dış ticaret", "Dış ticaret açığı genişliyor", "Açık daralıyor ya da fazla veriliyor", "Denge büyük ölçüde değişmiyor"],
        ["Anahtar ifadeler", "Büyüme odaklı: 'accommodative', 'maximum employment', 'low inflation'",
         "Kısıtlayıcı: 'price stability' ve 'sustained growth' vurgusu", "Tarafsız: 'mixed', 'moderate', 'reaffirmed'"],
    ]:
        ws.append(s)
    ws.append([])
    ws.append(["irrelevant", "Cümle para politikasıyla ilgili değil (ör. kurumsal süreç, yöntem açıklaması)."])
    ws.append(["*Not", "Kur satırı WCB tablosundan olduğu gibi alındı; kendi ekonomik yorumunuz farklıysa yine de tabloyu "
               "uygulayın ve 'not' sütununa yazın."])
    ws.append(["Örnekler (WCB Ek H.18)", "'the unemployment rate declined by 0.4 points…' → hawkish; "
               "'the committee has therefore decided to keep the interest rates at current levels.' → neutral; "
               "'annual inflation remained flat in rents, but decreased in other subgroups.' → dovish; "
               "'economic activity is expected to recede in the third quarter.' → dovish"])
    for col, w in zip("ABCD", [22, 48, 48, 34]):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows():
        for c in row:
            c.font = Font(name=YAZI, size=10, bold=(c.column == 1 or c.row == 3))
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws["A1"].font = Font(name=YAZI, size=12, bold=True)


def kaydet(tur, sayfa_verisi, ad):
    wb = Workbook()
    bilgi = []
    for sad, satirlar, baglamli in sayfa_verisi:
        _, e_col, son = sayfa(wb, sad, satirlar, baglamli)
        bilgi.append((sad, e_col, son))
    nasil(wb, tur, bilgi)
    rehber(wb)
    wb.save(os.path.join(CIKTI, ad))


def main():
    rng = np.random.default_rng(TOHUM)
    d = yukle_veri()
    s = ornekle(d, rng)
    os.makedirs(os.path.join(CIKTI, "gizli"), exist_ok=True)
    A = s[s.grup == "A"].sample(frac=1, random_state=1).reset_index(drop=True)
    B = s[s.grup == "B"].sample(frac=1, random_state=2).reset_index(drop=True)
    A2 = A.sample(frac=1, random_state=3).reset_index(drop=True)
    A["kod"] = [f"A{i + 1:03d}" for i in range(len(A))]
    B["kod"] = [f"B{i + 1:03d}" for i in range(len(B))]
    A2["kod"] = [f"C{i + 1:03d}" for i in range(len(A2))]
    # çapraz çift (etiketçi 3-4): aynı 200 cümle, bağlam koşulu ters
    D = B.sample(frac=1, random_state=4).reset_index(drop=True)
    E = A.sample(frac=1, random_state=5).reset_index(drop=True)
    D["kod"] = [f"D{i + 1:03d}" for i in range(len(D))]
    E["kod"] = [f"E{i + 1:03d}" for i in range(len(E))]
    D["grup"], E["grup"] = "D", "E"
    anahtar = pd.concat([A.assign(tur=1, baglam="yok"), B.assign(tur=1, baglam="var"), A2.assign(tur=2, baglam="var"),
                         D.assign(tur=1, baglam="yok"), E.assign(tur=1, baglam="var")])
    anahtar[["kod", "wcb_id", "grup", "tur", "baglam", "durus", "rejim", "toplanti"]].rename(
        columns={"durus": "wcb_etiket"}).to_csv(os.path.join(CIKTI, "gizli", "anahtar.csv"), index=False)
    for k in [1, 2]:
        kaydet(1, [("A_baglamsiz", A.to_dict("records"), False), ("B_baglamli", B.to_dict("records"), True)],
               f"etiketleme_tur1_etiketci{k}.xlsx")
        kaydet(2, [("C_baglamli", A2.to_dict("records"), True)], f"etiketleme_tur2_etiketci{k}.xlsx")
    for k in [3, 4]:
        kaydet(1, [("D_baglamsiz", D.to_dict("records"), False), ("E_baglamli", E.to_dict("records"), True)],
               f"etiketleme_tur1_etiketci{k}.xlsx")
    print("Örneklem:", s.groupby(["grup", "durus"]).size().unstack(fill_value=0).to_string())
    print(s.groupby(["grup", "rejim"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
