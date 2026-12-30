# İnsan etiketleme sonuçları (RQ4)

**UYARI (09.12): Bu etiketler bağımsız insan etiketi olarak kullanılamaz; ayrıntı deneyler/README.md, Günlük.**

_Otomatik üretildi (deneyler/src/insan_analiz.py). Aralıklar toplantı kümesi bootstrap'ı, 2.000 tekrar._

Etiketler etiketçilerden kâğıt, form ya da mesajla toplandı ve betikle Excel'e aktarıldı. Çift 1 (k1, k2): A bağlamsız, B bağlamlı; Tur 2'de C = A cümleleri bağlamlı. Çift 2 (k3, k4), çapraz: D = B cümleleri bağlamsız, E = A cümleleri bağlamlı.

| Küme | Cümleler | Bağlam | Tur | Etiketçiler | n |
|---|---|---|---|---|---|
| A | A | yok | 1 | k1, k2 | 100 |
| B | B | var | 1 | k1, k2 | 100 |

## 1. Etiketçiler arası uyum

WCB'nin kendi TCMB etiketçi çifti: duruşta %54,2 uyum (Shah vd. 2025, Ek H.18).

| Küme | Cümleler | Bağlam | Etiketçiler | uyum [95% GA] | Cohen κ [95% GA] |
|---|---|---|---|---|---|
| A | A | yok | k1, k2 | 0.830 [0.760, 0.901] | 0.735 [0.608, 0.842] |
| B | B | var | k1, k2 | 0.840 [0.768, 0.907] | 0.735 [0.610, 0.846] |

Bağlamın etiketçiler arası κ'ya etkisi (bağlamlı − bağlamsız):

- Çift 1, B − A (farklı cümleler): -0.000 [-0.169, +0.167]

## 2. WCB etiketiyle uyum

| Küme | Cümleler | Bağlam | k1 | k2 |
|---|---|---|---|---|
| A | A | yok | 0.700 (κ 0.53) | 0.690 (κ 0.53) |
| B | B | var | 0.650 (κ 0.46) | 0.670 (κ 0.48) |

Etiket dağılımı (Tur 1):

| Kaynak | hawkish | dovish | neutral | irrelevant |
|---|---|---|---|---|
| WCB (200 cümle) | 91 | 52 | 51 | 6 |
| k1 | 107 | 55 | 34 | 4 |
| k2 | 100 | 53 | 45 | 2 |

Not düşülen satırlarda WCB uyumu: k1 0.515 (n=101) / notsuz 0.838.

## 3. Modeller: WCB etiketine ve insan ortak kararına göre doğruluk

İnsan ortak kararı: bir kümede iki etiketçinin anlaştığı cümleler. Modeller WCB etiketleriyle eğitildi. Kümeler küçük ve irrelevant seyrek olduğu için macro-F1 yerine doğruluk verildi.

| Model | A (yok, n=83): WCB / insan | B (var, n=84): WCB / insan |
|---|---|---|
| gemma-3-4b-it yok | 0.747 / 0.723 | 0.738 / 0.750 |
| gemma-3-4b-it oku | 0.723 / 0.711 | 0.833 / 0.738 |
| gemma-3-12b-it yok | 0.747 / 0.699 | 0.750 / 0.810 |
| gemma-3-12b-it oku | 0.795 / 0.735 | 0.821 / 0.786 |
| roberta-large yok | 0.723 / 0.651 | 0.774 / 0.762 |
| roberta-large oku | 0.747 / 0.651 | 0.762 / 0.714 |
