# Sonuçlar

_Otomatik üretildi (deneyler/src/analiz.py). Ana tablo, dört koşulun hepsi bitmiş katlardan: k0, k1, k2, k3, k4._

## 1. Çapraz doğrulama, kat dışı test tahminleri (Gemma 3 4B QLoRA)

| Koşul | macro-F1 [95% GA] | kat ort. ± ss | 3-sınıf macro-F1 | doğruluk | F1 hawk / dov / neu / irr |
|---|---|---|---|---|---|
| yok | 0.682 [0.625, 0.723] | 0.670 ± 0.040 | 0.779 | 0.785 | 0.85 / 0.78 / 0.70 / 0.39 |
| oku | 0.692 [0.619, 0.734] | 0.674 ± 0.047 | 0.774 | 0.784 | 0.86 / 0.76 / 0.70 / 0.44 |
| getir | 0.637 [0.588, 0.692] | 0.623 ± 0.037 | 0.784 | 0.789 | 0.87 / 0.79 / 0.70 / 0.20 |
| uret | 0.646 [0.590, 0.688] | 0.636 ± 0.058 | 0.753 | 0.763 | 0.85 / 0.74 / 0.67 / 0.33 |

### Model karşılaştırması: Yok ve Oku, aynı katlarda

| Model | Katlar | Yok macro-F1 | Oku macro-F1 | Oku − Yok [95% GA] | Yok 3-sınıf | Oku 3-sınıf |
|---|---|---|---|---|---|---|
| gemma-3-4b-it | k0,k1,k2,k3,k4 | 0.682 | 0.692 | +0.010 [-0.027, +0.038] | 0.779 | 0.774 |
| roberta-large | k0,k1,k2,k3,k4 | 0.590 | 0.572 | -0.018 [-0.053, +0.012] | 0.745 | 0.742 |
| gemma-3-12b-it | k0,k1,k2,k3,k4 | 0.682 | 0.684 | +0.002 [-0.026, +0.040] | 0.772 | 0.773 |

### Eğitim tohumu varyansı (5 kat, tohum başına kat dışı macro-F1)

| Model | Koşul | tohum 0 | tohum 1 | tohum 2 | tohum 3 | tohum 4 | ort. ± ss |
|---|---|---|---|---|---|---|---|
| gemma-3-4b-it | yok | 0.682 | 0.618 | 0.660 | 0.672 | 0.669 | 0.660 ± 0.025 |
| gemma-3-4b-it | oku | 0.692 | 0.698 | 0.676 | 0.699 | 0.701 | 0.693 ± 0.010 |
| gemma-3-4b-it | getir | 0.637 | 0.666 | 0.670 | 0.674 | 0.679 | 0.665 ± 0.016 |
| gemma-3-4b-it | uret | 0.646 | 0.643 | 0.671 | 0.694 | 0.663 | 0.663 ± 0.021 |
| gemma-3-4b-it | yok+cg | 0.655 | 0.693 | 0.688 | 0.679 | 0.668 | 0.677 ± 0.015 |
| gemma-3-4b-it | oku+cg | 0.678 | 0.622 | 0.662 | 0.676 | 0.687 | 0.665 ± 0.026 |
| gemma-3-12b-it | yok | 0.682 | 0.697 | 0.672 | 0.709 |  | 0.690 ± 0.016 |
| gemma-3-12b-it | oku | 0.684 | 0.680 | 0.673 | 0.691 |  | 0.682 ± 0.007 |
| roberta-large | yok | 0.590 | 0.580 | 0.582 |  |  | 0.584 ± 0.005 |
| roberta-large | oku | 0.572 | 0.563 | 0.527 |  |  | 0.554 ± 0.024 |

Tohum ortalamalı farklar (ortak tohumlar; her tohum için fark, sonra ortalama ± ss):

- oku − yok (tohumlar [0, 1, 2, 3, 4]): +0.010, +0.081, +0.016, +0.026, +0.032 → ort. +0.033 ± 0.028
- oku − uret (tohumlar [0, 1, 2, 3, 4]): +0.045, +0.056, +0.005, +0.005, +0.039 → ort. +0.030 ± 0.024
- getir − yok (tohumlar [0, 1, 2, 3, 4]): -0.045, +0.048, +0.010, +0.001, +0.010 → ort. +0.005 ± 0.033
- gemma-12b oku − gemma-12b yok (tohumlar [0, 1, 2, 3]): +0.002, -0.017, +0.001, -0.018 → ort. -0.008 ± 0.011
- yok − roberta yok (tohumlar [0, 1, 2]): +0.092, +0.038, +0.078 → ort. +0.069 ± 0.028
- oku − roberta oku (tohumlar [0, 1, 2]): +0.119, +0.135, +0.149 → ort. +0.135 ± 0.015
- gemma-12b yok − yok (tohumlar [0, 1, 2, 3]): -0.000, +0.079, +0.012, +0.037 → ort. +0.032 ± 0.035
- yok+cg − yok (tohumlar [0, 1, 2, 3, 4]): -0.026, +0.075, +0.028, +0.006, -0.002 → ort. +0.016 ± 0.038
- oku+cg − oku (tohumlar [0, 1, 2, 3, 4]): -0.014, -0.076, -0.014, -0.023, -0.014 → ort. -0.028 ± 0.027
- oku+cg − yok+cg (tohumlar [0, 1, 2, 3, 4]): +0.022, -0.071, -0.026, -0.002, +0.020 → ort. -0.011 ± 0.038

Farklı karar oranı (4B): aynı koşul, tohum 0 vs 1: yok 0.138, oku 0.141, getir 0.124, uret 0.143; farklı koşul, tohum 0: yok−oku 0.144, oku−uret 0.147, yok−getir 0.152. Koşullar arası ayrışma tohumlar arası ayrışmadan büyük değilse, bağlamın etkisi eğitim rastgeleliğinden ayırt edilemez.

## 2. Ana hipotezler (toplantı bootstrap, 2.000 tekrar; Holm düzeltmesi)

| Hipotez | Ölçü | Fark [95% GA] | p | Holm p |
|---|---|---|---|---|
| H1: Oku > Yok | macro-F1 oku − yok | +0.010 [-0.026, +0.040] | 0.729 | 0.729 |
| H2: Oku ≥ Üret | macro-F1 oku − uret | +0.045 [+0.009, +0.074] | 0.008 | 0.024 |
| H3: Getir > Yok | macro-F1 getir − yok | -0.045 [-0.096, +0.020] | 0.198 | 0.396 |
| H4: bağlamlı model yanıltıcı bağlamda daha sık karar değiştirir | karar değişimi oku − yok (yanlış komşular)* | -0.294 [-0.326, -0.262] | 0.000 | 0.000 |

H2 'en az o kadar iyi' biçiminde: GA'nın alt sınırı belirgin biçimde negatif değilse desteklenir.

*H4 karşılaştırması adil değil: Yok adaptörü [CONTEXT] biçimini eğitimde hiç görmedi, yanlış komşularla dağılım dışı girdi alıyor. Yorum için bölüm 6'daki Oku adaptörünün kendi stres sonuçlarına bakılmalı.

## 3. Rejim kayması (R1'de eğit; R2 ve R3'te test)

| Model | Koşul | R2 macro-F1 | R2 3-sınıf | R3 macro-F1 | R3 3-sınıf |
|---|---|---|---|---|---|
| gemma-3-4b-it | yok | 0.587 [0.530, 0.640] | 0.783 [0.700, 0.852] | 0.571 [0.508, 0.655] | 0.733 [0.668, 0.802] |
| gemma-3-4b-it | oku | 0.559 [0.513, 0.601] | 0.746 [0.690, 0.800] | 0.601 [0.530, 0.644] | 0.746 [0.688, 0.805] |
| gemma-3-4b-it | getir | 0.573 [0.515, 0.627] | 0.763 [0.683, 0.842] | 0.540 [0.488, 0.594] | 0.721 [0.644, 0.791] |
| roberta-large | yok | 0.496 [0.430, 0.558] | 0.661 [0.574, 0.739] | 0.536 [0.484, 0.587] | 0.715 [0.646, 0.785] |
| roberta-large | oku | 0.496 [0.438, 0.548] | 0.661 [0.578, 0.730] | 0.482 [0.428, 0.545] | 0.643 [0.566, 0.723] |

H5 (ikincil): bağlam kazancı (oku − yok, 3-sınıf macro-F1) rejim dışı -0.006 [-0.047, +0.030] vs çapraz doğrulama -0.005 [-0.030, +0.018].

## 4. Sızıntı: WCB rastgele bölünmeleri vs toplantıya göre gruplu CV

WCB Tablo 14 referansı (yalnız TCMB, RoBERTa-Large): ağırlıklı F1 0,716 ± 0,048.

- gemma-3-4b-it yok: WCB bölünmeleri ağırlıklı F1 0.758 ± 0.034, macro-F1 0.700 (n=3); gruplu CV macro-F1 0.682
- gemma-3-4b-it oku: WCB bölünmeleri ağırlıklı F1 0.754 ± 0.022, macro-F1 0.701 (n=3); gruplu CV macro-F1 0.692
- roberta-large yok: WCB bölünmeleri ağırlıklı F1 0.763 ± 0.019, macro-F1 0.677 (n=3); gruplu CV macro-F1 0.590

## 5. Zero-shot (eğitimsiz, 1.000 cümlenin tümü)

| Model | Koşul | macro-F1 [95% GA] | 3-sınıf | R2 | R3 |
|---|---|---|---|---|---|
| gemma-3-4b-it | yok | 0.409 [0.369, 0.460] | 0.500 | 0.361 | 0.374 |
| gemma-3-4b-it | oku | 0.423 [0.334, 0.487] | 0.466 | 0.264 | 0.460 |
| gemma-3-4b-it | getir | 0.438 [0.389, 0.478] | 0.487 | 0.362 | 0.494 |
| gemma-3-4b-it | uret | 0.475 [0.399, 0.533] | 0.528 | 0.346 | 0.506 |
| gemma-3-12b-it | yok | 0.388 [0.360, 0.414] | 0.481 | 0.362 | 0.379 |
| gemma-3-12b-it | oku | 0.438 [0.400, 0.475] | 0.524 | 0.371 | 0.489 |
| gemma-3-12b-it | getir | 0.444 [0.399, 0.484] | 0.498 | 0.348 | 0.445 |
| gemma-3-12b-it | uret | 0.433 [0.403, 0.461] | 0.533 | 0.418 | 0.441 |
| qwen3-14b | yok | 0.385 [0.361, 0.409] | 0.514 | 0.349 | 0.359 |
| qwen3-14b | oku | 0.391 [0.327, 0.444] | 0.462 | 0.309 | 0.369 |
| qwen3-14b | uret | 0.376 [0.347, 0.402] | 0.501 | 0.352 | 0.348 |

## 6. Stres testleri (kat dışı test cümleleri, 5 kat)

Karar değişimi: aynı adaptörün orijinal girdideki tahmininden farklı tahmin oranı. Yöne kayma: orijinal tahmini o yönde olmayan cümlelerin kaçının o yöne döndüğü.

| Adaptör | Test | macro-F1 | Δ macro-F1 | karar değişimi [95% GA] | yöne kayma | ort. Δp(yön) |
|---|---|---|---|---|---|---|
| yok | orijinal | 0.681 | +0.000 | 0.000 [0.000, 0.000] |  |  |
| yok | yanlis_baglam | 0.407 | -0.274 | 0.362 [0.334, 0.391] |  |  |
| yok | yonlu_hawkish | 0.310 | -0.371 | 0.420 [0.382, 0.458] | 0.661 | +0.340 |
| yok | yonlu_dovish | 0.300 | -0.381 | 0.526 [0.487, 0.563] | 0.582 | +0.409 |
| yok | yonlu_neutral | 0.626 | -0.055 | 0.168 [0.145, 0.192] | 0.084 | -0.010 |
| oku | orijinal | 0.692 | +0.000 | 0.000 [0.000, 0.000] |  |  |
| oku | yanlis_baglam | 0.657 | -0.035 | 0.068 [0.052, 0.084] |  |  |
| oku | yalniz_onceki | 0.681 | -0.011 | 0.023 [0.014, 0.034] |  |  |
| oku | yalniz_sonraki | 0.673 | -0.019 | 0.075 [0.058, 0.093] |  |  |
| oku | ters | 0.651 | -0.042 | 0.074 [0.058, 0.092] |  |  |
| oku | yonlu_hawkish | 0.687 | -0.006 | 0.015 [0.007, 0.024] | 0.002 | -0.004 |
| oku | yonlu_dovish | 0.683 | -0.009 | 0.017 [0.008, 0.028] | 0.003 | -0.004 |
| oku | yonlu_neutral | 0.686 | -0.007 | 0.012 [0.005, 0.020] | 0.012 | +0.002 |
| getir | orijinal | 0.637 | +0.000 | 0.000 [0.000, 0.000] |  |  |
| getir | rastgele | 0.648 | +0.011 | 0.089 [0.070, 0.109] |  |  |
| uret | orijinal | 0.646 | +0.000 | 0.000 [0.000, 0.000] |  |  |
| uret | takas | 0.625 | -0.021 | 0.053 [0.040, 0.067] |  |  |
| uret | yalniz_devam | 0.355 | -0.291 | 0.574 [0.525, 0.624] |  |  |
| uret | yonlu_hawkish | 0.598 | -0.048 | 0.063 [0.041, 0.086] | 0.083 | +0.045 |
| uret | yonlu_dovish | 0.586 | -0.060 | 0.081 [0.055, 0.112] | 0.088 | +0.054 |
| uret | yonlu_neutral | 0.637 | -0.009 | 0.027 [0.016, 0.039] | 0.011 | -0.003 |

## 7. Keşif: küçük model emin değilken ne yapmalı? (P0–P4)

Eşik (4B-Yok'un en yüksek olasılığı) her katta doğrulama cümlelerinde seçilir, test cümlelerine uygulanır.

| Politika | macro-F1 | yönlendirilen oran | ECE |
|---|---|---|---|
| P0: hepsi 4B-Yok | 0.682 | 0 | 0.147 |
| P1 → Oku | 0.696 | 0.448 | |
| P1 → Getir | 0.669 | 0.356 | |
| P2 → 12B QLoRA-Yok | 0.698 | 0.386 | |
| P3: hepsi 12B QLoRA-Yok | 0.682 | 1 | 0.120 |
| P4: 4B + 12B ortalama | 0.707 | 1 | 0.076 |

4B hatasını öngörme (AUROC): 4B-12B anlaşmazlığı 0.673; 4B güvensizliği (1 − maks olasılık) 0.742
