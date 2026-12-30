# LLM etiketleyiciler: ChatGPT ve Claude (web arayüzü)

_Otomatik üretildi (deneyler/src/llm_analiz.py). Aralıklar toplantı kümesi bootstrap'ı, 2.000 tekrar._

200 cümle (88 toplantı), her biri her LLM tarafından bir kez bağlamsız, bir kez bağlamlı etiketlendi (ayrı geçici sohbetler, aynı istem, insan etiketçilerle aynı dosyalar ve kılavuz). Model ve ayarlar: insan/llm/kayit.txt. Ince ayarlı modellerin tahminleri 5 katlı toplantı-gruplu CV'nin test katlarından (tohum 0).

## 1. WCB etiketiyle uyum ve bağlamın etkisi

| Etiketleyici | Bağlam | Doğruluk [95% GA] | Macro-F1 [95% GA] |
|---|---|---|---|
| ChatGPT | yok | 0.670 [0.598, 0.740] | 0.551 [0.429, 0.695] |
| ChatGPT | var | 0.665 [0.600, 0.728] | 0.541 [0.442, 0.628] |
| Claude | yok | 0.715 [0.650, 0.777] | 0.594 [0.487, 0.715] |
| Claude | var | 0.680 [0.617, 0.742] | 0.558 [0.452, 0.677] |

Bağlamlı − bağlamsız (aynı model, aynı cümleler):

| Etiketleyici | Δ doğruluk | Δ macro-F1 | Karar değişimi | yanlış→doğru | doğru→yanlış | Δ doğruluk A / B cümleleri |
|---|---|---|---|---|---|---|
| ChatGPT | -0.005 [-0.050, +0.038] | -0.010 [-0.068, +0.030] | 0.100 [0.059, 0.140] | 9 | 10 | +0.040 / -0.050 |
| Claude | -0.035 [-0.072, +0.000] | -0.036 [-0.071, -0.002] | 0.095 [0.059, 0.135] | 4 | 11 | -0.010 / -0.060 |

## 2. ChatGPT–Claude uyumu

| Bağlam | uyum [95% GA] | Cohen κ [95% GA] |
|---|---|---|
| yok | 0.865 [0.818, 0.910] | 0.786 [0.708, 0.855] |
| var | 0.855 [0.806, 0.903] | 0.772 [0.695, 0.844] |

κ, bağlamlı − bağlamsız: -0.015 [-0.095, +0.071]. Karşılaştırma: WCB'nin TCMB etiketçi çifti duruşta %54,2 uyum (Shah vd. 2025, Ek H.18).

İki LLM'in anlaştığı cümlelerde (yok, n=173) WCB uyumu: 0.728; anlaşmadıkları cümlelerde (n=27) GPT 0.296, Claude 0.630.

İki LLM'in anlaştığı cümlelerde (var, n=171) WCB uyumu: 0.713; anlaşmadıkları cümlelerde (n=29) GPT 0.379, Claude 0.483.

## 3. Aynı 200 cümlede ince ayarlı modellerle karşılaştırma

| Sistem | Bağlam | Doğruluk | Macro-F1 |
|---|---|---|---|
| ChatGPT (sıfır atış, kılavuzlu) | yok | 0.670 | 0.551 |
| ChatGPT (sıfır atış, kılavuzlu) | var | 0.665 | 0.541 |
| Claude (sıfır atış, kılavuzlu) | yok | 0.715 | 0.594 |
| Claude (sıfır atış, kılavuzlu) | var | 0.680 | 0.558 |
| gemma-3-4b-it (ince ayarlı) | yok | 0.710 | 0.585 |
| gemma-3-4b-it (ince ayarlı) | oku | 0.740 | 0.613 |
| gemma-3-12b-it (ince ayarlı) | yok | 0.710 | 0.622 |
| gemma-3-12b-it (ince ayarlı) | oku | 0.755 | 0.656 |
| roberta-large (ince ayarlı) | yok | 0.700 | 0.524 |
| roberta-large (ince ayarlı) | oku | 0.705 | 0.529 |

Bağlam kazancı (doğruluk), aynı 200 cümle: ince ayarlı model (oku − yok) ve sıfır atış LLM (bağlamlı − bağlamsız):

- gemma-3-4b-it: +0.030 [-0.017, +0.079]
- gemma-3-12b-it: +0.045 [-0.005, +0.100]
- roberta-large: +0.005 [-0.048, +0.062]
- Fark: Gemma 4B kazancı − ChatGPT kazancı: +0.035 [-0.031, +0.107]
- Fark: Gemma 4B kazancı − Claude kazancı: +0.065 [-0.005, +0.135]

Gemma 4B (yok) − ChatGPT (yok), doğruluk: +0.040 [-0.039, +0.120]

Gemma 4B (yok) − Claude (yok), doğruluk: -0.005 [-0.076, +0.065]

## 4. Etiket dağılımı

| Kaynak | hawkish | dovish | neutral | irrelevant |
|---|---|---|---|---|
| wcb_etiket | 91 | 52 | 51 | 6 |
| gpt_yok | 96 | 58 | 44 | 2 |
| gpt_var | 95 | 60 | 42 | 3 |
| claude_yok | 101 | 53 | 44 | 2 |
| claude_var | 99 | 57 | 42 | 2 |
