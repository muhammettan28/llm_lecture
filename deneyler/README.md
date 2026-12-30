# Deneyler

Plan: [../CALISMA_PLANI_v2.md](../CALISMA_PLANI_v2.md). Ortam: conda `tcmb` (Python 3.12, torch 2.14 + CUDA 13, transformers 5.18, peft 0.21, bitsandbytes 0.50). GPU: RTX 5060 Ti 16 GB.

## Tek cümle için inference

Proje kökünden, mevcut `tcmb` ortamında:

```bash
conda activate tcmb
python deneyler/src/inference.py --cumle "Inflation expectations have increased."
```

Varsayılan adaptör `sonuclar/gemma-3-4b-it/yok/k0/adaptor/`. Temel model ve LoRA adaptörü
birlikte 4-bit CUDA üzerinde yüklenir. Eğitimde kullanılan İngilizce talimat ve sohbet şablonu
korunur; dört etiketin dizi olasılıklarından duruş seçilir. Çıktı JSON'dur: `tahmin` ve
`olasiliklar` (`hawkish`, `dovish`, `neutral`, `irrelevant`). Olasılıklar bu dört seçenek
arasında normalize edilir; kalibre edilmiş güven ölçüsü değildir. Girdi İngilizce olmalıdır;
eğitim verisi TCMB özetlerinin İngilizce sürümüdür.

Belleği azaltmak için 4-bit dışındaki temel model ağırlıkları bfloat16 olarak kalır,
adaptörün otomatik float32 dönüşümü ve KV önbelleği kapalıdır. Eğitim hazırlığı çalıştırılmaz.
Bu nedenle eğitim sonundaki float32 değerlendirmesine göre küçük sayısal farklar olabilir.

Gerçek komşu cümleleri de kullanmak için Oku adaptörünü seçin:

```bash
python deneyler/src/inference.py --kosul oku \
  --onceki "Inflation remains above the target." \
  --cumle "The tight monetary policy stance will be maintained." \
  --sonraki "The Committee will closely monitor inflation expectations."
```

Başka kat, tohum, çok görevli veya 12B adaptörü için `--adaptor` ile klasörü verin:

```bash
python deneyler/src/inference.py \
  --adaptor deneyler/sonuclar/gemma-3-12b-it/yok/k0/adaptor \
  --cumle "Inflation expectations have increased."
```

Eğitim koşulu ve temel model adaptörün kayıtlarından okunur. Çok görevli adaptörlerde de
bu komut yalnızca duruşu sınıflandırır. Getir ve Üret adaptörleri sırasıyla `--gecmis` ve
`--devam` ister; bu metinleri betik otomatik getirmez veya üretmez. `--istem-goster`
model yüklemeden kullanıcı istemini gösterir. Model ve tokenizer önbellekte değilse ilk
yüklemede Hugging Face erişimi gerekir.

Mevcut adaptörler deneylerdeki eğitim bölümleriyle eğitilmiştir; tüm veriyle yeniden
eğitilmiş bir son model değildir. `k0` kullanım örneği için sabit bir varsayılandır.

## Test kümesi üzerinde tek tek değerlendirme

```bash
conda activate tcmb
python deneyler/src/degerlendir.py
```

Varsayılan 4B/Yok/k0 adaptörünün mevcut `rol_k0 == test` bölünmesindeki 200 cümle
kullanılır; yeni rastgele bölünme yapılmaz. Model bir kez yüklenir, cümleler tek tek
sınıflandırılır. Her cümlenin gerçek etiketi, tahmini ve doğru/yanlış durumu terminalde
gösterilir. Sonunda accuracy, dört sınıflı macro-F1, weighted-F1 ve sınıf bazında
precision/recall/F1 yazdırılır. Gerçek etiketler model girdisine eklenmez.

Çıktılar `deneyler/degerlendirme/gemma-3-4b-it/yok/k0/` altında:

- `test.csv`: veri setimizden ayrılmış test satırları ve gerçek etiketler.
- `test_bilgisi.json`: adaptör, bölünme, sınıf dağılımı ve test kimlikleri.
- `tahminler.csv`: her cümlenin tahmini ve dört sınıfın olasılığı; her cümleden sonra kaydedilir.
- `metrikler.json`: tamamlanan koşunun accuracy ve F1 skorları, sınıf bazında raporu.
- `karisiklik_matrisi.csv`: satırlar gerçek, sütunlar tahmin edilen sınıflar.

Yalnızca test dosyasını hazırlamak için `--hazirla`; farklı çıktı klasörü için `--cikti`
kullanın. Aynı klasördeki çıktı dosyalarının üzerine yazılır. Başka adaptör için:

```bash
python deneyler/src/degerlendir.py \
  --adaptor deneyler/sonuclar/gemma-3-4b-it/oku/k1/adaptor
```

Test bölünmesi, koşul ve çok görevli istem ayarı adaptörün `ozet.json` kaydından okunur.
Oku/Getir/Üret bağlamları veri setinden eğitimdeki biçimiyle alınır.
GPU belleği başka modelle doluysa önce o modeli bellekten çıkarın.

## Sıra

| Adım | Betik | Çıktı |
|---|---|---|
| 1. Eşleştirme, cümle bölme, bağlam | `src/veri_hazirla.py` | `veri/korpus.parquet`, `veri/cumleler.parquet` |
| 2. Bölünmeler (5 katlı gruplu CV, rejim) ve sızıntı ölçümü | `src/bolunme.py` | `veri/cumleler.parquet` (rol_* sütunları) |
| 3. Zamanla kısıtlı getirme + rastgele getirme | `src/getir.py` | `veri/getir.parquet` |
| 4. Devam üretimi (Qwen3-8B, 4-bit, greedy) | `src/uret.py --mod devam` / `--mod yonlu` | `veri/uretim_*.parquet` |
| 5. Ezber kontrolü | `src/ezber.py` | `veri/ezber_qwen3-8b.parquet` |
| 6. Çekirdek eğitimler + zero-shot | `kuyruk.sh` → `src/egit_qlora.py`, `src/egit_roberta.py` | `sonuclar/<model>/<koşul>/<ayar>/` |
| 7. Stres testleri (eğitilmiş CV adaptörleri) | `sonra.sh` → `src/stres.py` | `sonuclar/gemma-3-4b-it/stres/k*.parquet` |
| 8. Analiz: tablolar, bootstrap + Holm, P0–P4 | `src/analiz.py` (CPU, eldeki sonuçlarla her an çalışır) | `sonuclar/SONUCLAR.md` |
| 9. Eğitim tohumu varyansı, 5 kat: 4B Yok/Oku tohum 0–4, Getir/Üret tohum 0–2; RoBERTa Yok/Oku tohum 0–2; 12B Yok/Oku tohum 0–1 | `tohum.sh` (`TOHUM`, `KOSULLAR`), `tohum_kuyruk.sh`, `devam.sh` | `sonuclar/gemma-3-4b-it/<koşul>/k*_tohum<T>/` |
| 10. Model büyüklüğü: Gemma 3 12B QLoRA, Yok/Oku, 5 kat | `sonra.sh` (`KATLAR="1 2 3 4"`) | `sonuclar/gemma-3-12b-it/` |
| 11. İnsan etiketleme analizi (RQ4) | `src/insan_analiz.py` | `sonuclar/INSAN.md` |
| 12. LLM etiketleyiciler (ChatGPT, Claude) | `src/llm_analiz.py` | `sonuclar/LLM_ETIKET.md` |
| 13. Çok görevli adaptör (duruş; zamansallık; kesinlik tek cevapta), 4B Yok/Oku, 5 kat × tohum 0–4 | `sonraki.sh`, `sonraki2.sh` → `src/egit_qlora.py --cok-gorev` | `sonuclar/gemma-3-4b-it/<koşul>/k*_cokgorev*/` |

Kuyruk betikleri biten deneyleri (`ozet.json` varsa) atlar; yarıda kalırsa aynı komutla kaldığı yerden sürer. Loglar `deneyler/loglar/` altında: `kuyruk.log`, `sonra.log`, `tohum.log`, `sonra2.log`.

## Uygulama kararları

- **Kalıp cümleler:** 102 etiketli cümle (%10,2) 2–11 toplantıda birebir geçiyor. WCB hangi toplantıdan seçtiğini vermediği için cümle, etiket yılındaki toplantılar arasında ilk geçtiği toplantıya atandı (`aday_toplanti` sütunu kaç adayı olduğunu gösterir).
- **Cümle bölme:** Kural tabanlı; ham korpus 9.795 cümle (WCB Tablo 7: 9.801).
- **Üretim:** Qwen3-8B sohbet modeli ham metni soru sanıp başka dilde talimat üretiyordu. Bu yüzden sohbet şablonu içinde nötr bir talimat kullanıldı: "Continue the following text with exactly one more sentence." Duruş ya da görev bilgisi verilmiyor.
- **Sınıflama:** Model serbest metin üretmez; 4 etiket kelimesinin dizi olasılığı hesaplanır ve softmax alınır (`ortak.etiket_olasiliklari`). Olasılıklar kalibrasyon ve 4B/12B analizinde kullanılır.
- **QLoRA:** Gemma 3 4B-it, NF4 4-bit, LoRA r=16, alpha=32, dropout 0.05, dil modelinin tüm doğrusal katmanları; lr 2e-4, kosinüs, batch 8, 5 epoch. En iyi epoch yalnızca doğrulama macro-F1'ine göre seçilir. Kayıp yalnızca cevap token'larında.
- **Pilot (kat 0, 4 epoch):** Yok koşulunda doğrulama skoru 3. epoch'ta tepe yaptı, Oku'da 4. epoch'ta hâlâ artıyordu; bu yüzden epoch sayısı 5'e çıkarıldı. Pilot çıktıları `sonuclar/gemma-3-4b-it/*/k0_pilot4ep` altında.
- **RoBERTa-Large:** lr 1e-5, batch 16, 10 epoch, en iyi epoch doğrulamaya göre. Bağlam aynı işaretlerle tek metin olarak verilir.

- **Büyük modeller (12B):** Hiperparametreler 4B ile aynı. `prepare_model_for_kbit_training` 4-bit olmayan tüm ağırlıkları (embedding, çıkış katmanı, görüntü kulesi) fp32'ye çevirir; 12B'de +4 GB. Bu yüzden büyük modellerde donmuş ağırlıklar bf16 kalır, gradient checkpointing elle açılır. LoRA hedefleri aileye göre seçilir (Gemma'da yalnızca dil modeli; phi-4'te birleşik `qkv_proj`/`gate_up_proj`); Qwen3'te düşünme bloğu kapalı.
- **Qwen3-14B çıkarıldı:** Zero-shot Yok/Oku/Üret koştu; zero-shot Getir (uzun istem, eager attention) ve QLoRA 16 GB'a sığmadı. Sığdırmak batch ya da istem uzunluğunu değiştirmeyi gerektirir, bu da karşılaştırmayı bozar.
- **H4'ün ölçümü:** Oku adaptörü ile Yok adaptörüne aynı yanlış komşular verilip karar değişimi karşılaştırıldı. Yok adaptörü bu biçimi eğitimde görmediği için karşılaştırma adil değil (bkz. Dersler); asıl kanıt Oku adaptörünün kendi stres sonuçları.

## Şimdiye kadarki ölçümler

- Bizim CV ve rejim bölünmelerinde sızıntı 0. WCB bölünmelerinde test cümlelerinin 150/150'si eğitimle aynı toplantıdan, 21–25'i doğrudan komşu.
- Getirme: 16 cümlede havuz boş (Ocak 2015 toplantısı). 42 cümlede en benzer sonuç, önceki bir toplantıdaki birebir aynı kalıp cümle.
- Ezber: üretilen devam ile gerçek sonraki cümle arasında ROUGE-L ortalaması 0,11, en yüksek 0,41; 0,5'i geçen yok. Embedding kosinüsü 0,59; rastgele eşleştirilmiş çiftlerde 0,54.

- WCB'nin kendi raporladığı TCMB etiketçi çifti uyumu (Ek H.18): duruş %54,2, zamansallık %88,2, kesinlik %89,5. Etiketler gürültülü; model skorlarının tavanı düşük.
- Tüm sonuçlar: [sonuclar/SONUCLAR.md](sonuclar/SONUCLAR.md) (`src/analiz.py` ile yeniden üretilir).

## Günlük

- **07.12:** Veri altyapısı, getirme, üretim, ezber kontrolü, pilot. 17:42'de çekirdek kuyruk başladı.
- **08.12 sabah:** Çekirdek kuyruk (49 koşu), stres testleri, Qwen3-14B zero-shot ve Gemma 12B k0 bitti. Kontrol noktası 09:23.
- **08.12 bulgular:** Dört koşul ayrışmıyor (Yok 0,682, Oku 0,692, Getir 0,637, Üret 0,646). Stres testleri ince ayarlı Oku modelinin bağlamı neredeyse görmezden geldiğini gösterdi (yanlış komşularla karar değişimi %6,8; yönlü sahte devama kayma %0,2). Zero-shot'ta bağlam biraz yardım ediyor. 12B, Yok'ta 4B'den iyi (k0: 0,705–0,655) ama Oku'da değil. Yorum: etiketler bağlamsız verildiği için ince ayar bağlamı yok saymayı öğretiyor; insan etiketleme (RQ4) kilit deney.
- **08.12 insan etiketleme:** WCB Ek H.18 (Tablo 83) PDF'ten çıkarıldı; 200 cümlelik etiketleme dosyaları ve kılavuz hazırlandı.
- **08.12 karar:** Qwen3-14B bırakıldı; tohum varyansı ve 12B'nin kalan 4 katı koşturuldu.
- **09.12 sonuçlar:** 12B 5 kat Yok 0,682 / Oku 0,684, yani 4B ile aynı. Tohum 1'de Yok 0,618 (tohum 0: 0,682), Oku 0,698 (0,692). Aynı koşulda farklı tohumla eğitilen iki model cümlelerin %14'ünde farklı karar veriyor, Oku ile Yok arasındaki ayrışma da %14. Koşullar arası ayrışma eğitim rastgeleliğinden ayırt edilemiyor. RoBERTa WCB bölünmelerinde ağırlıklı F1 0,763 ± 0,019 (WCB: 0,716 ± 0,048), yani bizim RoBERTa makaledekinden zayıf değil. Gruplu CV'ye geçince RoBERTa'nın macro-F1'i 0,677'den 0,590'a, Gemma'nınki 0,700'den 0,682'ye düşüyor.
- **09.12 kuyruk:** `tohum_kuyruk.sh` (log `loglar/tohum2.log`): 4B tohum 2 (Yok, Oku), tohum 1 (Getir, Üret). Ardından `devam.sh` (log `loglar/devam.log`): 4B tohum 2 (Getir, Üret), RoBERTa tohum 1–2, 4B tohum 3–4 (Yok, Oku), 12B tohum 1. Tahmini bitiş 10.12 akşamı. Konumlandırma değişmiyor; Türkçe LLM denenmedi çünkü WCB metinleri TCMB özetlerinin İngilizce sürümü.
- **09.12 insan etiketi:** Etiketçi 1, Tur 1 teslim etti (`insan/doldurulan/etiketleme_tur1_kisi1.xlsx`, 200/200). WCB ile uyum A (bağlamsız) %70, κ 0,53; B (bağlamlı) %65, κ 0,46. A ve B farklı cümleler olduğu için bu fark bağlamın etkisi değil; bağlam testi Tur 2 (aynı A cümleleri bağlamlı) ve iki etiketçinin karşılaştırmasıyla yapılacak. Etiketçi WCB'nin neutral dediği cümlelerin %40'ına hawkish demiş. Not düştüğü 101 satırda WCB ile uyum %52, notsuz satırlarda %84.
- **09.12 insan etiketi, Tur 1 (geçersiz, aşağıya bakın):** Etiketçiler etiketlerini kâğıt, form ya da mesajla verdi; etiketler betikle Excel'e aktarıldı. Etiketçiler arası κ A'da (bağlamsız) 0,735, B'de (bağlamlı) 0,735; uyum %83–84 (WCB çifti: %54,2). İki etiketçinin WCB ile uyumu %65–70. Sonuçlar: `sonuclar/INSAN.md` (`src/insan_analiz.py`). Tur 2 en erken 16.12'de gönderilecek.
- **09.12 çapraz çift:** Tur 2 için 7 gün beklemek yerine iki yeni etiketçiye (k3, k4) aynı 200 cümle ters bağlam koşuluyla verildi: D = B cümleleri bağlamsız, E = A cümleleri bağlamlı (`gonder/tur1_etiketci{3,4}`). Böylece her cümle bir çift tarafından bağlamsız, öteki çift tarafından bağlamlı etiketleniyor; çift farkı iki kümenin ortalamasında dengeleniyor. Çift 1'in Tur 2'si (C) 16.12'den sonra isteğe bağlı.
- **09.12 akşam, insan etiketleri bağımsız değil:** k3 ve k4 teslim etti (200/200). k3, aynı cümlelerde k1 ile birebir aynı notlar yazmış: ortak notlu 84 cümlenin 13'ünde not harfi harfine aynı (ör. "enerji olumlu ama kur çekirdeği geciktiriyor; ana yan cümle"), ortalama metin benzerliği 0,59 (rastgele eşleştirmede 0,23). k3 bu cümleleri farklı kodla, farklı sırayla ve farklı bağlam koşuluyla gördü. Farklı koşuldaki çiftlerin uyumu (k1–k3 %86,5, k2–k4 %89,5) aynı koşuldaki çiftinkinden (k1–k2 %83,5) yüksek. k1–k3 ve k2–k4 aynı kaynaktan geliyor gibi; dört dosya bağımsız insan etiketi olarak kullanılamaz. RQ4 için yeniden etiketleme gerekiyor.
- **09.12 karar:** k1–k4 bölümde bağımsız insan etiketi olarak kullanılmayacak. Onun yerine ChatGPT ve Claude, insanlara verilen dosyaların aynısıyla web arayüzünden etiketleyici olarak çalıştırılacak: çapraz tasarım, sohbet başına bir dosya, geçici sohbet, aynı istem. Talimat: `insan/llm/LLM_ETIKETLEME.md`.
- **10.12 LLM etiketleri:** ChatGPT (gpt-5 Sol, reasoning high) ve Claude (Opus 5.5, reasoning yüksek), 4 geçici sohbet, 200 cümle × 2 koşul. WCB doğruluğu GPT 0,670 → 0,665, Claude 0,715 → 0,680 (bağlamsız → bağlamlı); bağlam yardım etmiyor, Claude'da sınırda zarar (Δ macro-F1 −0,036 [−0,071, −0,002]). Kararların ~%10'u bağlamla değişiyor. GPT–Claude κ 0,79/0,77. Aynı cümlelerde ince ayarlı Gemma 4B bağlamsız Claude düzeyinde (0,710), bağlamla 0,740. Sonuçlar: `sonuclar/LLM_ETIKET.md`.
- **10.12 kuyruk:** `devam.sh` (12B tohum 1) → `devam2.sh` (12B Yok/Oku tohum 2) → `sonraki.sh` (çok görevli adaptör 30 koşu; 4B Getir/Üret tohum 3–4, 20 koşu). Tahmini bitiş 11.12 öğleden sonra (12B ~50 dk, 4B ~20 dk koşu başına). H1 artık 5 tohumla: oku − yok +0,033 ± 0,028, beşinde de pozitif.
- **10.12 bölüm:** `../PAPER/` (LaTeX, tek sütun). Kaynakça 35 girdi, Crossref/NeurIPS/arXiv'den üretildi ve Semantic Scholar + OpenAlex'e karşı doğrulandı (`../PAPER/araclar/dogrulama.md`). 27 PDF indirildi; 8'i elle indirilecek (`../PAPER/literature/README.md`).
- **11.12 ara sonuç:** 12B tohum 0–2: oku − yok −0,004 ± 0,011 (12B'de bağlam kazancı yok). Çok görevli tohum 0–2: yok+cg − yok +0,026 ± 0,051, oku+cg − oku −0,035 ± 0,036 (üçünde de negatif). Kuyruk: `sonraki.sh` (Getir/Üret tohum 3–4, bitiş ~17:30) → `sonraki2.sh` (log `loglar/sonraki2.log`; çok görevli tohum 3–4, 20 koşu; 12B Yok/Oku tohum 3, 10 koşu). Tahmini bitiş 12.12 ~10:00.
- **11.12 akşam:** Getir/Üret tohum 3–4 bitti (17:32, hatasız). 4B beş tohum: yok 0,660, oku 0,693, getir 0,665, uret 0,663. Tohum ortalamalı toplantı bootstrap (`src/tohum_boot.py`): oku − yok +0,033 [−0,004, +0,063], 5/5 tohumda pozitif; 3 sınıfta yalnız +0,002, kazanç irrelevant F1'den (0,317 → 0,443). getir − yok +0,005, uret − yok +0,003. Bölüm 5.1 bu sayılarla yazıldı. `sonraki3.sh` (PID 2722336, log `loglar/sonraki3.log`) sonraki2 bitince 12B tohum 4 koşar.

## Dersler (aynı hataya düşmemek için)

1. **İki ayrı eğitilmiş modelin farkını koşula bağlamadan önce tohum varyansına bak.** Oku ve Yok modellerinin cümlelerin %15'inde farklı karar vermesini "bağlam kararı değiştiriyor" diye yorumladık; stres testi bağlamın etkisinin %2–7 olduğunu gösterdi (tohum deneyi kalanın rastgelelik olup olmadığını sınayacak). Aynı koşulu farklı tohumla eğitmeden bu ayrışma yorumlanmamalı.
2. **Karşılaştırma tabanı dağılım içi olmalı.** H4'te Yok modeline hiç görmediği `[CONTEXT]` biçimini verdik; bozulması bağlama duyarlılık değil, biçim yabancılığı. Bir hipotezin ölçümü sabitlenirken taban koşulun o girdiyi eğitimde görüp görmediği kontrol edilmeli.
3. **Yeni model ya da ayar gözetimsiz kuyruğa girmeden önce GPU'da kısa bir duman testinden geçmeli.** Qwen3-14B bellek hesabı yapılmadan kuyruğa kondu ve gece 3 koşu OOM ile düştü. En uzun istemle (Getir) bir eğitim adımı + bir değerlendirme batch'i denenmeli.
4. **Büyük model eklerken bellek tahmini yap:** 4-bit ağırlık (~0,55 bayt/parametre) + fp32'ye çevrilen 4-bit olmayan ağırlıklar + en uzun istemde eager attention matrisi.
5. **Kontrol noktası koy.** Uzun ve belirsiz getirili deneylerde (büyük model 5 kat) önce bir kat koşturup karar vermek, günlerce GPU harcamayı önledi.
6. **Etiketin nasıl üretildiğini deney tasarımından önce sor.** Etiketler bağlamsız verildiyse bağlamın kazancı bu etiketlerle ölçülemez; bu, ilk günden RQ4'ün önceliğini belirlemeliydi.
7. **Kendi komutunu öldürme:** `pkill -f "<desen>"` desen kendi komut satırında da geçtiği için çağıran kabuğu öldürür. PID ile `kill` kullan.
8. **Kuyruğun sonuna bir sonraki adımı koy.** 08.12 zinciri 00:20'de bitti, GPU 10 saat boş kaldı. Her kuyruk, bitmeden önce sıradaki deneyi ya da en azından değeri belli bir yedek deneyi içermeli.

## Henüz yapılmayanlar

Yönlü devamların 50 örneklik elle kontrolü; insan etiketlemesinin uygulanması (dosyalar ve kılavuz: `insan/`, üretici: `src/insan_hazirla.py`; örneklem model sonuçlarından bağımsız, etiket × rejim tabakalı).
