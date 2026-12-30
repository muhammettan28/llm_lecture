# LLM'lerle etiketleme (web arayüzü)

İnsanlara verilen dosyaların aynısı ChatGPT ve Claude'a verilir. Her model iki dosyayı ayrı sohbetlerde etiketler; böylece 200 cümlenin her biri hem bağlamsız hem bağlamlı etiketlenmiş olur.

## Sohbetler

| Sohbet | Site | Yüklenecek klasör | Çıktı dosyası |
|---|---|---|---|
| 1 | ChatGPT | `gonder/tur1_etiketci1/` (3 dosya) | `llm/gpt_dosya1.txt` |
| 2 | ChatGPT | `gonder/tur1_etiketci3/` (3 dosya) | `llm/gpt_dosya3.txt` |
| 3 | Claude | `gonder/tur1_etiketci1/` (3 dosya) | `llm/claude_dosya1.txt` |
| 4 | Claude | `gonder/tur1_etiketci3/` (3 dosya) | `llm/claude_dosya3.txt` |

## Kurallar

1. Her sohbet **yeni ve geçici** olmalı. ChatGPT'de "Temporary chat", Claude'da "Incognito chat" kullan. Ya da bellek ve özel talimatları kapat. Project kullanma. Bir model önceki sohbeti görürse aynı cümleyi iki kez görmüş olur.
2. Dört sohbette de istem aşağıdaki metnin aynısı olsun. Ekleme ya da düzeltme yapma.
3. İki ChatGPT sohbetinde aynı modeli ve ayarı kullan; Claude için de aynısı geçerli. Düşünme (thinking/reasoning) modu açıksa iki sohbette de açık olsun.
4. Yanıt yarıda kesilirse yalnızca `devam et` yaz.
5. Yanıtın tamamını kopyalayıp yukarıdaki çıktı dosyasına yapıştır. Biçimini düzeltmen gerekmiyor, ayrıştırmayı ben yaparım.
6. Her sohbet için şunları not et: tarih, model adı (arayüzde göründüğü gibi), düşünme modu açık mı kapalı mı. Bunları `llm/kayit.txt` dosyasına yaz.

## İstem (dört sohbette aynen)

```
Ekteki Excel dosyasındaki cümleleri etiketlemeni istiyorum. Görev ve kurallar KILAVUZ.pdf'te, etiket tanımları WCB_TCMB_rehberi_s177-181.pdf'teki Tablo 83'te ve Excel'in Rehber sayfasında.

- Excel'de iki etiketleme sayfası var: adı _baglamsiz ile biten sayfa ve adı _baglamli ile biten sayfa. İkisindeki tüm satırları (toplam 200) etiketle.
- Yalnızca HEDEF_CUMLE'yi etiketle. Bağlamlı sayfadaki önceki ve sonraki cümleler yalnızca anlamaya yardım eder.
- Etiket yalnızca şunlardan biri olabilir: hawkish, dovish, neutral, irrelevant.
- Her cümleyi kılavuza göre kendin değerlendir. İnternette arama yapma, başka bir kaynak kullanma.

Çıktıyı aşağıdaki biçimde, her satırda bir cümle olacak şekilde ver. Hiçbir satırı atlama ve kod sütununu dosyadaki gibi yaz:

kod,etiket,not
A001,hawkish,kısa gerekçe (isteğe bağlı)
...
```
