"""Eğitilmiş Gemma LoRA adaptörüyle tek cümlenin duruşunu sınıflandır.

  python deneyler/src/inference.py --cumle "Inflation expectations have increased."
  python deneyler/src/inference.py --kosul oku --onceki "..." --cumle "..." --sonraki "..."
"""
import argparse
import json
import sys
from pathlib import Path

from ortak import ETIKETLER, SONUC, etiket_olasiliklari, girdi, sohbet


def adaptor_bilgileri(yol):
    yol = Path(yol).resolve()
    with (yol / "adapter_config.json").open() as f:
        cfg = json.load(f)
    ozet_yolu = yol.parent / "ozet.json"
    ozet = json.loads(ozet_yolu.read_text()) if ozet_yolu.exists() else {}
    if not (yol / "adapter_model.safetensors").is_file():
        raise ValueError(f"Adaptör ağırlıkları bulunamadı: {yol}")
    if not cfg.get("base_model_name_or_path"):
        raise ValueError("adapter_config.json içinde base_model_name_or_path yok")
    return cfg, ozet


def model_ve_adaptor_yukle(ad, adaptor):
    import torch
    from peft import PeftModel
    from egit_qlora import model_yukle

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU bulunamadı. NVIDIA sürücüsünü ve tcmb ortamını kontrol edin. "
                         "Yalnızca istemi incelemek için --istem-goster kullanabilirsiniz.")
    print(f"Yükleniyor: {ad}\nAdaptör: {adaptor}", file=sys.stderr)
    tok, model = model_yukle(ad)
    # Eğitim hazırlığı büyük embedding/lm_head ağırlıklarını fp32'ye çevirir.
    # Inference için bf16 ağırlıkları koru; KV cache de gerekmez.
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, str(adaptor), is_trainable=False,
                                      autocast_adapter_dtype=False)
    return tok, model


def argumanlar():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cumle", required=True, help="Sınıflandırılacak İngilizce hedef cümle")
    ap.add_argument("--kosul", choices=["yok", "oku", "getir", "uret"],
                    help="Varsayılan: adaptörün eğitim koşulu; adaptör verilmezse yok")
    ap.add_argument("--adaptor", type=Path,
                    help="adaptor/ klasörü; varsayılan: Gemma 3 4B, seçilen koşul, k0")
    ap.add_argument("--onceki", default="", help="Oku: gerçek önceki cümle")
    ap.add_argument("--sonraki", default="", help="Oku: gerçek sonraki cümle")
    ap.add_argument("--gecmis", default="", help="Getir: önceden getirilmiş geçmiş bağlam")
    ap.add_argument("--devam", default="", help="Üret: önceden üretilmiş devam cümlesi")
    ap.add_argument("--istem-goster", action="store_true",
                    help="Model yüklemeden kullanıcı istemini göster")
    a = ap.parse_args()
    if not a.cumle.strip():
        ap.error("--cumle boş olamaz")
    if a.adaptor is None:
        a.adaptor = Path(SONUC) / "gemma-3-4b-it" / (a.kosul or "yok") / "k0" / "adaptor"
    try:
        a.adaptor = a.adaptor.resolve()
        cfg, ozet = adaptor_bilgileri(a.adaptor)
    except (OSError, ValueError) as exc:
        ap.error(f"Adaptör bilgileri okunamadı: {exc}")
    a.model = cfg.get("base_model_name_or_path")
    egitim_kosulu = ozet.get("kosul")
    if egitim_kosulu and a.kosul and a.kosul != egitim_kosulu:
        ap.error(f"Adaptör {egitim_kosulu!r} koşulunda eğitilmiş; --kosul bununla eşleşmeli")
    a.kosul = a.kosul or egitim_kosulu
    if a.kosul not in ("yok", "oku", "getir", "uret"):
        ap.error("Eğitim koşulu bulunamadı; --kosul belirtin")
    a.ayar = ozet.get("ayar", "k0")
    a.cok_gorev = ozet.get("cok_gorev", False)
    if a.kosul != "oku" and (a.onceki or a.sonraki):
        ap.error("--onceki ve --sonraki için oku adaptörü kullanın")
    if a.kosul != "getir" and a.gecmis:
        ap.error("--gecmis için getir adaptörü kullanın")
    if a.kosul != "uret" and a.devam:
        ap.error("--devam için uret adaptörü kullanın")
    if a.kosul == "oku" and not (a.onceki.strip() or a.sonraki.strip()):
        print("Uyarı: Oku adaptörüne komşu cümle verilmedi; bağlam (none) olacak.", file=sys.stderr)
    if a.kosul == "getir" and not a.gecmis.strip():
        ap.error("Getir adaptörü için --gecmis gerekli")
    if a.kosul == "uret" and not a.devam.strip():
        ap.error("Üret adaptörü için --devam gerekli")
    return a


def istem_olustur(a):
    satir = dict(cumle=a.cumle, onceki=a.onceki, sonraki=a.sonraki, devam=a.devam)
    anahtar = a.ayar if a.ayar in ("k0", "k1", "k2", "k3", "k4", "rejim") else "rejim"
    satir[f"getir_{anahtar}"] = a.gecmis
    istem = girdi(satir, a.kosul, a.ayar)
    if a.cok_gorev:
        from egit_qlora import COK, TEK
        istem = istem.replace(TEK, COK)
    return istem


def main():
    a = argumanlar()
    istem = istem_olustur(a)
    if a.istem_goster:
        print(istem)
        return

    import torch
    tok, model = model_ve_adaptor_yukle(a.model, a.adaptor)
    with torch.inference_mode():
        p = etiket_olasiliklari(model, tok, [sohbet(tok, istem)], batch=1)[0]
    sonuc = dict(cumle=a.cumle, tahmin=ETIKETLER[int(p.argmax())],
                 olasiliklar={etiket: float(x) for etiket, x in zip(ETIKETLER, p)},
                 model=a.model, adaptor=str(a.adaptor), kosul=a.kosul)
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
