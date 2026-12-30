"""Adaptörün kendi test bölünmesini hazırla, cümleleri tek tek değerlendir.

  python deneyler/src/degerlendir.py
  python deneyler/src/degerlendir.py --hazirla
  python deneyler/src/degerlendir.py --adaptor deneyler/sonuclar/gemma-3-4b-it/oku/k1/adaptor
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from inference import adaptor_bilgileri, model_ve_adaptor_yukle
from ortak import ETIKETLER, KOK, SONUC, etiket_olasiliklari, girdi, sohbet, yukle_veri


def test_bolunmesi(veri, ayar):
    """Yeni rastgele bölünme yapma: eğitimde sabitlenmiş test rollerini kullan."""
    if ayar in ("k0", "k1", "k2", "k3", "k4", "rejim"):
        sutun = f"rol_{ayar}"
    elif ayar in ("wcb_5768", "wcb_78516", "wcb_944601"):
        sutun = ayar
    else:
        raise ValueError(f"Bilinmeyen eğitim bölünmesi: {ayar}")
    if sutun not in veri:
        raise ValueError(f"Veride bölünme sütunu bulunamadı: {sutun}")
    test = veri.loc[veri[sutun] == "test"].copy()
    if test.empty:
        raise ValueError("Test kümesi boş")
    if test.wcb_id.duplicated().any():
        raise ValueError("Test kümesinde tekrarlanan wcb_id var")
    if not test.durus.isin(ETIKETLER).all():
        raise ValueError("Test kümesinde eksik veya bilinmeyen duruş etiketi var")
    if not test.cumle.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Test kümesinde boş cümle var")
    return test.sort_values("wcb_id").reset_index(drop=True)


def skorlar(gercek, tahmin):
    return dict(
        n=len(gercek),
        accuracy=float(accuracy_score(gercek, tahmin)),
        macro_f1=float(f1_score(gercek, tahmin, labels=ETIKETLER, average="macro", zero_division=0)),
        weighted_f1=float(f1_score(gercek, tahmin, labels=ETIKETLER, average="weighted", zero_division=0)),
        siniflar=classification_report(gercek, tahmin, labels=ETIKETLER, output_dict=True, zero_division=0),
    )


def tek_tek_degerlendir(test, tok, model, kosul, ayar, cok_gorev, cikti):
    """Model bir kez yüklenir; her çağrıda yalnızca bir hedef cümle vardır."""
    import csv

    alanlar = ["wcb_id", "cumle", "gercek", "tahmin", "dogru", *[f"p_{e}" for e in ETIKETLER]]
    tahminler = []
    with Path(cikti).open("w", encoding="utf-8-sig", newline="") as f:
        yazar = csv.DictWriter(f, fieldnames=alanlar)
        yazar.writeheader()
        for i, r in enumerate(test.to_dict("records"), 1):
            istem = girdi(r, kosul, ayar)
            if cok_gorev:
                from egit_qlora import COK, TEK
                istem = istem.replace(TEK, COK)
            with torch.inference_mode():
                p = etiket_olasiliklari(model, tok, [sohbet(tok, istem)], batch=1)[0]
            if np.shape(p) != (len(ETIKETLER),) or not np.isfinite(p).all():
                raise ValueError(f"Geçersiz olasılıklar: wcb_id={r['wcb_id']}")
            tahmin = ETIKETLER[int(p.argmax())]
            dogru = tahmin == r["durus"]
            yazar.writerow(dict(wcb_id=r["wcb_id"], cumle=r["cumle"], gercek=r["durus"],
                                tahmin=tahmin, dogru=dogru,
                                **{f"p_{e}": float(x) for e, x in zip(ETIKETLER, p)}))
            f.flush()
            tahminler.append(tahmin)
            print(f"[{i:3}/{len(test)}] {'DOĞRU' if dogru else 'YANLIŞ'} "
                  f"gerçek={r['durus']:<10} tahmin={tahmin:<10} id={r['wcb_id']}\n  {r['cumle']}", flush=True)
    return tahminler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adaptor", type=Path,
                    default=Path(SONUC) / "gemma-3-4b-it/yok/k0/adaptor")
    ap.add_argument("--cikti", type=Path, help="Çıktı klasörü (mevcut dosyalar varsa üzerine yazılır)")
    ap.add_argument("--hazirla", action="store_true", help="Test CSV'sini hazırla; model yükleme")
    a = ap.parse_args()
    a.adaptor = a.adaptor.resolve()
    try:
        cfg, egitim = adaptor_bilgileri(a.adaptor)
        ayar, kosul = egitim["ayar"], egitim["kosul"]
        if kosul not in ("yok", "oku", "getir", "uret"):
            raise ValueError(f"Bilinmeyen eğitim koşulu: {kosul}")
        test = test_bolunmesi(yukle_veri(), ayar)
    except (OSError, ValueError, KeyError) as exc:
        ap.error(f"Test kümesi hazırlanamadı: {exc}")

    cikti = a.cikti or (Path(KOK) / "deneyler/degerlendirme" /
                        cfg["base_model_name_or_path"].split("/")[-1] / kosul / a.adaptor.parent.name)
    cikti.mkdir(parents=True, exist_ok=True)
    # Önceki koşunun metriklerini yeni/yarım tahminlerle karıştırma.
    for ad in ("metrikler.json", "karisiklik_matrisi.csv", "tahminler.csv"):
        (cikti / ad).unlink(missing_ok=True)
    test.to_csv(cikti / "test.csv", index=False, encoding="utf-8-sig")
    bilgi = dict(model=cfg["base_model_name_or_path"], adaptor=str(a.adaptor), ayar=ayar, kosul=kosul,
                 cok_gorev=egitim.get("cok_gorev", False), n=len(test),
                 sinif_dagilimi={e: int((test.durus == e).sum()) for e in ETIKETLER},
                 test_ids=[int(x) for x in test.wcb_id],
                 olusturulma=datetime.now(timezone.utc).isoformat())
    (cikti / "test_bilgisi.json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Test kümesi: {len(test)} cümle ({ayar}, {kosul})\n"
          f"Sınıflar: {bilgi['sinif_dagilimi']}\nÇıktı: {cikti.resolve()}", flush=True)
    if a.hazirla:
        return

    tok, model = model_ve_adaptor_yukle(bilgi["model"], a.adaptor)
    baslangic = time.monotonic()
    tahminler = tek_tek_degerlendir(test, tok, model, kosul, ayar, bilgi["cok_gorev"], cikti / "tahminler.csv")
    sonuc = dict(**skorlar(test.durus.tolist(), tahminler), model=bilgi["model"], adaptor=str(a.adaptor),
                 ayar=ayar, kosul=kosul, sure_sn=time.monotonic() - baslangic)
    matris = pd.DataFrame(confusion_matrix(test.durus, tahminler, labels=ETIKETLER),
                          index=ETIKETLER, columns=ETIKETLER)
    matris.index.name = "gercek\\tahmin"
    matris.to_csv(cikti / "karisiklik_matrisi.csv", encoding="utf-8-sig")
    (cikti / "metrikler.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nAccuracy:    {sonuc['accuracy']:.4f} ({sonuc['accuracy']:.2%})\n"
          f"Macro-F1:    {sonuc['macro_f1']:.4f}\nWeighted-F1: {sonuc['weighted_f1']:.4f}\n")
    print(classification_report(test.durus, tahminler, labels=ETIKETLER, digits=4, zero_division=0))


if __name__ == "__main__":
    main()
