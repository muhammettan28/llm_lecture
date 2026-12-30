"""İş paketi 1c: zamanla kısıtlı getirme (Getir/RAG koşulu) ve rastgele getirme kontrolü.

Havuz: hedef toplantıdan ÖNCEKİ toplantıların ham metnindeki etiketsiz cümleler.
Kat kuralı: CV'nin her katında o katın test cümleleri (korpustaki yerleri) havuzdan çıkarılır;
böylece test cümleleri başka örneklerin bağlamı olarak eğitimde görünmez.
Rejim ayarında zaman kısıtı yeterli (R1 eğitimi R2/R3'ü hiç göremez).
Çıktı: deneyler/veri/getir.parquet  (wcb_id, ayar, getir, rastgele) — ayar: k0..k4, rejim
"""
import os

import numpy as np
import pandas as pd
import torch
from model_revisions import revision
from sentence_transformers import SentenceTransformer

KOK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VERI = os.environ.get("CBRT_DATA_DIR", os.path.join(KOK, "deneyler", "veri"))
MODEL = "BAAI/bge-base-en-v1.5"
N = 3


def main():
    korpus = pd.read_parquet(os.path.join(VERI, "korpus.parquet"))
    d = pd.read_parquet(os.path.join(VERI, "cumleler.parquet"))
    korpus["tarih"] = pd.to_datetime(korpus.toplanti_tarihi)
    d["tarih"] = pd.to_datetime(d.toplanti_tarihi)

    m = SentenceTransformer(MODEL, revision=revision(MODEL), device="cuda" if torch.cuda.is_available() else "cpu")
    E = m.encode(korpus.cumle_norm.tolist(), batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
    Q = m.encode(d.cumle.tolist(), batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
    S = Q @ E.T  # 1000 x ~9800 kosinüs

    k_tarih = korpus.tarih.values
    etiket_ay = korpus.tarih.dt.strftime("%Y-%m").values
    k_anahtar = list(zip(korpus.toplanti, korpus.sira))
    konum_indeks = {a: i for i, a in enumerate(k_anahtar)}
    rng = np.random.default_rng(42)

    ayarlar = {f"k{k}": d[f"rol_k{k}"] == "test" for k in range(5)}
    ayarlar["rejim"] = pd.Series(False, index=d.index)

    kayit = []
    for ayar, test_maske in ayarlar.items():
        hariç = np.zeros(len(korpus), dtype=bool)
        for r in d[test_maske].itertuples():
            for s in range(r.ilk_sira, r.son_sira + 1):
                hariç[konum_indeks[(r.toplanti, s)]] = True
        for i, r in enumerate(d.itertuples()):
            havuz = (k_tarih < np.datetime64(r.tarih)) & ~hariç
            idx = np.flatnonzero(havuz)
            if len(idx) == 0:
                kayit.append(dict(wcb_id=r.wcb_id, ayar=ayar, getir="", rastgele="", havuz=0, en_iyi_benzerlik=np.nan))
                continue
            skor = S[i, idx]
            en = idx[np.argsort(-skor)[:N]]
            rs = rng.choice(idx, size=min(N, len(idx)), replace=False)
            bicim = lambda ii: " ".join(f"({etiket_ay[j]}) {korpus.cumle_norm.iat[j]}" for j in ii)
            kayit.append(dict(wcb_id=r.wcb_id, ayar=ayar, getir=bicim(en), rastgele=bicim(rs),
                              havuz=len(idx), en_iyi_benzerlik=float(skor.max())))
    g = pd.DataFrame(kayit)
    g.to_parquet(os.path.join(VERI, "getir.parquet"), index=False)
    print(g.groupby("ayar").agg(bos=("havuz", lambda x: (x == 0).sum()), havuz_medyan=("havuz", "median"),
                                benzerlik_medyan=("en_iyi_benzerlik", "median"),
                                birebir_kopya=("en_iyi_benzerlik", lambda x: (x > 0.995).sum())))
    ornek = g[(g.ayar == "k0") & (g.havuz > 0)].sample(1, random_state=3).iloc[0]
    print("\nÖrnek hedef:", d.set_index("wcb_id").cumle[ornek.wcb_id])
    print("Getirilen:", ornek.getir[:600])


if __name__ == "__main__":
    main()
