"""İş paketi 1b: bölünmeler.

- cv: toplantıya göre gruplanmış, duruşa göre tabakalı 5 katlı CV. Her katta eğitim toplantılarının
  yaklaşık 1/5'i doğrulama olarak ayrılır. Sütunlar: kat (test katı), rol_k0..rol_k4 (egitim/dogrulama/test)
- rejim: R1'de eğit (R1 toplantılarının 1/5'i doğrulama), R2 ve R3 test. Sütun: rol_rejim
- WCB'nin 3 rastgele bölünmesi veri_hazirla.py'de zaten var (wcb_5768 vb.; train/val/test)
Çıktı: deneyler/veri/cumleler.parquet üzerine yazar. Ayrıca sızıntı tablosu yazdırır.
"""
import os

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

KOK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
YOL = os.path.join(os.environ.get("CBRT_DATA_DIR", os.path.join(KOK, "deneyler", "veri")), "cumleler.parquet")
TOHUM = 42
K = 5


def dogrulama_ayir(alt, tohum):
    """Verilen alt kümenin toplantılarının ~1/5'ini doğrulamaya ayır (tabakalı, gruplu)."""
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=tohum)
    _, dog = next(sgk.split(alt, alt.durus, alt.toplanti))
    return set(alt.index[dog])


def sizinti(d, rol_sutunu, egitim_degerleri=("egitim", "train"), test_degeri=("test",)):
    eg = d[d[rol_sutunu].isin(egitim_degerleri)]
    te = d[d[rol_sutunu].isin(test_degeri)]
    ayni_toplanti = te.toplanti.isin(set(eg.toplanti)).sum()
    # doğrudan komşuluk: test cümlesinin hemen önü/arkası bir eğitim cümlesi mi?
    konum = set(zip(eg.toplanti, eg.ilk_sira)) | set(zip(eg.toplanti, eg.son_sira))
    komsu = sum(((r.toplanti, r.ilk_sira - 1) in konum) or ((r.toplanti, r.son_sira + 1) in konum)
                for r in te.itertuples())
    return len(te), ayni_toplanti, komsu


def main():
    d = pd.read_parquet(YOL)
    d = d.drop(columns=[c for c in d.columns if c.startswith("rol_") or c == "kat"])

    sgk = StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=TOHUM)
    d["kat"] = -1
    for k, (_, te) in enumerate(sgk.split(d, d.durus, d.toplanti)):
        d.loc[d.index[te], "kat"] = k
    for k in range(K):
        rol = pd.Series("egitim", index=d.index)
        rol[d.kat == k] = "test"
        dog = dogrulama_ayir(d[d.kat != k], TOHUM + k)
        rol[list(dog)] = "dogrulama"
        d[f"rol_k{k}"] = rol

    rol = pd.Series("test", index=d.index)
    r1 = d[d.rejim == "R1"]
    rol[r1.index] = "egitim"
    rol[list(dogrulama_ayir(r1, TOHUM))] = "dogrulama"
    d["rol_rejim"] = rol

    print("Katlar (test):")
    print(pd.crosstab(d.kat, d.durus, margins=True))
    print("\nRol dağılımı:")
    print(pd.DataFrame({c: d[c].value_counts() for c in d.columns if c.startswith("rol_")}).fillna(0).astype(int))
    print("\nSızıntı (test cümlesi | eğitimle aynı toplantıdan | eğitim cümlesine doğrudan komşu):")
    for c in [f"rol_k{k}" for k in range(K)] + ["rol_rejim"] + [c for c in d.columns if c.startswith("wcb_")]:
        print(f"  {c:12s}", sizinti(d, c))
    d.to_parquet(YOL, index=False)


if __name__ == "__main__":
    main()
