import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import test_inference  # src dizinini sys.path'e ekler
import degerlendir
from ortak import ETIKETLER, girdi, yukle_veri


class DegerlendirmeTests(unittest.TestCase):
    def test_existing_test_split_has_no_training_overlap(self):
        veri = yukle_veri()
        test = degerlendir.test_bolunmesi(veri, "k0")
        egitim = veri[veri.rol_k0 == "egitim"]
        self.assertEqual(len(test), 200)
        self.assertEqual(set(test.wcb_id), set(veri.loc[veri.rol_k0 == "test", "wcb_id"]))
        self.assertFalse(set(test.wcb_id) & set(egitim.wcb_id))
        self.assertFalse(set(test.cumle) & set(egitim.cumle))
        self.assertFalse(set(test.toplanti) & set(egitim.toplanti))
        for ayar in ("k1", "k2", "k3", "k4", "rejim", "wcb_5768"):
            s = degerlendir.test_bolunmesi(veri, ayar)
            sutun = ayar if ayar.startswith("wcb_") else f"rol_{ayar}"
            self.assertEqual(set(s.wcb_id), set(veri.loc[veri[sutun] == "test", "wcb_id"]))

    def test_empty_and_invalid_test_labels_rejected(self):
        veri = pd.DataFrame(dict(wcb_id=[1], cumle=["Sentence."], durus=["invalid"], rol_k0=["test"]))
        with self.assertRaises(ValueError):
            degerlendir.test_bolunmesi(veri, "k0")
        veri.rol_k0 = "egitim"
        with self.assertRaises(ValueError):
            degerlendir.test_bolunmesi(veri, "k0")
        with self.assertRaises(ValueError):
            degerlendir.test_bolunmesi(veri, "unknown")

    def test_known_accuracy_and_four_class_macro_f1(self):
        sonuc = degerlendir.skorlar(ETIKETLER, ["hawkish", "hawkish", "neutral", "neutral"])
        self.assertEqual(sonuc["accuracy"], 0.5)
        self.assertAlmostEqual(sonuc["macro_f1"], 1 / 3)
        self.assertAlmostEqual(sonuc["weighted_f1"], 1 / 3)
        self.assertEqual(sonuc["siniflar"]["irrelevant"]["support"], 1)

    def test_each_sentence_scored_once_and_csv_matches_predictions(self):
        test = pd.DataFrame([
            dict(wcb_id=1, cumle="Inflation rose.", durus="hawkish", onceki="", sonraki=""),
            dict(wcb_id=2, cumle="Demand declined.", durus="dovish", onceki="", sonraki=""),
        ])
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(degerlendir, "sohbet", side_effect=lambda tok, p: p), \
             patch.object(degerlendir, "etiket_olasiliklari", side_effect=[
                 np.array([[0.7, 0.1, 0.1, 0.1]]), np.array([[0.1, 0.1, 0.7, 0.1]])]) as scorer:
            csv = Path(tmp) / "tahminler.csv"
            with contextlib.redirect_stdout(io.StringIO()):
                tahminler = degerlendir.tek_tek_degerlendir(test, "tok", "model", "yok", "k0", False, csv)
            self.assertEqual(tahminler, ["hawkish", "neutral"])
            self.assertEqual(scorer.call_count, 2)
            for call, row in zip(scorer.call_args_list, test.to_dict("records")):
                self.assertEqual(call.args, ("model", "tok", [girdi(row, "yok", "k0")]))
                self.assertEqual(call.kwargs, {"batch": 1})
            kayit = pd.read_csv(csv)
            self.assertEqual(kayit.tahmin.tolist(), tahminler)
            self.assertEqual(kayit.gercek.tolist(), test.durus.tolist())
            self.assertEqual(kayit.dogru.tolist(), [True, False])
            self.assertTrue(np.allclose(kayit[[f"p_{e}" for e in ETIKETLER]].sum(axis=1), 1))


if __name__ == "__main__":
    unittest.main()
