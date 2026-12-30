"""GPU gerektirmeden inference yükleme yolundaki bellek regresyonunu denetle."""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import inference


class InferenceTests(unittest.TestCase):
    def test_bf16_weights_preserved_and_cache_disabled(self):
        for name in ("google/gemma-3-4b-it", "google/gemma-3-12b-it"):
            with self.subTest(model=name):
                model = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
                model.config = SimpleNamespace(use_cache=True)
                args = SimpleNamespace(model=name, adaptor=Path("adaptor"),
                                       cumle="Inflation increased.", kosul="yok", istem_goster=False)

                def load_adapter(base, path, **kwargs):
                    self.assertIs(base, model)
                    self.assertEqual(base.weight.dtype, torch.bfloat16)
                    self.assertFalse(base.config.use_cache)
                    self.assertFalse(kwargs["is_trainable"])
                    self.assertFalse(kwargs["autocast_adapter_dtype"])
                    return base

                with patch.object(inference, "argumanlar", return_value=args), \
                     patch.object(inference, "istem_olustur", return_value="prompt"), \
                     patch("torch.cuda.is_available", return_value=True), \
                     patch("egit_qlora.model_yukle", return_value=("tokenizer", model)), \
                     patch("peft.prepare_model_for_kbit_training", side_effect=AssertionError("fp32 training preparation")), \
                     patch("peft.PeftModel.from_pretrained", side_effect=load_adapter), \
                     patch.object(inference, "sohbet", return_value="chat prompt"), \
                     patch.object(inference, "etiket_olasiliklari", return_value=np.array([[0.7, 0.1, 0.15, 0.05]])):
                    output = io.StringIO()
                    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
                        inference.main()
                    result = json.loads(output.getvalue())
                    self.assertEqual(result["tahmin"], "hawkish")
                    self.assertAlmostEqual(sum(result["olasiliklar"].values()), 1.0)


if __name__ == "__main__":
    unittest.main()
