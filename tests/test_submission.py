"""Portable checks for metrics, held-out data, model pins, and the API boundary."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'deneyler/src'))
from project.metrics import LABELS, summarize
from project.ollama_backend import classify, parse_label
from model_revisions import revision


class MetricsTests(unittest.TestCase):
    def test_perfect_four_class_prediction(self):
        result = summarize(LABELS, LABELS)
        self.assertEqual(result['accuracy'], 1)
        self.assertEqual(result['macro_f1'], 1)
        self.assertEqual(result['confusion_matrix']['counts'],
                         [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])

    def test_invalid_answer_is_an_error_and_remains_visible(self):
        result = summarize(['neutral','hawkish'], ['invalid','hawkish'])
        self.assertEqual(result['accuracy'], .5)
        self.assertEqual(result['invalid_predictions'], 1)
        self.assertEqual(result['confusion_matrix']['columns'][-1], 'invalid')
        self.assertEqual(result['confusion_matrix']['counts'][2][-1], 1)
        self.assertEqual(result['per_class']['neutral']['recall'], 0)
        self.assertEqual(result['macro_f1'], .25)

    def test_all_four_classes_contribute_even_if_absent(self):
        self.assertEqual(summarize(['hawkish'], ['hawkish'])['macro_f1'], .25)

    def test_bad_inputs_fail(self):
        for truth, predicted in [([],[]), (['hawkish'],[]), (['typo'],['neutral'])]:
            with self.subTest(truth=truth, predicted=predicted):
                with self.assertRaises(ValueError): summarize(truth,predicted)


class ArchiveTests(unittest.TestCase):
    def test_saved_predictions_match_the_same_held_out_examples(self):
        data = pd.read_parquet(ROOT/'deneyler/veri/cumleler.parquet')
        test = data[data.rol_k0=='test'].set_index('wcb_id')
        self.assertEqual(len(test),200)
        for size in ['4b','12b']:
            with self.subTest(size=size):
                folder=ROOT/f'deneyler/degerlendirme/gemma-3-{size}-it/yok/k0'
                frame=pd.read_csv(folder/'tahminler.csv')
                self.assertFalse(frame.wcb_id.duplicated().any())
                self.assertEqual(set(frame.wcb_id),set(test.index))
                self.assertEqual(frame.gercek.tolist(),test.loc[frame.wcb_id].durus.tolist())
                expected=json.loads((folder/'metrikler.json').read_text())
                result=summarize(frame.gercek.tolist(),frame.tahmin.tolist())
                for metric in ['accuracy','macro_f1','weighted_f1']:
                    self.assertAlmostEqual(result[metric],expected[metric],places=12)

    def test_research_models_resolve_immutable_commits(self):
        for item in json.loads((ROOT/'config/models.json').read_text()).values():
            self.assertRegex(revision(item['repository']),r'^[0-9a-f]{40}$')
        with self.assertRaises(ValueError): revision('unrecorded/model')


class OllamaBoundaryTests(unittest.TestCase):
    def test_strict_label_parsing(self):
        self.assertEqual(parse_label(' `HAWKISH`. '),'hawkish')
        self.assertEqual(parse_label('neutral'),'neutral')
        self.assertEqual(parse_label('This sentence is hawkish.'),'invalid')
        self.assertEqual(parse_label(''),'invalid')

    @patch('project.ollama_backend.request_json')
    def test_no_gold_label_sent_to_model_and_seed_is_fixed(self, request):
        request.return_value={'message':{'content':'hawkish'}}
        result=classify('Inflation increased.')
        host, endpoint, payload=request.call_args.args
        self.assertEqual(endpoint,'/api/chat')
        self.assertEqual(payload['messages'],[{'role':'user','content':'[TARGET] Inflation increased.'}])
        self.assertEqual(payload['options']['seed'],0)
        self.assertEqual(payload['options']['temperature'],0)
        self.assertFalse(payload['stream'])
        self.assertEqual(result['prediction'],'hawkish')

    @patch('project.ollama_backend.request_json')
    def test_read_context_and_raw_invalid_answer_preserved(self, request):
        request.return_value={'message':{'content':'I cannot decide'}}
        result=classify('target',previous='before',following='after',condition='read')
        prompt=request.call_args.args[2]['messages'][0]['content']
        self.assertEqual(prompt,'[CONTEXT] before\n[TARGET] target\n[CONTEXT] after')
        self.assertEqual(result['prediction'],'invalid')
        self.assertEqual(result['raw_response'],'I cannot decide')


if __name__=='__main__': unittest.main()
