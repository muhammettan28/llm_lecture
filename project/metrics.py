"""Metrics shared by archived replay and the separate Ollama experiment."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

LABELS = ['hawkish', 'dovish', 'neutral', 'irrelevant']

def summarize(truth, predicted):
    if len(truth) == 0 or len(truth) != len(predicted):
        raise ValueError('Truth and predictions must be nonempty and have equal lengths.')
    if not set(truth).issubset(LABELS):
        raise ValueError('Unknown true label.')
    report = classification_report(truth, predicted, labels=LABELS, output_dict=True, zero_division=0)
    invalid = sum(x not in LABELS for x in predicted)
    columns = LABELS + (['invalid'] if invalid else [])
    matrix = np.zeros((4, len(columns)), dtype=int)
    for actual, guess in zip(truth, predicted):
        matrix[LABELS.index(actual), columns.index(guess if guess in LABELS else 'invalid')] += 1
    return dict(n=len(truth), correct=int(sum(a == b for a, b in zip(truth, predicted))),
                accuracy=float(accuracy_score(truth, predicted)),
                macro_precision=float(report['macro avg']['precision']),
                macro_recall=float(report['macro avg']['recall']),
                macro_f1=float(f1_score(truth, predicted, labels=LABELS, average='macro', zero_division=0)),
                weighted_f1=float(f1_score(truth, predicted, labels=LABELS, average='weighted', zero_division=0)),
                invalid_predictions=invalid, per_class={label: report[label] for label in LABELS},
                confusion_matrix=dict(rows=LABELS, columns=columns, counts=matrix.tolist()))

def save_metrics(result, directory):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    (directory / 'metrics.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    cm = result['confusion_matrix']
    table = pd.DataFrame(cm['counts'], index=cm['rows'], columns=cm['columns'])
    table.index.name = 'true_label'
    table.to_csv(directory / 'confusion_matrix.csv')
    pd.DataFrame(result['per_class']).T.to_csv(directory / 'classification_report.csv', index_label='class')
    return directory

def print_metrics(result):
    print(f"\nSamples: {result['n']} | correct: {result['correct']} | invalid: {result['invalid_predictions']}")
    for name in ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_f1']:
        print(f'{name:18s} {result[name]:.6f}')
    print('\nClass          Precision  Recall     F1         Support')
    for label in LABELS:
        r = result['per_class'][label]
        print(f"{label:14s} {r['precision']:.4f}     {r['recall']:.4f}     {r['f1-score']:.4f}     {int(r['support'])}")
    print('\nConfusion matrix: rows=true, columns=predicted')
    cm = result['confusion_matrix']
    print(pd.DataFrame(cm['counts'], index=cm['rows'], columns=cm['columns']).to_string())
