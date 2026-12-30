"""Ollama is a separate, un-fine-tuned baseline. No PEFT result is attributed to it."""
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from .metrics import LABELS

DEFAULT_HOST = 'http://127.0.0.1:11434'

def request_json(host, endpoint, payload=None, timeout=180):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    req = Request(host.rstrip('/') + endpoint, data=data,
                  headers={'Content-Type':'application/json'}, method='GET' if data is None else 'POST')
    try:
        with urlopen(req, timeout=timeout) as response: return json.load(response)
    except (OSError, HTTPError, URLError) as exc:
        raise RuntimeError(f'Ollama request failed: {exc}. Start ollama serve and create the model from Modelfile.') from exc

def parse_label(content):
    # Never turn an invalid answer into a correct-looking neutral prediction.
    candidate = content.strip().lower().rstrip('.').strip().strip('`').strip()
    candidate = candidate.rstrip('.').strip()
    return candidate if candidate in LABELS else 'invalid'

def classify(sentence, model='cbrt-gemma3-baseline', host=DEFAULT_HOST, previous='', following='', condition='none'):
    if condition == 'none': prompt = f'[TARGET] {sentence}'
    elif condition == 'read':
        prompt = f'[CONTEXT] {previous or "(none)"}\n[TARGET] {sentence}\n[CONTEXT] {following or "(none)"}'
    else: raise ValueError('Ollama baseline supports none or read context.')
    payload = dict(model=model, messages=[dict(role='user', content=prompt)], stream=False,
                   keep_alive='5m', options=dict(seed=0, temperature=0, top_k=1, num_ctx=2048, num_predict=16))
    response = request_json(host, '/api/chat', payload)
    raw = response.get('message', {}).get('content', '')
    return dict(prediction=parse_label(raw), raw_response=raw, response=response)

def unload(model, host=DEFAULT_HOST):
    request_json(host, '/api/generate', dict(model=model, keep_alive=0))
