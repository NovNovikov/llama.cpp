#!/usr/bin/env python3
"""Offline aLoRA -> rejected global request -> shutdown/restart disk-cache QA.

Build test-llama-archs and llama-server; use its tiny llama-dense.gguf.
Run with PYTHONPATH=gguf-py and the same NumPy requirement as the MTP fixtures.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request

from gguf import GGUFReader, GGUFValueType, GGUFWriter
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    target = GGUFReader(args.model)
    weight = next(t for t in target.tensors if t.name == 'blk.0.attn_q.weight')
    n_in, n_out = map(int, weight.shape[:2])
    assert np.prod(weight.shape[2:]) == 1, weight.shape
    vocab = len(target.fields['tokenizer.ggml.tokens'].contents())
    assert vocab > 100
    invocation = 97

    # Synthetic rank-4 aLoRA only for a weight consulted by the target.
    alora = args.out / 'alora.gguf'
    lora = args.out / 'standard-lora.gguf'
    for path in (alora, lora):
        w = GGUFWriter(path, 'llama')
        w.add_type('adapter')
        w.add_string('adapter.type', 'lora')
        w.add_float32('adapter.lora.alpha', 4.0)
        if path == alora:
            w.add_key_value('adapter.alora.invocation_tokens', [invocation], GGUFValueType.ARRAY, GGUFValueType.UINT32)
        rng = np.random.default_rng(42)
        w.add_tensor(weight.name + '.lora_a', rng.normal(0, .1, (4, n_in)).astype(np.float32))
        w.add_tensor(weight.name + '.lora_b', rng.normal(0, .1, (n_out, 4)).astype(np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @contextmanager
    def server(label, store, auto=True, active_alora=False):
        adapter = alora if active_alora else lora
        store.mkdir(exist_ok=True)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        cmd = [str(args.server.resolve()), '-m', str(args.model.resolve()), '--lora', str(adapter.resolve()),
               '-ngl', '0', '-t', '1', '-np', '1', '-c', '256', '-b', '16', '-ub', '16',
               '--port', str(port), '--cache-ram', '0', '--no-cache-idle-slots', '--log-verbosity', '5']
        if not active_alora:
            cmd += ['--lora-scaled', str(alora.resolve()) + ':0']
        if auto:
            cmd += ['--slot-save-path', str(store.resolve()), '--slot-save-auto', '--slot-save-block', '1',
                    '--slot-save-min-tokens', '1', '--slot-save-context-min-tokens', '1',
                    '--slot-restore-min-tokens', '1', '--slot-save-idle-seconds', '0']

        def request(route, payload=None):
            data = None if payload is None else json.dumps(payload).encode()
            req = urllib.request.Request(f'http://127.0.0.1:{port}{route}', data=data,
                                         headers={'Content-Type': 'application/json'})
            with opener.open(req, timeout=15) as result:
                return json.load(result)

        with (args.out / f'{label}.log').open('w') as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=log)
            try:
                for _ in range(160):
                    assert proc.poll() is None, (label, proc.returncode)
                    try:
                        if request('/health')['status'] == 'ok':
                            break
                    except OSError:
                        time.sleep(.05)
                else:
                    raise RuntimeError(f'{label}: health timeout')
                yield request
            finally:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=10)
                assert proc.returncode == 0, (label, proc.returncode)

    prompt = [invocation] + [10 + i % 45 for i in range(149)]
    base = dict(n_predict=1, temperature=0, cache_prompt=True, return_tokens=True, id_slot=0)
    tainted = args.out / 'tainted'
    for active, label in ((True, 'global-alora'), (False, 'per-request-alora')):
        store = tainted / label
        tainted.mkdir(exist_ok=True)
        with server('01-' + label + '-then-invalid', store, active_alora=active) as request:
            local = [{'id': 0 if active else 1, 'scale': .5}]
            delayed = prompt[:90] + [invocation] + prompt[90:]
            response = request('/completion', dict(base, prompt=delayed, lora=local))
            assert response['timings']['prompt_n'] == len(delayed) and response['timings']['predicted_n'] == 1
            try:
                request('/completion', dict(base, prompt=prompt + [vocab + 100]))
            except urllib.error.HTTPError as err:
                assert err.code == 400
                assert 'Prompt contains invalid tokens' in err.read().decode(), 'failure must reach slot validation'
            else:
                raise AssertionError('invalid token accepted')
        log = (args.out / f'01-{label}-then-invalid.log').read_text(errors='replace')
        assert 'activated starting at 90' in log, log
        if active:
            assert 'auto disk checkpoints disabled: active aLoRA' in log
        assert not list(store.glob('auto-*.bin')), 'rejected global request must not relabel old aLoRA bytes'

        with server('02-restart-' + label, store, active_alora=active) as request:
            actual = request('/completion', dict(base, prompt=prompt + [55]))
            assert actual['timings']['cache_n'] == 0
    assert not list((tainted / 'global-alora').glob('auto-*.bin')), 'active global aLoRA must not persist states'

    incoming = prompt + [55]
    with server('03-cold-oracle', args.out / 'oracle', auto=False) as request:
        cold = request('/completion', dict(base, prompt=incoming))

    # Ordinary global LoRA remains eligible, with a second, inactive aLoRA loaded.
    clean = args.out / 'clean'
    with server('04-valid-global-lora', clean) as request:
        assert request('/completion', dict(base, prompt=prompt))['timings']['cache_n'] == 0
    assert len(list(clean.glob('auto-*.bin'))) == 1
    with server('05-valid-global-lora-restart', clean) as request:
        warm = request('/completion', dict(base, prompt=incoming))
        assert warm['timings']['cache_n'] == len(prompt), warm['timings']
        assert warm['tokens'] == cold['tokens']
    print('PASS: global/per-request aLoRA generates but cannot relabel a disk state; ordinary LoRA saves and restarts')


if __name__ == '__main__':
    main()
