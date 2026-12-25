#!/usr/bin/env python3
"""Offline HTTP regression for a last-user edit after a long DFlash2 answer.

Generate the tiny synthetic weights with dflash-fixtures.py, then run:
python tools/server/tests/manual/dflash-swa-edit-checkpoints.py \
    --server build/bin/llama-server --fixtures build/dflash-fixtures --out build/swa-edit
"""
import argparse
import copy
import json
import os
from pathlib import Path
import runpy
import shutil
import time

base = runpy.run_path(str(Path(__file__).with_name('dflash-disk-checkpoints.py')))
Server, TEMPLATE, envelope = (base[k] for k in ('Server', 'TEMPLATE', 'envelope'))


def message(role, text, n):
    return {'role': role, 'content': text*n}


def wait_for_mark(server, depth):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        marks = server.marks()
        if depth in marks:
            assert envelope(marks[depth])[0] == depth
            return marks
        time.sleep(.025)
    raise AssertionError((server.label, depth, server.marks()))


def request(server, messages, n, cache=True):
    # No conversation-id header: this is the ordinary OpenAI-compatible chat
    # entrypoint, and slot selection is based on actual common prefix.
    r = json.loads(server.req('/v1/chat/completions', {
        'messages': messages, 'temperature': 0, 'top_k': 1,
        'max_tokens': n, 'ignore_eos': True, 'logprobs': True,
        'top_logprobs': 3, 'seed': 7, 'cache_prompt': cache,
    }))
    t = r['timings']
    expected = sum(2 + len(m['content'])//5 for m in messages) + 1
    assert t['cache_n'] + t['prompt_n'] == expected, t
    p = r['choices'][0]['logprobs']['content']
    assert len(p) == n
    assert t['draft_n_accepted'] > 0, t
    print(server.label, 'length', expected, 'reused', t['cache_n'],
          'evaluated', t['prompt_n'], 'accepted', t['draft_n_accepted'], flush=True)
    return t, p


def check_parity(a, b):
    for p, q in zip(a, b):
        assert p['token'] == q['token'], (p, q)
        assert abs(p['logprob'] - q['logprob']) < 1e-3, (p, q)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--server', required=True, type=Path)
    parser.add_argument('--fixtures', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--large-block', action='store_true', help='also reproduce block=4096 and a shortened last user')
    a = parser.parse_args()
    a.server, a.fixtures, a.out = a.server.resolve(), a.fixtures.resolve(), a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out/'template.jinja').write_text(TEMPLATE)
    os.environ['LLAMA_SERVER_GEN_CHECKPOINT_EVERY'] = '16'

    def server(label, store='cache', auto=True, extra=(), ctx='2048', batch='24'):
        s = Server(a, label, store, 'dflash2', auto, ['--slot-save-max-count', '0', *extra])
        for flag, value in [('-m', str(a.fixtures/'granite.gguf')), ('-c', ctx),
                            ('-t', '1'), ('-b', batch), ('-ub', batch)]:
            s.cmd[s.cmd.index(flag)+1] = value
        if auto:
            s.cmd[s.cmd.index('--ctx-checkpoints')+1] = '3'
        else:
            s.cmd += ['--ctx-checkpoints', '3', '--checkpoint-min-step', '0']
        return s

    seed = [message('system', 'abcde', 60)]
    for j in range(7):
        seed += [message('user', 'fghij', 12+j), message('assistant', 'klmno', 15+j)]
    seed += [message('user', 'pqrst', 30)]
    grown = seed + [message('assistant', 'vwxyz', 100), message('user', 'lmnop', 24)]
    edited = copy.deepcopy(grown)
    edited[-1]['content'] = 'ABCDE'*24

    with server('cold', 'cold', False) as s:
        _, grown_oracle = request(s, grown, 4, False)
        _, edit_oracle = request(s, edited, 4, False)

    for count in (0, 3):
        store = 'cache-'+str(count)
        with server('live-'+str(count), store, extra=['--slot-save-max-count', str(count)]) as s:
            t, _ = request(s, seed, 8)
            assert t['cache_n'] == 0
            wait_for_mark(s, 321)
            if count == 0:
                assert set(wait_for_mark(s, 353)) == {62, 142, 321, 353}
            else:
                assert set(s.marks()) == {62, 142, 321}
            t, p = request(s, grown, 540)
            assert t['cache_n'] == 354 and t['prompt_n'] == 128, t
            assert t['draft_n_accepted'] > 400, t
            check_parity(p[:4], grown_oracle)
            marks = wait_for_mark(s, 455)
            assert 62 in marks and any(62 < depth <= 178 for depth in marks), marks
            if count:
                assert len(marks) <= count, marks
            # Preserve the store before the very first edit, so the restart
            # cannot accidentally benefit from a later edited prospective mark.
            shutil.copytree(s.store, a.out/(store+'-preedit'))
            # The three recent RAM checkpoints are all newer than the edit.
            # L must already be on disk BEFORE the edit, not written by it.
            t, p = request(s, edited, 4)
            assert t['cache_n'] == 455 and t['prompt_n'] == 27, t
            check_parity(p, edit_oracle)
            s.disk(455)
        with server('restart-'+str(count), store+'-preedit', extra=['--slot-save-max-count', str(count)]) as s:
            t, p = request(s, edited, 4)
            assert t['cache_n'] == 455 and t['prompt_n'] == 27, t
            check_parity(p, edit_oracle)
            s.disk(455)
        if count == 0:
            with server('same-prompt-restart', store+'-preedit') as s:
                t, p = request(s, edited, 4)
                assert t['cache_n'] == 481 and t['prompt_n'] == 1, t
                check_parity(p, edit_oracle)

    # A refused write must not repeatedly discard perfectly usable RAM.
    # Run as an ordinary account; root can write even chmod(0500).
    if os.name == 'posix' and os.geteuid() != 0:
        with server('read-only', 'read-only') as s:
            s.store.chmod(0o500)
            try:
                request(s, seed, 4)
                for _ in range(2):
                    t, _ = request(s, seed, 4)
                    assert t['cache_n'] == 353 and t['prompt_n'] == 1, t
                    assert not s.marks()
            finally:
                s.store.chmod(0o700)
    # F moves behind the warm prefix. Default unlimited retention preserves
    # earlier L's for a progressively newer historical fallback. At count=3
    # retaining an older F is preferable to a costly forced replay each turn.
    rolling_oracle = None
    for count, max_mb in ((0, 0), (3, 0), (8, 0), (0, 8)):
        m = list(seed)
        old_length = old_anchor = 0
        with server(f'rolling-{count}-{max_mb}', f'rolling-{count}-{max_mb}',
                    extra=['--slot-save-max-count', str(count), '--slot-save-max-mb', str(max_mb)]) as s:
            for j in range(13):
                t, _ = request(s, m, 4)
                length = t['cache_n']+t['prompt_n']
                assert t['cache_n'] == old_length, (j, t)
                hist = []
                pos = 0
                for item in m[:-1]:
                    end = pos+2+len(item['content'])//5
                    if item['role'] == 'assistant':
                        hist.append((pos, end))
                    pos = end
                fifth, last = hist[-5][0], hist[-1][1]
                marks = wait_for_mark(s, last)
                anchor = max(n for n in marks if n <= fifth)
                assert 62 in marks and anchor >= old_anchor and anchor > 62, marks
                if count:
                    assert len(marks) <= count, marks
                if max_mb:
                    assert sum(p.stat().st_size for p in s.store.iterdir() if p.is_file()) <= max_mb*1024*1024
                if count == 0 and max_mb == 0 and j >= 5:
                    assert fifth in marks, (j, fifth, marks)
                old_length, old_anchor = length, anchor
                m += [message('assistant', 'fghij', 28+j), message('user', 'klmno', 30+j)]
            if not count and not max_mb:
                assert old_anchor > 142, old_anchor
        # Actually edit the fifth assistant turn and prove the selected disk
        # depth and cold output parity, not merely the existence of files.
        edit_f = copy.deepcopy(m[:-2])
        idx = [i for i, item in enumerate(edit_f) if item['role'] == 'assistant'][-5]
        edit_f[idx]['content'] = 'ABCDE'*(len(edit_f[idx]['content'])//5)
        if rolling_oracle is None:
            with server('rolling-cold', 'rolling-cold', False) as s:
                _, rolling_oracle = request(s, edit_f, 4, False)
        with server(f'rolling-edit-{count}-{max_mb}', f'rolling-{count}-{max_mb}',
                    extra=['--slot-save-max-count', str(count), '--slot-save-max-mb', str(max_mb)]) as s:
            t, p = request(s, edit_f, 4)
            assert t['cache_n'] == old_anchor, (fifth, old_anchor, t)
            check_parity(p, rolling_oracle)
            s.disk(old_anchor)

    if a.large_block:
        large = [message('system', 'abcde', 4280), message('user', 'pqrst', 200)]
        continued = large + [message('assistant', 'fghij', 800)]
        for i in range(5):
            continued += [message('user', 'fghij', 80+i), message('assistant', 'klmno', 260+5*i)]
        continued += [message('user', 'pqrst', 720)]
        shortened = continued[:-1] + [message('user', 'ABCDE', 6)]
        extra = ['--slot-save-block', '4096', '--slot-save-context-min-tokens', '4096',
                 '--slot-save-min-tokens', '4096', '--slot-restore-min-tokens', '4096']
        with server('large-cold', 'large-oracle', False, ctx='16384', batch='128') as s:
            _, cold = request(s, shortened, 4, False)
        with server('large', 'large', extra=extra, ctx='16384', batch='128') as s:
            request(s, large, 8)
            wait_for_mark(s, 4096)
            t, _ = request(s, continued, 760)
            assert t['cache_n'] == 4485 and t['draft_n_accepted'] > 500, t
            wait_for_mark(s, 7066)
            t, p = request(s, shortened, 4)
            assert t['cache_n'] == 7066 and t['prompt_n'] == 9, t
            check_parity(p, cold)
            s.disk(7066)
    print('PASS')


if __name__ == '__main__':
    main()
