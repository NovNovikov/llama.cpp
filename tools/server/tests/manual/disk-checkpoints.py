#!/usr/bin/env python3
"""Offline HTTP integration for semantic/delta disk cache. Uses tiny synthetic GGUFs
from test-llama-archs. No dependency or model downloads. Files and logs isolated.
From the repository root, build the existing synthetic fixture generator:
    cmake -B build -DLLAMA_BUILD_TESTS=ON -DGGML_CUDA=OFF
    cmake --build build --target llama-server test-llama-archs -j2
    mkdir -p build/disk-fixtures
    build/bin/test-llama-archs --arch '^(llama|qwen35)$' --seed 7 --out build/disk-fixtures
    python tools/server/tests/manual/disk-checkpoints.py --server build/bin/llama-server \
      --fixtures build/disk-fixtures --out build/disk-checkpoints-results
`--out` must not exist. The fixture utility is part of this source tree; no network or
real model weights are used.
"""
# This suite isolates the mandatory S/F/L contract using a count cap below the
# optional future-assistant rolling snapshot threshold. The growing suites
# separately cover default unlimited retention and bounded prospective saves.
import argparse
import copy
import json
from pathlib import Path
import re
import socket
import struct
import subprocess
import time
import urllib.request

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--server', type=Path, required=True)
    ap.add_argument('--fixtures', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--donor-reference', action='store_true', help='Compare original donor batch-boundary behavior, not target requirements')
    a = ap.parse_args()
    a.server = a.server.resolve(); a.fixtures = a.fixtures.resolve(); a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    template = "{% for message in messages %}{% if message.role == 'system' %}SSSSS{% elif message.role == 'user' %}UUUUU{% elif message.role == 'assistant' %}AAAAA{% endif %}{{ message.content }}EEEEE{% endfor %}{% if add_generation_prompt %}AAAAA{% endif %}"
    (a.out/'template.jinja').write_text(template)
    (a.out/'different.jinja').write_text(template.replace('SSSSS', 'XXXXX'))
    for flag, expected in [(' --slot-save-auto','requires --slot-save-path'), (' --slot-save-incremental','requires --slot-save-auto')]:
        bad = subprocess.run([str(a.server), flag.strip()], capture_output=True, text=True, timeout=5)
        assert bad.returncode != 0 and expected in bad.stderr+bad.stdout, (flag, bad.returncode, bad.stderr, bad.stdout)

    conflicting = subprocess.run(
        [str(a.server), '--slot-save-path', str(a.out), '--slot-save-auto', '--cache-disk', str(a.out)],
        capture_output=True, text=True, timeout=5)
    assert conflicting.returncode != 0 and 'cannot be used together' in conflicting.stderr + conflicting.stdout

    class Server:
        def __init__(self, label, directory, model='qwen35-dense.gguf', *, auto=True, extra=(), fmt='template.jinja'):
            self.logpath = a.out/(label+'.log'); self.label = label; self.directory = a.out/directory
            self.directory.mkdir(exist_ok=True)
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0)); self.port = sock.getsockname()[1]
            self.cmd = [str(a.server),'-m',str(a.fixtures/model),'-ngl','0','-t','2','-c','256','-b','16','-ub','16','-np','1', '--cache-ram','0','--no-cache-idle-slots','--slot-save-path',str(self.directory),'--ctx-checkpoints','32','--checkpoint-min-step','0','--jinja','--chat-template-file',str(a.out/fmt),'--port',str(self.port)]
            if auto:
                self.cmd += ['--slot-save-auto','--slot-save-block','1','--slot-save-min-tokens','1','--slot-save-context-min-tokens','1','--slot-restore-min-tokens','1','--slot-save-idle-seconds','0','--slot-save-max-count','7']
            self.cmd += list(extra)
        def request(self, path, body=None):
            req = urllib.request.Request(f'http://127.0.0.1:{self.port}{path}', None if body is None else json.dumps(body).encode(), headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(req, timeout=30) as resp: return json.load(resp)
        def __enter__(self):
            self.file = self.logpath.open('w')
            self.proc = subprocess.Popen(self.cmd, stdout=self.file, stderr=self.file)
            try:
                for _ in range(300):
                    if self.proc.poll() is not None: raise RuntimeError(f'{self.label}: server exited: {self.logpath}')
                    try:
                        if self.request('/health')['status']=='ok': return self
                    except OSError: pass
                    time.sleep(.05)
                raise TimeoutError('server did not start')
            except BaseException:
                self.__exit__(None,None,None); raise
        def __exit__(self, *exc):
            self.proc.terminate()
            try: self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait()
            self.file.close()
        def chat(self, messages):
            r=self.request('/v1/chat/completions', {'messages':messages,'max_tokens':1,'temperature':0,'cache_prompt':True,'return_tokens':True})
            result=(r['timings']['cache_n'],r['timings']['prompt_n'],r['choices'][0]['message']['content'])
            assert result[0]==r['usage']['prompt_tokens_details']['cached_tokens'],r
            print(self.label,result,flush=True); return result
        def native(self, ids):
            r=self.request('/completion', {'prompt':ids,'n_predict':1,'temperature':0,'cache_prompt':True,'id_slot':0,'return_tokens':True})
            result=(r['timings']['cache_n'],r['timings']['prompt_n'],r['tokens'])
            print(self.label,result,flush=True); return result
        def log(self): return self.logpath.read_text(errors='replace')
        def snapshots(self):
            result=[]
            for p in self.directory.glob('auto-*.bin'):
                if not Path(str(p)+'.meta').is_file(): continue
                m=re.search(r'-(\d+)-(whole|delta-v2)\.bin$',p.name)
                if m: result.append((int(m[1]),m[2]))
            return sorted(result)
        def await_snapshots(self, expected, timeout=3):
            end=time.monotonic()+timeout
            while time.monotonic()<end:
                if self.snapshots()==expected: return
                time.sleep(.05)
            raise AssertionError((self.label, 'snapshots', self.snapshots(), expected, self.logpath))
        def disk(self, count):
            assert re.search(fr'accepted .* snapshot, reused {count} tokens from disk',self.log()), self.logpath

    messages=[{'role':'system','content':'abcde'*20}]
    for _ in range(8): messages += [{'role':'user','content':'fghij'*8},{'role':'assistant','content':'klmno'*9}]
    messages += [{'role':'user','content':'pqrst'*10}]
    # Expected TOKENS are not derived from server-reported checkpoint positions. The
    # synthetic test tokenizer consumes every 5 ASCII bytes as one token (32-bit
    # hash modulo vocabulary); template has one prefix and one suffix token each.
    # 22=system end; 32=first assistant start; 95=fifth historical assistant start;
    # 190=last historical assistant end. The older donor takes checkpoint before
    # the batch containing the fifth mark (85). Target must save exact 95. Terminal
    # assistant generation marker at token 202 is not historical content.
    fifth = 85 if a.donor_reference else 95
    marks = [(22,'whole'),(fifth,'whole'),(190,'whole')]
    with Server('01-seed', 'semantic') as s:
        cold=s.chat(messages); assert cold[:2]==(0,203)
        s.await_snapshots(marks)
    with Server('02-restart', 'semantic') as s:
        result=s.chat(messages); assert result==(190,13,cold[2]),result; s.disk(190)
        aux=[{'role':'system','content':'zzzzz'*20},{'role':'user','content':'vwxyz'*10}]
        result_aux=s.chat(aux); assert result_aux[0]==0,result_aux
        result_main=s.chat(messages); assert result_main[0] in ((190,203) if a.donor_reference else (190,)) and sum(result_main[:2])==203 and result_main[2]==cold[2],result_main; s.disk(result_main[0])
    # Divergence shortly before tip but after fifth checkpoint: longest saved state is fifth.
    branch=copy.deepcopy(messages); branch[16]['content']='ABCDE'*9
    with Server('03-branch','semantic') as s:
        br=s.chat(branch); assert br[:2]==(fifth,203-fifth),br; s.disk(fifth)
    with Server('04-disabled-cold','disabled',auto=False) as s:
        br0=s.chat(branch); assert br0==(0,203,br[2]); assert not s.snapshots()
    # Divergence from first user keeps system mark and not a longer non-matching state.
    early=copy.deepcopy(messages); early[1]['content']='ZZZZZ'*8
    with Server('05-system-only','semantic') as s:
        r=s.chat(early); assert r[:2]==(22,181),r; s.disk(22)
    # Both cache folder and prompt exist; no auto flag must skip indexed restore.
    with Server('06-disabled-existing','semantic',auto=False) as s:
        r=s.chat(messages); assert r==(0,203,cold[2]); assert 'auto-restore: accepted' not in s.log()
    # Changing rendered token prefix must reject cache before any state is applied.
    with Server('07-template','semantic',fmt='different.jinja') as s:
        r=s.chat(messages); assert r[0]==0,r
    with Server('08-model','semantic',model='llama-dense.gguf') as s:
        r=s.chat(messages); assert r[0]==0,r
    # Dense PART-capable models must receive the same semantic disk marks even
    # when their RAM rollback does not require recurrent/SWA checkpoints.
    if not a.donor_reference:
        with Server('08b-dense-marks','dense-marks',model='llama-dense.gguf') as s:
            dense_cold=s.chat(messages); assert dense_cold[:2]==(0,203); s.await_snapshots(marks)
        with Server('08c-dense-restart','dense-marks',model='llama-dense.gguf') as s:
            assert s.chat(messages)==(190,13,dense_cold[2]); s.disk(190)
    # Whole-only vs incremental restart. Dense model supports range; prompt changes
    # exercise exact equality by comparing the actual emitted token IDs after fresh
    # server start. Native prompt IDs avoid any ambiguity in tokenization.
    # Exclude role delimiters (including USER=21) in synthetic raw token ID prompts.
    ids=[32+i%50 for i in range(216)]
    for i,(length,reuse) in enumerate([(128,0),(200,128),(216,200)]):
        with Server(f'09-dense-{i}','incremental',model='llama-dense.gguf',extra=['--slot-save-incremental']) as s:
            result=s.native(ids[:length]); assert result[:2]==(reuse,length-reuse),result
            if reuse: s.disk(reuse)
            expected=[(128,'whole')]+([(200,'delta-v2')] if i>=1 else [])+([(216,'delta-v2')] if i>=2 else [])
            s.await_snapshots(expected)
    with Server('10-dense-cold','dense-cold',model='llama-dense.gguf',auto=False) as s:
        r=s.native(ids); assert r==(0,216,result[2]),r
    # Small count cap must allow newer writes, not just refuse when store fills.
    # A foreign Studio resume file does not belong to the automatic cache.
    (a.out/'quota').mkdir(); foreign=a.out/'quota'/'resume-studio.bin'; foreign.write_bytes(b'Studio data, not auto-cache')
    with Server('11-quota','quota',model='llama-dense.gguf',extra=['--slot-save-max-count','2']) as s:
        for i in range(4):
            distinct=[32+((k+13*i)%50) for k in range(128+i*10)]
            s.native(distinct)
            if i>=1:
                deadline=time.monotonic()+3
                while time.monotonic()<deadline and ((128+i*10,'whole') not in s.snapshots() or len(s.snapshots())>2): time.sleep(.05)
                assert (128+i*10,'whole') in s.snapshots(),s.snapshots()
                assert len(s.snapshots())<=2,s.snapshots()
        assert (158,'whole') in s.snapshots()
        assert (128,'whole') not in s.snapshots()
        if not a.donor_reference: assert foreign.read_bytes()==b'Studio data, not auto-cache'
    if not a.donor_reference:
        # Seed a genuine saved state of another model to simulate an older build's
        # different fingerprint, then fill a shared directory's one-entry cap.
        with Server('11b-old-namespace', 'shared-quota', extra=['--slot-save-max-count','1']) as s:
            s.native(ids[:128])
            s.await_snapshots([(128,'whole')])
        prior = {p.name: p.read_bytes() for p in (a.out/'shared-quota').glob('auto-*')}
        assert len(prior)==2, prior.keys()
        with Server('11c-new-namespace', 'shared-quota', model='llama-dense.gguf',
                    extra=['--slot-save-max-count','1']) as s:
            assert s.native(ids[:160])[:2]==(0,160)
        after = {p.name: p.read_bytes() for p in (a.out/'shared-quota').glob('auto-*')}
        assert prior==after, (prior.keys(), after.keys())

    if not a.donor_reference:
        # A context shift compacts the token list without producing its cold KV.
        # An explicit discard leaves room for the rest of the same generation,
        # so the test can reconstruct the exact apparent shifted prefix.
        shift_ids = [32 + (i % 50) for i in range(244)]
        with Server('11d-context-shift', 'shifted', model='llama-dense.gguf',
                    extra=['--context-shift']) as s:
            shifted = s.request('/completion', {'prompt': shift_ids, 'n_predict': 40,
                'temperature': 0, 'ignore_eos': True, 'n_keep': 4, 'n_discard': 70,
                'cache_prompt': True, 'return_tokens': True, 'id_slot': 0})
            assert len(shifted['tokens']) == 40, shifted
            shift_marks = re.findall(r'slot context shift, n_keep = (\d+), n_left = \d+, n_discard = (\d+)', s.log())
            assert len(shift_marks)==1, (shift_marks, s.logpath)
            keep, discard = map(int, shift_marks[0])
            tokens = shift_ids + shifted['tokens'][:-1]
            apparent = tokens[:keep] + tokens[keep+discard:] + [45]
        with Server('11e-shifted-restart', 'shifted', model='llama-dense.gguf',
                    extra=['--context-shift']) as s:
            a_shift = s.native(apparent)
            assert a_shift[:2]==(0,len(apparent)), a_shift
        with Server('11f-shifted-oracle', 'shifted-cold', model='llama-dense.gguf', auto=False,
                    extra=['--context-shift']) as s:
            assert s.native(apparent)==a_shift

    # Byte cap as distinct from entry cap. Keep the newest unit when an old
    # checkpoint would cross 1 MiB. Verify the total of all sidecar bytes too.
    with Server('12-byte-quota','byte-quota',model='llama-dense.gguf',extra=['--slot-save-max-mb','1']) as s:
        for i in range(5):
            distinct=[32+((k+9*i)%50) for k in range(172+i*10)]
            s.native(distinct)
            wanted=(172+i*10,'whole')
            deadline=time.monotonic()+3
            total=1024*1024+1
            while time.monotonic()<deadline:
                # The writer can rename a temporary or evict an old file
                # between readdir and stat. Count the published units, then
                # retry the measurement on a concurrent publication.
                try:
                    total=sum(f.stat().st_size for f in s.directory.glob('auto-*')
                              if f.suffix in {'.bin', '.meta', '.logits'})
                except FileNotFoundError:
                    time.sleep(.05)
                    continue
                if wanted in s.snapshots() and total <= 1024*1024: break
                time.sleep(.05)
            assert wanted in s.snapshots(),s.snapshots()
            assert total<=1024*1024,total
        assert (172,'whole') not in s.snapshots(),s.snapshots()
    # Interrupted payload writes: valid metadata but empty body must fall through
    # to another verified state or cold compute without corrupting model generation.
    with Server('13-torn-seed','torn') as s:
        s.chat(messages); s.await_snapshots(marks)
    for f in (a.out/'torn').glob('auto-*-190-whole.bin'): f.write_bytes(b'')
    with Server('14-torn-restore','torn') as s:
        r=s.chat(messages); assert r[0] in (0,22,fifth) and sum(r[:2])==203 and r[2]==cold[2],r
    if not a.donor_reference:
        # Re-evaluation repaired the rejected payload despite its still-valid sidecar.
        with Server('14b-healed-restart','torn') as s:
            assert s.chat(messages)==(190,13,cold[2]); s.disk(190)
        # Count cap=2 can accommodate a root+one delta, but must refuse a new
        # descendant that requires both ancestors. Previously-good chain survives.
        chain_flags=['--slot-save-incremental','--slot-save-max-count','2']
        with Server('15-chain-root','chain-quota',model='llama-dense.gguf',extra=chain_flags) as s:
            s.native(ids[:128]); s.await_snapshots([(128,'whole')])
        with Server('16-chain-parent','chain-quota',model='llama-dense.gguf',extra=chain_flags) as s:
            r=s.native(ids[:200]); assert r[:2]==(128,72); s.await_snapshots([(128,'whole'),(200,'delta-v2')])
        with Server('17-chain-refused','chain-quota',model='llama-dense.gguf',extra=chain_flags) as s:
            r=s.native(ids[:216]); assert r[:2]==(200,16); assert r[2]==result[2]
            # Allow idle flush to complete/refuse before testing the surviving chain.
            time.sleep(0.5); assert s.snapshots()==[(128,'whole'),(200,'delta-v2')],s.snapshots()
        with Server('18-chain-restart','chain-quota',model='llama-dense.gguf',extra=chain_flags) as s:
            r=s.native(ids[:216]); assert r[:2]==(200,16); s.disk(200); assert r[2]==result[2]
        # Same block hash, equal length, distinct tail tokens. One state file may
        # substitute another under its filename, but exact token verification must
        # never accept a mismatched tail (including in a chained delta parent).
        block_flags=['--slot-save-incremental','--slot-save-block','16']
        shared=ids[:80]; aa=shared+[11,12,13]; bb=shared+[41,42,43]
        with Server('19-overlap-root','overlap',model='llama-dense.gguf',extra=block_flags) as s:
            s.native(ids[:64]); s.await_snapshots([(64,'whole')])
        with Server('20-overlap-a','overlap',model='llama-dense.gguf',extra=block_flags) as s:
            assert s.native(aa)[:2]==(64,19); s.await_snapshots([(64,'whole'),(83,'delta-v2')])
        with Server('21-overlap-b','overlap',model='llama-dense.gguf',extra=block_flags) as s:
            assert s.native(bb)[:2]==(64,19); time.sleep(0.5)
        probe=aa+[7,8,9,10]
        with Server('22-overlap-restore','overlap',model='llama-dense.gguf',extra=block_flags) as s:
            r=s.native(probe); assert r[0] in (64,83) and sum(r[:2])==len(probe); s.disk(r[0]); overlap_tokens=r[2]
        with Server('23-overlap-cold','overlap-cold',model='llama-dense.gguf',auto=False) as s:
            assert s.native(probe)==(0,len(probe),overlap_tokens)
    if not a.donor_reference:
        # Keep a valid fingerprint/header, but replace only the serialized token
        # count with an absurd value. The small sidecar cannot contain it and
        # must be skipped before any allocation or attempt to read that state.
        with Server('25-malformed-seed','malformed') as s:
            s.chat(messages); s.await_snapshots(marks)
        meta, = (a.out/'malformed').glob('auto-*-190-whole.bin.meta')
        data=bytearray(meta.read_bytes()); off=len(data)-4*190-12
        assert struct.unpack_from('<I',data,off)==(190,)
        struct.pack_into('<I',data,off,1<<27); meta.write_bytes(data)
        with Server('26-malformed-restore','malformed') as s:
            r=s.chat(messages); assert r[0] in (0,22,fifth) and sum(r[:2])==203 and r[2]==cold[2],r
    print('PASS: semantic/checkpoint/restart/branch/aux/disabled/identity/delta/count+byte-quota/torn-state/chain-cap/overlap/malformed',flush=True)

if __name__ == "__main__":
    main()
