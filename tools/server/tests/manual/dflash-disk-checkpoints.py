#!/usr/bin/env python3
"""Offline real CPU DFlash and DFlash2 disk checkpoint regression.
Generate fixtures: PYTHONPATH=gguf-py python tools/server/tests/manual/dflash-fixtures.py --out build/dflash-fixtures
Run: python tools/server/tests/manual/dflash-disk-checkpoints.py --server build/bin/llama-server --fixtures build/dflash-fixtures --out build/dflash-disk-results
The baseline-only option proves active speculative inference without disk reuse.
"""
# This suite isolates the mandatory S/F/L contract using a count cap below the
# optional future-assistant rolling snapshot threshold. The growing suites
# separately cover default unlimited retention and bounded prospective saves.
import argparse
import copy
import ctypes
import ctypes.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import time
import urllib.request

TEMPLATE = "{% for message in messages %}{% if message.role == 'system' %}SSSSS{% elif message.role == 'user' %}UUUUU{% elif message.role == 'assistant' %}AAAAA{% endif %}{{ message.content }}EEEEE{% endfor %}{% if add_generation_prompt %}AAAAA{% endif %}"
DELIMITERS = [{'role':'user','delimiter':'UUUUU'}, {'role':'assistant','delimiter':'AAAAA','end_delimiter':'EEEEE'}]
MARKS = [22,95,190]

def messages():
    m=[{'role':'system','content':'abcde'*20}]
    for _ in range(8): m += [{'role':'user','content':'fghij'*8},{'role':'assistant','content':'klmno'*9}]
    return m+[{'role':'user','content':'pqrst'*10}]

def rendered(m):
    role={'system':'SSSSS','user':'UUUUU','assistant':'AAAAA'}
    return ''.join(role[z['role']]+z['content']+'EEEEE' for z in m)+'AAAAA'

class Server:
    def __init__(self,a,label,store,mode=None,auto=False,extra=()):
        self.out=a.out; self.label=label;self.mode=mode;self.logpath=a.out/(label+'.log');self.store=a.out/store
        self.store.mkdir(exist_ok=True)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));self.port=sock.getsockname()[1]
        self.cmd=[str(a.server),'-m',str(a.fixtures/'qwen3.gguf'),'-ngl','0','-t','2','-c','256','-b','16','-ub','16','-np','1','--no-cache-idle-slots','--cache-ram','0','--metrics','--port',str(self.port),'--jinja','--chat-template-file',str(a.out/'template.jinja')]
        if mode:self.cmd+=['--spec-type','draft-'+mode,'-md',str(a.fixtures/(mode+'.gguf')),'--spec-draft-n-max','7','--spec-draft-n-min','1','--spec-draft-ngl','0']
        if auto:self.cmd+=['--slot-save-path',str(self.store),'--slot-save-auto','--slot-save-block','1','--slot-save-min-tokens','1','--slot-save-context-min-tokens','1','--slot-restore-min-tokens','1','--slot-save-idle-seconds','0','--slot-save-max-count','7','--ctx-checkpoints','32','--checkpoint-min-step','0']
        self.cmd+=list(extra)
    def req(self,path,body=None):
        req=urllib.request.Request('http://127.0.0.1:'+str(self.port)+path,None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=30) as r:return r.read()
    def __enter__(self):
        self.logfile=self.logpath.open('w');self.proc=subprocess.Popen(self.cmd,stdout=self.logfile,stderr=self.logfile,env={**os.environ,'LLAMA_DFLASH_DEV':'0'})
        try:
            for _ in range(300):
                if self.proc.poll() is not None:raise RuntimeError(f'{self.label}: exited {self.proc.returncode}; see {self.logpath}')
                try:
                    if json.loads(self.req('/health'))['status']=='ok':return self
                except OSError:pass
                time.sleep(.05)
            raise TimeoutError(self.label)
        except BaseException:self.__exit__(None,None,None);raise
    def __exit__(self,*exc):
        self.proc.terminate()
        try:self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
        self.logfile.close()
    def metrics(self):
        m=self.req('/metrics').decode();return tuple(int(float(re.search(rf'^llamacpp:spec_decode_num_{name}_total (\S+)$',m,re.MULTILINE)[1])) for name in ('draft_tokens','accepted_tokens','drafts'))
    def native(self,msg,expect,cache=True):
        before=self.metrics() if self.mode else (0,0,0)
        r=json.loads(self.req('/completion',{'prompt':rendered(msg),'message_delimiters':DELIMITERS,'temperature':0,'top_k':1,'n_predict':24,'n_probs':3,'seed':42,'return_tokens':True,'cache_prompt':cache}))
        timing=r['timings'];counts=tuple(a-b for a,b in zip(self.metrics(),before)) if self.mode else (0,0,0)
        assert timing['cache_n']==expect and timing['prompt_n']==203-expect,(self.label,timing)
        assert r['tokens']==[57]*24,(self.label,r['tokens'])
        assert len(r['completion_probabilities'])==24
        if self.mode:assert counts[0]>0 and counts[1]>0 and counts[2]>0 and timing['draft_n']==counts[0] and timing['draft_n_accepted']==counts[1],(self.label,counts,timing)
        print(self.label,'reused=',expect,'draft/accepted/verifications=',counts,'first_logprob=',r['completion_probabilities'][0]['logprob'],flush=True)
        (self.out/(self.label+'-response.json')).write_text(json.dumps(r,indent=2))
        return r
    def chat(self,msg,expect,cache=True):
        before=self.metrics() if self.mode else (0,0,0)
        r=json.loads(self.req('/v1/chat/completions',{'messages':msg,'temperature':0,'top_k':1,'max_tokens':24,'logprobs':True,'top_logprobs':3,'seed':42,'cache_prompt':cache}))
        timing=r['timings'];counts=tuple(a-b for a,b in zip(self.metrics(),before)) if self.mode else (0,0,0)
        assert timing['cache_n']==expect and timing['prompt_n']==203-expect,(self.label,timing)
        assert r['choices'][0]['message']['content']=='39'*24
        probs=r['choices'][0]['logprobs']['content'];assert len(probs)==24
        if self.mode:assert counts[1]>0 and counts[2]>0 and timing['draft_n']==counts[0] and timing['draft_n_accepted']==counts[1],(self.label,counts,timing)
        print(self.label,'chat reused=',expect,'draft/accepted/verifications=',counts,'first_logprob=',probs[0]['logprob'],flush=True)
        (self.out/(self.label+'-response.json')).write_text(json.dumps(r,indent=2))
        # The synthetic test tokenizer displays tokens as hex IDs. Convert the
        # OpenAI-shaped token and top-logprob records to native response shape.
        def native(p):return {'id':int(p['token'],16),'logprob':p['logprob']}
        return {'tokens':[int(p['token'],16) for p in probs], 'completion_probabilities':[dict(native(p),top_logprobs=[native(z) for z in p['top_logprobs']]) for p in probs]}
    def marks(self):
        found={}
        for p in self.store.glob('auto-*.bin'):
            match=re.search(r'-(\d+)-(whole|delta-v2)\.bin$',p.name)
            if match and Path(str(p)+'.meta').is_file():found[int(match[1])]=p
        return found
    def wait_marks(self):
        until=time.monotonic()+3
        while time.monotonic()<until:
            if sorted(self.marks())==MARKS:return self.marks()
            time.sleep(.05)
        raise AssertionError((self.label,self.marks()))
    def disk(self,count):
        assert re.search(fr'accepted .* snapshot, reused {count} tokens from disk',self.logpath.read_text(errors='replace')),self.logpath

def same(a,b):
    assert a['tokens']==b['tokens']
    aa=a['completion_probabilities'];bb=b['completion_probabilities']
    delta=0.0
    for p,q in zip(aa,bb):
        assert p['id']==q['id']
        delta=max(delta,abs(p['logprob']-q['logprob']))
        x={z['id']:z['logprob'] for z in p['top_logprobs']};y={z['id']:z['logprob'] for z in q['top_logprobs']}
        assert x.keys()==y.keys(),(x,y)
        delta=max(delta,*[abs(x[k]-y[k]) for k in x])
    assert delta<1e-4,delta
    return delta

def envelope(path):
    with path.open('rb') as f:
        f.seek(-96,2); raw=f.read(96)
    magic,version,mode,layout,prefix,n,flags,target,draft,aux,*hashes=struct.unpack('<8sIIQQIIQQQQQQQ',raw)
    assert magic==b'LLMSPKV1' and version==1 and mode and layout and prefix and flags==0 and target and draft
    assert target+draft+aux+96==path.stat().st_size
    return n,target,draft,aux

def growing_regression(a):
    # Native token IDs of the synthetic five-byte role markers: S=19, U=21,
    # A=1, E=5. Simulate a live slot that extends its own generated answer,
    # or sees a normalized/edited transcript replacing that answer's IDs.
    for changed in (False,True):
        label='growing-normalized' if changed else 'growing-exact'
        prompt=[19]+[99]*20+[5]
        for _ in range(5):prompt += [21]+[40]*8+[5,1]+[109]*9+[5]
        prompt += [21]+[50]*10+[5,1]
        old_marks=[16,32]
        with Server(a,label,label,'dflash',True,extra=['--slot-save-block','16']) as s:
            observations=[]
            for i,last in enumerate((127,145,163)):
                before=s.metrics()
                r=json.loads(s.req('/completion',{'prompt':prompt,'message_delimiters':DELIMITERS,'temperature':0,'top_k':1,'n_predict':4,'n_probs':3,'return_tokens':True,'cache_prompt':True}));t=r['timings']
                reused=(0,140,158)[i] if changed else (0,143,161)[i]
                assert t['cache_n']==reused and t['prompt_n']==len(prompt)-reused,(label,i,t)
                counts=tuple(x-y for x,y in zip(s.metrics(),before))
                assert r['tokens']==[57]*4 and counts[1]>0 and counts[1]==t['draft_n_accepted'],(label,i,counts)
                old_marks.append(last);deadline=time.monotonic()+3
                while time.monotonic()<deadline and not set(old_marks)<=set(s.marks()):time.sleep(.05)
                assert set(old_marks)<=set(s.marks()),(label,i,s.marks())
                assert envelope(s.marks()[last])[0]==last
                if changed and i:
                    # DFlash has no unpaired host carry; a safe native trim may
                    # keep the deeper RAM prefix rather than load older disk KV.
                    assert 'accepted paired speculative state' not in s.logpath.read_text(errors='replace')
                observations.append((list(prompt),r))
                print(label,i,'prompt',len(prompt),'reused',reused,'last saved',last,'accepted',counts[1],flush=True)
                prompt += ([58]*4 if changed else r['tokens'])+[5,21]+[50]*10+[5,1]
        with Server(a,label+'-oracle',label+'-oracle','dflash') as oracle:
            for ids,actual in observations:
                expected=json.loads(oracle.req('/completion',{'prompt':ids,'message_delimiters':DELIMITERS,
                    'temperature':0,'top_k':1,'n_predict':4,'n_probs':3,'return_tokens':True,'cache_prompt':False}))
                same(actual,expected)

def swap_native_draft(dst,source):
    """Use a genuine different-type native draft payload (not fabricated state),
    but a valid outer checksum and the original metadata/identity. This tests
    the inner native refusal/rollback, after the outer validator succeeds.
    """
    lib=ctypes.util.find_library('xxhash')
    if not lib:raise RuntimeError('native-layout test requires local libxxhash')
    hash64=ctypes.CDLL(lib).XXH64
    hash64.argtypes=(ctypes.c_void_p,ctypes.c_size_t,ctypes.c_uint64); hash64.restype=ctypes.c_uint64
    def digest(raw):return hash64(raw,len(raw),0)
    a=dst.read_bytes();b=source.read_bytes();an,at,ad,aa=envelope(dst);bn,bt,bd,ba=envelope(source)
    assert an==bn and ad!=bd,(an,bn,ad,bd)
    new=b[bt:bt+bd];footer=bytearray(a[-96:]);struct.pack_into('<Q',footer,48,len(new));struct.pack_into('<Q',footer,72,digest(new));struct.pack_into('<Q',footer,88,digest(bytes(footer[:88])))
    dst.write_bytes(a[:at]+new+a[at+ad:at+ad+aa]+footer)
    envelope(dst)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--server',type=Path,required=True);ap.add_argument('--fixtures',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--baseline-only',action='store_true');ap.add_argument('--native-layout-refusal',action='store_true',help='also verify inner native refusal with a genuine different-type draft, requires local libxxhash');a=ap.parse_args()
    a.server=a.server.resolve();a.fixtures=a.fixtures.resolve();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'template.jinja').write_text(TEMPLATE)
    m=messages();branch=copy.deepcopy(m);branch[16]['content']='ABCDE'*9
    with Server(a,'cold-target','empty') as s:baseline=s.native(m,0,False)
    with Server(a,'cold-target-branch','empty') as s:baseline_branch=s.native(branch,0,False)
    assert abs(baseline['completion_probabilities'][0]['logprob']-baseline_branch['completion_probabilities'][0]['logprob'])>1e-6,'fixture not sensitive to branch'
    for mode in ('dflash','dflash2'):
        with Server(a,mode+'-cold','empty',mode) as s:print('max logprob delta cold spec',same(s.native(m,0,False),baseline),flush=True)
        with Server(a,mode+'-cold-chat','empty',mode) as s:print('max logprob delta cold chat',same(s.chat(m,0,False),baseline),flush=True)
        if a.baseline_only:continue
        with Server(a,mode+'-seed',mode,mode,True) as s:
            print('max logprob delta seed',same(s.chat(m,0),baseline),flush=True);marks=s.wait_marks()
        for n,file in marks.items():assert envelope(file)[0]==n,file
        with Server(a,mode+'-restart',mode,mode,True) as s:
            print('max logprob delta restart',same(s.native(m,190),baseline),flush=True);s.disk(190)
        with Server(a,mode+'-branch',mode,mode,True) as s:
            print('max logprob delta branch',same(s.native(branch,95),baseline_branch),flush=True);s.disk(95)
        # Remove every draft+aux+footer, leaving native target bytes and metadata
        # valid. A target-only state is not a sufficient speculative checkpoint.
        for p in (a.out/mode).glob('auto-*.bin'):
            _,target,_,_=envelope(p)
            with p.open('r+b') as f:f.truncate(target)
        with Server(a,mode+'-missing',mode,mode,True) as s:
            print('missing draft fallback delta',same(s.native(m,0),baseline),flush=True)
        # Corrupt only the draft payload in fresh snapshots, not metadata/target.
        # Use a separate cold collection so abandoned branch artifacts cannot
        # satisfy a supposedly corrupt restore via some healthy sibling.
        fresh=mode+'-corrupt-store'
        with Server(a,mode+'-corrupt-seed',fresh,mode,True) as s:
            same(s.native(m,0),baseline);files=s.wait_marks()
        for p in files.values():
            _,target,draft,_=envelope(p)
            with p.open('r+b') as f:
                off=target+draft//2;f.seek(off);old=f.read(1);f.seek(off);f.write(bytes([old[0]^0xff]))
        with Server(a,mode+'-corrupt',fresh,mode,True) as s:print('corrupt draft fallback delta',same(s.native(m,0),baseline),flush=True)
    if not a.baseline_only:growing_regression(a)
    if a.native_layout_refusal and not a.baseline_only:
        # Same target, same prompt, same non-quantized draft V, different draft
        # K tensor type. The source server itself must have generated and saved
        # valid states; the mismatched native key type is rejected by loader.
        with Server(a,'layout-seed','layout-base','dflash',True) as s:
            same(s.native(m,0),baseline);files=s.wait_marks()
        with Server(a,'layout-q8-seed','layout-q8','dflash',True,extra=['-ctkd','q8_0']) as s:
            same(s.native(m,0),baseline);different=s.wait_marks()
        # Copy intact cache for a separate test of failed disk restore while a
        # useful live sequence already exists. Only the longest tip is changed.
        shutil.copytree(a.out/'layout-base',a.out/'layout-hot')
        hot_tip=a.out/'layout-hot'/files[190].name;swap_native_draft(hot_tip,different[190])
        for n,p in files.items():swap_native_draft(p,different[n])
        with Server(a,'layout-refusal','layout-base','dflash',True) as s:
            print('native layout refusal fallback delta',same(s.native(m,0),baseline),flush=True)
            log=s.logpath.read_text(errors='replace')
            assert 'native target/draft/carry restore refused' in log,log
            assert 'mismatched key type' in log or 'incompatible key rotation' in log,log
        with Server(a,'layout-hot-rollback','layout-hot','dflash',True) as s:
            same(s.native(branch,95),baseline_branch)
            # The live branch shares exactly 180 target tokens with the original.
            # 190 would be a longer disk hit, but its genuine incompatible draft
            # must fail and restore the old live state instead of claiming 190.
            print('native hot rollback delta',same(s.native(m,180),baseline),flush=True)
            log=s.logpath.read_text(errors='replace')
            assert 'restored original live sequence' in log,log
    print('PASS',flush=True)
if __name__=='__main__':main()
