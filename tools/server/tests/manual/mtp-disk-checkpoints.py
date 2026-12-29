#!/usr/bin/env python3
"""Synthetic MTP HTTP regression, separate-draft and Gemma shared-KV modes.
From the repository root, build tiny fixtures and run without internet or real weights:

    cmake -B build -DLLAMA_BUILD_TESTS=ON -DGGML_CUDA=OFF
    cmake --build build --target llama-server test-llama-archs -j2
    mkdir -p build/mtp-fixtures
    build/bin/test-llama-archs --arch '^(qwen35|gemma4)$' --seed 7 --out build/mtp-fixtures
    PYTHONPATH=gguf-py python tools/server/tests/manual/mtp-qwen-fixture.py \
      build/mtp-fixtures/qwen35-dense.gguf build/mtp-fixtures/qwen35-mtp.gguf
    PYTHONPATH=gguf-py python tools/server/tests/manual/mtp-gemma-assistant-fixture.py \
      build/mtp-fixtures/gemma4-dense.gguf build/mtp-fixtures/gemma4-assistant.gguf --token 49 --sign -1
    python tools/server/tests/manual/mtp-disk-checkpoints.py --server build/bin/llama-server \
      --model build/mtp-fixtures/qwen35-mtp.gguf --out build/mtp-qwen-http
    python tools/server/tests/manual/mtp-disk-checkpoints.py --server build/bin/llama-server \
      --model build/mtp-fixtures/gemma4-dense.gguf --draft build/mtp-fixtures/gemma4-assistant.gguf \
      --zero-aux-ok --out build/mtp-gemma-http

Target weights are not altered. Draft output heads are deliberately aligned to
one frequently generated token so acceptance is exercised on synthetic weights.
The Gemma auxiliary prompt has no such token and may accept zero; all main,
branch and system cases require positive draft acceptance. --out must not exist.
Fixture hashes from the reproduced Unsloth b13171 CPU run (metadata may differ on other builds):
qwen35-dense.gguf: aa7d7aff3a55b69d93951976a758cb30e67a04ea1e7dd479288c4fc36e937f2d
qwen35-mtp.gguf: 2973a637e87932113a5fe55307b3b624cef981dce393e9e4b38aaf6cb7062292
Gemma4 target: f20b0141bced11c8a3e68510b1e5ab9af3ee30fb0d32d188faf2d41c8612ddeb
Gemma4 assistant: 4a23d62bae05a3aa7da20fa4190d38dd61fccff4f999f20f50adae584c70d51d
"""
# This suite isolates the mandatory S/F/L contract using a count cap below the
# optional future-assistant rolling snapshot threshold. The growing suites
# separately cover default unlimited retention and bounded prospective saves.
import argparse, copy, json, os, pathlib, re, shutil, socket, subprocess, time, urllib.request

def main():
    p=argparse.ArgumentParser(); p.add_argument('--server',type=pathlib.Path,required=True);p.add_argument('--model',type=pathlib.Path,required=True);p.add_argument('--draft',type=pathlib.Path);p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--allow-zero-accept',action='store_true');p.add_argument('--zero-aux-ok',action='store_true'); p.add_argument('--incall',action='store_true',
        help='exercise a nonzero draft segment with LLAMA_SERVER_CKPT_INCALL=1 on separate-draft MTP'); a=p.parse_args()
    if a.incall:
        assert not a.draft, '--incall requires separate draft KV (Qwen)'
        os.environ['LLAMA_SERVER_CKPT_INCALL'] = '1'
    root=a.out.resolve();root.mkdir(parents=True,exist_ok=False)
    template=root/'template.jinja';template.write_text("{% for message in messages %}{% if message.role == 'system' %}SSSSS{% elif message.role == 'user' %}UUUUU{% elif message.role == 'assistant' %}AAAAA{% endif %}{{ message.content }}EEEEE{% endfor %}{% if add_generation_prompt %}AAAAA{% endif %}")
    messages=[{'role':'system','content':'abcde'*20}]
    for _ in range(8): messages += [{'role':'user','content':'fghij'*8},{'role':'assistant','content':'klmno'*9}]
    messages += [{'role':'user','content':'pqrst'*10}]
    branch=copy.deepcopy(messages);branch[16]['content']='ABCDE'*9
    early=copy.deepcopy(messages);early[1]['content']='ZZZZZ'*8
    aux=[{'role':'system','content':'zzzzz'*20},{'role':'user','content':'vwxyz'*10}]
    prompts={'main':messages,'branch':branch,'early':early,'aux':aux};lengths={'main':203,'branch':203,'early':203,'aux':35}
    class Server:
        def __init__(self,label,cache,auto=True,spec=True):
            self.label=label;self.directory=root/cache;self.directory.mkdir(exist_ok=True);self.auto=auto;self.spec=spec
            with socket.socket() as sock:sock.bind(('127.0.0.1',0));self.port=sock.getsockname()[1]
            self.logpath=root/(label+'.log');self.cmd=[str(a.server.resolve()),'-m',str(a.model.resolve()),'-ngl','0','-ngld','0','-t','1','-c','256','-b','16','-ub','16','-np','1','--cache-ram','0','--no-cache-idle-slots','--ctx-checkpoints','32','--checkpoint-min-step','0','--jinja','--chat-template-file',str(template),'--port',str(self.port)]
            if a.incall:
                self.cmd[self.cmd.index('-b')+1] = '96'
                self.cmd += ['--log-verbosity', '5']
            if spec:
                self.cmd+=['--spec-type','draft-mtp','--spec-draft-n-max','3']
                if a.draft:self.cmd+=['-md',str(a.draft.resolve())]
            if auto:self.cmd+=['--slot-save-path',str(self.directory),'--slot-save-auto','--slot-save-block','1','--slot-save-min-tokens','1','--slot-save-context-min-tokens','1','--slot-restore-min-tokens','1','--slot-save-idle-seconds','0','--slot-save-max-count','7']
        def req(self,path,body=None):
            q=urllib.request.Request('http://127.0.0.1:'+str(self.port)+path,None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'});return json.load(urllib.request.urlopen(q,timeout=30))
        def __enter__(self):
            self.file=self.logpath.open('w');self.proc=subprocess.Popen(self.cmd,stdout=self.file,stderr=self.file)
            try:
                for _ in range(200):
                    if self.proc.poll() is not None:raise RuntimeError(('server exited',self.label,self.proc.returncode,self.logpath))
                    try:
                        if self.req('/health')['status']=='ok':return self
                    except OSError:pass
                    time.sleep(.05)
                raise TimeoutError(self.label)
            except BaseException:self.__exit__(None,None,None);raise
        def __exit__(self,*args):
            self.proc.terminate()
            try:self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
            self.file.close()
        def chat(self,key,cache=True):
            r=self.req('/v1/chat/completions',{'messages':prompts[key],'max_tokens':32,'temperature':0.0,'top_k':1,'ignore_eos':True,'cache_prompt':cache,'seed':7,'return_tokens':True}); t=r['timings']; out=r['choices'][0]['message']['content']; assert t['cache_n']+t['prompt_n']==lengths[key],(self.label,key,t)
            assert t['predicted_n']==32,(self.label,key,t)
            if self.spec:
                assert t['draft_n']>0,(self.label,key,t)
                if not a.allow_zero_accept and not (key=='aux' and a.zero_aux_ok):assert t['draft_n_accepted']>0,(self.label,key,t)
            else:assert t.get('draft_n',0)==0,(self.label,key,t)
            result=(t['cache_n'],t['prompt_n'],out,t.get('draft_n',0),t.get('draft_n_accepted',0));print(self.label,key,result,flush=True);return result
        def snapshots(self):
            return sorted(int(m[1]) for x in self.directory.glob('auto-*.bin') if pathlib.Path(str(x)+'.meta').exists() and (m:=re.search(r'-(\d+)-whole\.bin$',x.name)))
        def marks(self):
            end=time.monotonic()+3
            while time.monotonic()<end:
                if self.snapshots()==[22,95,190]:return
                time.sleep(.04)
            raise AssertionError(('marks',self.label,self.snapshots(),self.logpath))
        def hit(self,n):
            end=time.monotonic()+2
            while time.monotonic()<end:
                log=self.logpath.read_text(errors='replace');m=re.search(r'accepted paired speculative state mode=(\d+), draft=(\d+), aux=(\d+), pos=(\d+)',log)
                if m and f'reused {n} tokens from disk' in log:
                    assert int(m[3])>0;assert (int(m[2])==0)==bool(a.draft),(self.label,m.groups());return
                time.sleep(.04)
            raise AssertionError(('paired disk hit',self.label,n,self.logpath))
    with Server('01-cold-spec','cold',auto=False) as s:baseline={k:s.chat(k,False) for k in prompts}
    # Confirm that the real speculative sampler matches plain target, even on nontrivial output.
    with Server('02-cold-plain','plain',auto=False,spec=False) as s:
        for k,v in baseline.items():assert s.chat(k,False)[2]==v[2],('cold target parity',k)
    def ck(result,key,n):
        assert result[0]==n and result[2]==baseline[key][2],('result',key,n,result,baseline[key])
    with Server('03-seed','semantic') as s:
        ck(s.chat('main'),'main',0)
        s.marks()
        if a.incall:
            assert re.search(r'in-call draft processed rows \[([1-9]\d*), \d+\)', s.logpath.read_text()), s.logpath
    # Branch/early must each get their own directory so the first branch does not rewrite tip.
    for c in ('branch','early','corrupt','absent'):
        shutil.copytree(root/'semantic',root/c)
    with Server('04-restart-aux-main','semantic') as s:
        ck(s.chat('main'),'main',190);s.hit(190);ck(s.chat('aux'),'aux',0);ck(s.chat('main'),'main',190);assert s.logpath.read_text(errors='replace').count('accepted paired speculative state')>=2
    with Server('05-branch','branch') as s:ck(s.chat('branch'),'branch',95);s.hit(95)
    with Server('06-early','early') as s:ck(s.chat('early'),'early',22);s.hit(22)
    # A torn/mismatching draft payload must not pass as target-only.
    tip,=list((root/'corrupt').glob('auto-*-190-whole.bin'))
    with tip.open('r+b') as f:f.seek(-100,2);b=f.read(1);f.seek(-1,1);f.write(bytes([b[0]^0xff]))
    with Server('07-corrupt-tip','corrupt') as s:ck(s.chat('main'),'main',95);s.hit(95)
    with Server('08-healed-restart','corrupt') as s:ck(s.chat('main'),'main',190);s.hit(190)
    for state in (root/'absent').glob('auto-*.bin'):
        with state.open('r+b') as f:f.seek(-96,2);f.truncate()
    with Server('09-absent-trailers','absent') as s:
        ck(s.chat('main'),'main',0);assert 'accepted paired speculative state' not in s.logpath.read_text(errors='replace')
    with Server('10-repaired-all','absent') as s:ck(s.chat('main'),'main',190);s.hit(190)
    print('PASS: MTP baseline parity, exact semantic points, restart, auxiliary, branch, system, corrupted paired payload, missing trailers, repaired restart',flush=True)
if __name__=='__main__': main()
