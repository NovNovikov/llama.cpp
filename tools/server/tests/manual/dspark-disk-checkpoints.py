#!/usr/bin/env python3
"""Offline native CPU smoke for base DSpark paired checkpoints (both aliases).

Generate fixtures with dspark-fixtures.py (synthetic GGUF, no downloads).
Run from repository root:
  python tools/server/tests/manual/dspark-disk-checkpoints.py --server build/bin/llama-server --fixtures build/dspark-fixtures --out build/dspark-disk-results
The Markov-context and fused Inkling2 modes are deliberately not covered.
"""
import argparse, json, os, pathlib, socket, struct, subprocess, time, urllib.request
p=argparse.ArgumentParser();p.add_argument('--server',type=pathlib.Path,required=True);p.add_argument('--fixtures',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--baseline-only',action='store_true');args=p.parse_args()
server=args.server.resolve(); fixtures=args.fixtures.resolve(); out=args.out.resolve();out.mkdir(exist_ok=False)
target=fixtures/'target.gguf';draft=fixtures/'dspark.gguf';opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
prefix=[260,261,262];query=prefix+[263,264];expected=list(range(265,275))
def run(label,prompt,n,mode=None,store=None):
 with socket.socket() as sock:
  sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
 log=out/(label+'.log');cmd=[str(server),'-m',str(target),'-t','2','-ngl','0','-c','256','-b','16','-ub','16','-np','1','--no-cache-idle-slots','--cache-ram','0','--host','127.0.0.1','--port',str(port),'--offline','--log-verbosity','4']
 if mode:cmd+=['--spec-type',mode,'-md',str(draft),'-ngld','0','--spec-draft-n-max','3','--spec-draft-n-min','1','--spec-draft-p-min','0']
 if store:
  store.mkdir(exist_ok=True);cmd+=['--slot-save-path',str(store),'--slot-save-auto','--slot-save-block','1','--slot-save-min-tokens','1','--slot-save-context-min-tokens','1','--slot-restore-min-tokens','1','--slot-save-idle-seconds','0']
 def req(path,obj=None):
  q=urllib.request.Request('http://127.0.0.1:'+str(port)+path,None if obj is None else json.dumps(obj).encode(),{'Content-Type':'application/json'})
  with opener.open(q,timeout=10) as r:return json.load(r)
 with log.open('w') as f:
  proc=subprocess.Popen(cmd,stdout=f,stderr=f,env={**os.environ,'LLAMA_DFLASH_DEV':'0'})
  try:
   for _ in range(200):
    if proc.poll() is not None:raise RuntimeError(f'{label} failed, see {log}')
    try:
     if req('/health')['status']=='ok':break
    except OSError:pass
    time.sleep(.05)
   else:raise TimeoutError(label)
   r=req('/completion',{'prompt':prompt,'n_predict':n,'temperature':0.0,'seed':42,'cache_prompt':bool(store),'return_tokens':True,'n_probs':3})
   (out/(label+'.json')).write_text(json.dumps(r,indent=2))
  finally:
   proc.terminate()
   try:proc.wait(8)
   except subprocess.TimeoutExpired:proc.kill();proc.wait()
 txt=log.read_text(errors='replace');assert not mode or "adding speculative implementation 'draft-dspark'" in txt,(label,log)
 print(label,'tokens',r['tokens'],'timing',r['timings'],'actual DSpark',bool(mode),flush=True)
 return r,txt

def same(a,b):
 assert a['tokens']==b['tokens']
 aa=a.get('completion_probabilities',[]);bb=b.get('completion_probabilities',[])
 assert len(aa)==len(bb)==len(expected)
 delta=max(abs(x['logprob']-y['logprob']) for x,y in zip(aa,bb))
 assert delta<1e-4,delta
 return delta

def envelope(path):
 with path.open('rb') as f:f.seek(-96,2);raw=f.read(96)
 magic,version,mode,layout,prefix,n,flags,targ,draft,aux,*hashes=struct.unpack('<8sIIQQIIQQQQQQQ',raw)
 assert magic==b'LLMSPKV1' and version==1 and mode==5 and layout and prefix and flags==0 and targ and draft and aux,(path,magic,mode,targ,draft,aux)
 assert targ+draft+aux+96==path.stat().st_size
 return dict(n=n,mode=mode,target=targ,draft=draft,aux=aux)
base,_=run('cold-target',query,len(expected));assert base['tokens']==expected
for alias in ['draft-dflash','draft-dspark']:
 cold,_=run(alias+'-cold',query,len(expected),alias);assert cold['tokens']==expected and cold['timings']['draft_n_accepted']>0
 print('cold token-probability delta',same(cold,base),flush=True)
 if args.baseline_only:continue
 store=out/alias;seed,_=run(alias+'-seed',prefix,1,alias,store);assert seed['tokens']==[263]
 snaps=list(store.glob('auto-*.bin'));assert len(snaps)==1,(alias,snaps)
 meta=envelope(snaps[0]);assert meta['n']==3,meta;print(alias,'seed envelope',meta,flush=True)
 restart,log=run(alias+'-restart',query,len(expected),alias,store)
 assert restart['timings']['cache_n']==3 and restart['timings']['prompt_n']==2 and restart['timings']['draft_n_accepted']>0,(restart['timings'],log)
 assert 'accepted paired speculative state mode=5' in log and 'reused 3 tokens from disk' in log,alias
 assert restart['timings']['draft_n_accepted']==cold['timings']['draft_n_accepted']
 print('restart vs cold token-probability delta',same(restart,cold),flush=True)
print('PASS: both DSpark aliases activate actual implementation + verified paired cache (unless baseline-only)')
