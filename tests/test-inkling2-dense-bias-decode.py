"""Model-agnostic synthetic token fixture; abstract outputs only."""
import argparse, contextlib, json, os, socket, subprocess, tempfile, time, urllib.request

def post(port,path,obj=None):
    data=None if obj is None else json.dumps(obj).encode('utf-8')
    req=urllib.request.Request('http://127.0.0.1:'+str(port)+path,data,{'Content-Type':'application/json'})
    return json.load(urllib.request.urlopen(req,timeout=60))

@contextlib.contextmanager
def serve(server, fixture, typ, dense):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    env=os.environ.copy()
    env['LLAMA_INKLING2_DENSE_BIAS_DECODE']='1' if dense else '0'
    cmd=[server,'-m',fixture,'--host','127.0.0.1','--port',str(port),'-ngl','0','-c','256','-b','64','-ub','32','-np','1','-kvu','-ctk',typ,'-ctv',typ,'-fa','on','-t','2','-tb','2','--no-context-shift','--no-warmup','-lv','3','--cache-ram','0']
    with tempfile.TemporaryFile(mode='w+') as log:
        proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stderr=log,stdout=log,env=env)
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read()[-6000:])
                try:
                    if post(port,'/health').get('status')=='ok':break
                except (OSError,ValueError):pass
                time.sleep(.1)
            else:raise TimeoutError('server did not start')
            yield port
        except Exception:
            log.seek(0)
            print(log.read()[-6000:])
            raise
        finally:
            proc.terminate()
            proc.wait(timeout=10)
        log.seek(0)
        marker = "inkling2: diagnostic dense F16 decode mask active"
        assert (marker in log.read()) == bool(dense), "the requested attention path did not run"

def snapshot(body):
    return body['tokens'], tuple({e['id']:e['logprob'] for e in p['top_logprobs']} for p in body['completion_probabilities'])

def compare(lhs, rhs):
    a,p=snapshot(lhs)
    b,q=snapshot(rhs)
    assert a==b,(a,b)
    maxerr=0.0
    for x,y in zip(p,q,strict=True):
        assert x.keys()==y.keys(),(x,y)
        maxerr=max(maxerr,max(abs(x[k]-y[k]) for k in x))
    return maxerr

def matrix(server,fixture,typ,dense):
    with serve(server,fixture,typ,dense) as port:
        def complete(tok,cache):
            return post(port,'/completion',dict(prompt=tok,cache_prompt=cache,n_predict=8,n_probs=5,temp=0,seed=123,id_slot=0,return_tokens=True,ignore_eos=True))
        base=[8+(i*997)%29 for i in range(301)]
        def prefix(k):return base[:k]
        seed_a=prefix(63)
        seed_b=prefix(141)
        seed_c=prefix(213)
        ret={}
        for tag,p0 in [('short',seed_a),('long213',seed_c)]:
            ret[tag]=complete(p0,False)
            assert ret[tag]['timings']['cache_n']==0
        for tag,p0 in [('warm63',seed_a),('warm141',seed_b),('warm213',seed_c)]:
            head=complete(p0,False)
            # Retain generation that reached the slot. The last sampled token was not evaluated yet.
            follow=p0+head['tokens']+[17,4,19,23,27]
            warm=complete(follow,True)
            cold=complete(follow,False)
            n=warm['timings']['cache_n']
            assert n>=len(p0)-4 and cold['timings']['cache_n']==0,(tag,n)
            err=compare(warm,cold)
            assert err < 1e-3,(tag,'warm-vs-cold',err)
            print(typ,'dense=',dense,tag,'reuse',n,'recompute',warm['timings']['prompt_n'],'warm max |Δlogp|',err)
            ret[tag+'-warm']=warm
            ret[tag+'-cold']=cold
        return ret
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--server',required=True)
    p.add_argument('--model',required=True)
    args=p.parse_args()
    for typ in ('f16','q8_0'):
        A=matrix(args.server,args.model,typ,0)
        B=matrix(args.server,args.model,typ,1)
        for k in A:
            e=compare(A[k],B[k])
            print(typ,k,'A/B exact greedy ids and top-5 IDs; max |Δlogp|',e)
            assert e < 1e-3,(typ,k,e)
