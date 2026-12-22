#!/usr/bin/env python3
"""Append a synthetic NextN attention block to the tiny Qwen3.5 fixture.
The original target tensors are copied unchanged; MTP tensors use seed 42.
The optional path for an existing synthetic MTP fixture only aligns its output head.
"""
import argparse, pathlib, shutil, gguf, numpy as np
p=argparse.ArgumentParser();p.add_argument('source',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);p.add_argument('--sign',type=int,default=-1);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
r=gguf.GGUFReader(a.source); n=int(r.fields['qwen35.block_count'].contents()); n_mtp=int(r.fields['qwen35.nextn_predict_layers'].contents()); D=int(r.fields['qwen35.embedding_length'].contents());V=len(r.fields['tokenizer.ggml.tokens'].contents());
if n_mtp:
    shutil.copyfile(a.source,a.out);g=gguf.GGUFReader(a.out,mode='r+');t=next(t for t in g.tensors if t.name==f'blk.{n-1}.nextn.shared_head_head.weight');rows=t.data.reshape(V,D);v=rows[8].copy();rows[:]=0;rows[8]=a.sign*v;g.data.flush()
else:
    w=gguf.GGUFWriter(a.out,'qwen35'); rng=np.random.default_rng(a.seed)
    for k,f in r.fields.items():
        if k.startswith('GGUF.') or k=='general.architecture':continue
        value=f.contents()
        if k=='qwen35.block_count':value=n+1
        elif k=='qwen35.nextn_predict_layers':value=1
        elif k=='qwen35.attention.recurrent_layers':value=list(value)+[0]
        elif k.startswith('qwen35.swiglu_clamp') and isinstance(value,list):value=list(value)+[0.]
        w.add_key_value(k,value,f.types[0],f.types[1] if len(f.types)>1 else None)
    full_layer=n-1
    assert r.fields['qwen35.attention.recurrent_layers'].contents()[full_layer]==0
    for t in r.tensors:
        data=np.array(t.data,copy=True); w.add_tensor(t.name,data)
        if t.name.startswith(f'blk.{full_layer}.'):
            newname=t.name.replace(f'blk.{full_layer}.',f'blk.{n}.',1)
            if 'nextn' not in newname:w.add_tensor(newname,rng.normal(0,.1,data.shape).astype(np.float32) if data.size>1 else np.ones(data.shape,dtype=np.float32))
    def mat(name,*shape):w.add_tensor(f'blk.{n}.nextn.'+name,rng.normal(0,.1,shape).astype(np.float32))
    mat('eh_proj.weight',D,2*D);mat('embed_tokens.weight',V,D);mat('enorm.weight',D);mat('hnorm.weight',D)
    rows=np.zeros((V,D),np.float32);rows[8]=a.sign*rng.normal(0,.1,D);w.add_tensor(f'blk.{n}.nextn.shared_head_head.weight',rows);mat('shared_head_norm.weight',D)
    w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close()
