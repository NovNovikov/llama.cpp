#!/usr/bin/env python3
"""Produce tiny target and synthetic DFlash/DFlash2 GGUFs, offline.
The shared dominant token 57 makes greedy speculation reliably accept while
small deterministic nonzero attention/FFN and token-specific embeddings keep
the target logits context-sensitive. These are QA models, not trained models.
Run from repo root: PYTHONPATH=gguf-py python tools/server/tests/manual/dflash-fixtures.py --out build/dflash-fixtures
"""
import argparse
from pathlib import Path
import numpy as np
from gguf import GGUFReader, GGUFWriter

def make(path, mode):
    rng=np.random.default_rng(42)
    H,HEADS,D,F,V,L=64,2,32,96,128,2
    draft=mode!='qwen3'
    sel=mode=='dflash2'
    arch='dflash' if draft else 'qwen3'
    w=GGUFWriter(path,arch)
    w.add_name('synthetic-'+mode)
    w.add_context_length(256); w.add_embedding_length(H); w.add_block_count(L)
    w.add_feed_forward_length(F); w.add_head_count(HEADS); w.add_head_count_kv(HEADS)
    w.add_key_length(D); w.add_value_length(D); w.add_rope_dimension_count(D)
    w.add_rope_freq_base(10000.0); w.add_layer_norm_rms_eps(1e-5)
    w.add_tokenizer_model('test'); w.add_token_list([f'tok_{i}' for i in range(V)])
    w.add_token_types([1]*V); w.add_token_scores([0.0]*V)
    w.add_add_bos_token(False); w.add_add_eos_token(False); w.add_mask_token_id(127)
    def add(name,values): w.add_tensor(name,np.ascontiguousarray(values,dtype=np.float32))
    def weights(shape,scale=.02):return rng.normal(0,scale,shape).astype(np.float32)
    add('token_embd.weight',1+weights((V,H),.3)); add('output_norm.weight',np.ones(H))
    out=weights((V,H),.005); out[57]=.08; add('output.weight',out)
    if draft:
        w.add_array('dflash.target_layers',[0,1]); w.add_uint32('dflash.block_size',8)
        w.add_bool('dflash.attention.causal',False)
        add('fc.weight',np.tile(np.eye(H,dtype=np.float32), (1,2))*.5)
        add('enc.output_norm.weight',np.ones(H))
        if sel:
            rank,kernel,group,topk=4,2,8,2
            w.add_uint32('dflash.conv_kernel_size',kernel); w.add_uint32('dflash.conv_group_size',group)
            w.add_uint32('dflash.selector_rank',rank); w.add_uint32('dflash.selector_top_k',topk)
            for name in ('selector_predecessor.weight','selector_successor.weight'):
                add(name,weights((V,rank),.001))
            add('selector_hidden.weight',weights((rank,H),.001))
    for i in range(L):
        p=f'blk.{i}.'
        for name,size in [('attn_norm',H),('attn_q_norm',D),('attn_k_norm',D),('ffn_norm',H)]: add(p+name+'.weight',np.ones(size))
        for name,shape in [('attn_q',(H,H)),('attn_k',(H,H)),('attn_v',(H,H)),('attn_output',(H,H)),('ffn_gate',(F,H)),('ffn_up',(F,H)),('ffn_down',(H,F))]: add(p+name+'.weight',weights(shape,.08 if name.startswith('attn') else .035))
        if sel:
            for name in ('attn','ffn'):
                base=np.zeros((2,kernel,H),dtype=np.float32);base[:,0,:]=1
                add(p+name+'_conv_base',base)
                add(p+name+'_conv_proj.weight',weights((2*kernel*(H//group),H),.001))
    w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close()

def make_granite_swa(out):
    """Same synthetic weights, one real SWA32 layer and one global layer."""
    r=GGUFReader(out/'qwen3.gguf')
    w=GGUFWriter(out/'granite.gguf','granite_swa')
    for key,field in r.fields.items():
        if key.startswith(('tokenizer.','qwen3.')):
            w.add_key_value(key.replace('qwen3.','granite_swa.'),
                16384 if key=='qwen3.context_length' else field.contents(),
                field.types[0],field.types[1] if len(field.types)>1 else None)
    w.add_uint32('granite_swa.attention.sliding_window',32)
    w.add_array('granite_swa.attention.sliding_window_pattern',[1,0])
    w.add_float32('granite_swa.logit_scale',1.)
    w.add_array('granite_swa.attention.rope_pattern',[1,1])
    for tensor in r.tensors:
        if 'attn_q_norm' in tensor.name or 'attn_k_norm' in tensor.name:
            continue
        w.add_tensor(tensor.name,np.array(tensor.data,copy=True))
        if '.attn_norm' in tensor.name:
            w.add_tensor(tensor.name.replace('attn_norm','attn_sinks'),np.zeros(2,dtype=np.float32))
    w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    for mode in ('qwen3','dflash','dflash2'):make(args.out/f'{mode}.gguf',mode)
    make_granite_swa(args.out)
if __name__=='__main__':main()
