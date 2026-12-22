#!/usr/bin/env python3
"""Create a tiny two-layer Gemma4 assistant with matching target vocabulary/KV geometry.
The target model is read only; the tiny assistant is synthetic, not trained.
"""
import pathlib, argparse, numpy as np, gguf
p=argparse.ArgumentParser();p.add_argument('target',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);p.add_argument('--token',type=int);p.add_argument('--sign',type=int,default=1);a=p.parse_args()
r=gguf.GGUFReader(a.target);arch='gemma4-assistant';w=gguf.GGUFWriter(a.out,arch)
for k,v in r.fields.items():
 if k.startswith('tokenizer.'):
  w.add_key_value(k,v.contents(),v.types[0],v.types[1] if len(v.types)>1 else None)
D=128; H=64; Q=4; F=192; B=256; V=128
metadata={
 'vocab_size':V,'context_length':256,'embedding_length':D,'embedding_length_out':B,'block_count':2,'nextn_predict_layers':2,'feed_forward_length':F,
 'attention.head_count':Q,'attention.head_count_kv':2,'attention.key_length':H,'attention.value_length':H,'attention.key_length_swa':H,'attention.value_length_swa':H,'attention.sliding_window':32,'attention.shared_kv_layers':0,'rope.dimension_count':H,'rope.dimension_count_swa':H,
}
for k,v in metadata.items():w.add_uint32(arch+'.'+k,v)
for k,v in {'attention.layer_norm_rms_epsilon':1e-5,'rope.freq_base':10000.,'rope.freq_base_swa':10000.}.items():w.add_float32(arch+'.'+k,v)
w.add_array(arch+'.attention.sliding_window_pattern',[1,0]);w.add_bool(arch+'.attention.causal',True)
rng=np.random.default_rng(42)
def mat(name,*shape):w.add_tensor(name,rng.normal(0,.1,shape).astype(np.float32))
def vec(name,n):w.add_tensor(name,np.ones(n,dtype=np.float32))
emb=rng.normal(0,.1,(V,D)).astype(np.float32)
if a.token is not None:
 v=emb[a.token].copy();emb[:]=0;emb[a.token]=a.sign*v
w.add_tensor('token_embd.weight',emb);vec('output_norm.weight',D)
mat('nextn.pre_projection.weight',D,2*B);mat('nextn.post_projection.weight',B,D)
for i in range(2):
 pre=f'blk.{i}.'
 vec(pre+'attn_norm.weight',D);mat(pre+'attn_q.weight',H*Q,D);mat(pre+'attn_output.weight',D,H*Q);vec(pre+'attn_q_norm.weight',H);vec(pre+'post_attention_norm.weight',D);vec(pre+'layer_output_scale.weight',1)
 if i==1:vec('rope_freqs.weight',H//2)
 vec(pre+'ffn_norm.weight',D);mat(pre+'ffn_gate.weight',F,D);mat(pre+'ffn_up.weight',F,D);mat(pre+'ffn_down.weight',D,F);vec(pre+'post_ffw_norm.weight',D)
w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close()
