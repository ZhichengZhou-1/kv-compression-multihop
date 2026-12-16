"""Paired, batched bAbI pilot. Requires the original project's eval_kv.py on PYTHONPATH."""
import argparse, hashlib, json, os, time, sys
from pathlib import Path
from importlib.metadata import version
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
import eval_kv as kv
from score import score

MODEL = 'Qwen/Qwen2.5-7B-Instruct'
CONDITIONS = ['full', 'rand0.25', 'kivi4', 'kivi2']
LIMIT = 160


def encode(tok, row):
    prefix, suffix = kv.build_prompt_parts(tok, row['context'])
    p = tok.encode(prefix, add_special_tokens=False, return_tensors="pt")
    q = tok.encode(kv.COT_QUESTION_TEMPLATE.format(q=row['question']) + suffix, add_special_tokens=False)
    return row, p, q


def prepare_cache(model, ids, cond, seed):
    n = ids.size(1)
    press = None
    if cond == 'rand0.25':
        from kvpress import RandomPress
        torch.manual_seed(seed)
        press = RandomPress(compression_ratio=0.25)
    cache = kv.prefill(model, ids, press)
    if cond.startswith('kivi'):
        km, vm, bits = kv.parse_quant(cond)
        for layer in cache.layers:
            layer.keys = kv.quantize_tensor(layer.keys, km, bits)
            layer.values = kv.quantize_tensor(layer.values, vm, bits)
    expected = int(n*0.75) if press is not None else n
    assert set(kv.cache_lengths(cache)) == {expected}, (n, expected, kv.cache_lengths(cache))
    return cache


def merge(caches):
    # Padding is added AFTER compression. No pads can be quantized, retrieved, or evicted.
    lengths = [c.layers[0].keys.shape[2] for c in caches]
    width = max(lengths)
    out = DynamicCache()
    for i in range(len(caches[0].layers)):
        def pack(field):
            return torch.cat([F.pad(getattr(c.layers[i],field), (0,0,width-k,0))
                              for c,k in zip(caches,lengths)],dim=0)
        out.update(pack('keys'),pack('values'),i)
    return out, lengths


def decode(model, tok, cache, lengths, qs, offsets, limit):
    dev = model.device
    width, qwidth = max(lengths), max(map(len, qs))
    # Left-pad each question separately. Explicit masks exclude cache and question pads.
    ids = torch.tensor([[tok.pad_token_id]*(qwidth-len(q)) + q for q in qs], device=dev)
    pos = torch.tensor([[0]*(qwidth-len(q)) + list(range(n,n+len(q)))
                        for q,n in zip(qs, offsets)], device=dev)
    mask = torch.tensor([[0]*(width-l) + [1]*l + [0]*(qwidth-len(q)) + [1]*(len(q)+limit)
                         for l,q in zip(lengths,qs)],device=dev)
    eos = model.generation_config.eos_token_id
    stop = set(eos if isinstance(eos,list) else [eos])
    produced = [[] for _ in qs]
    done = set()
    for step in range(limit):
        y = model(input_ids=ids, past_key_values=cache, attention_mask=mask[:,:width+qwidth+step],
                  position_ids=pos, use_cache=True, logits_to_keep=1)
        ids = y.logits[:,-1,:].argmax(-1,keepdim=True)
        pos = pos[:,-1:] + 1
        for i,t in enumerate(ids[:,0].tolist()):
            if i in done:
                continue
            if t in stop:
                done.add(i)
            else:
                produced[i].append(t)
        if len(done) == len(qs):
            break
    return [(tok.decode(tokens, skip_special_tokens=True).strip(), len(tokens), i not in done)
            for i,tokens in enumerate(produced)]


@torch.inference_mode()
def run_batch(model, tok, batch, condition, limit=LIMIT):
    cache, lens = merge([prepare_cache(model,p,condition,r['id']) for r,p,q in batch])
    lengths = [p.size(1) for r,p,q in batch]
    pred = decode(model,tok,cache,lens,[q for r,p,q in batch],lengths,limit)
    rows = []
    for (r,p,q),n,k,(s,l,trunc) in zip(batch,lengths,lens,pred):
        row = {key:r[key] for key in ('id','task','story','line','question','gold','question_index')}
        row.update(condition=condition,n_ctx_tokens=n,retained_tokens=k,n_generated=l,
                   truncated=trunc,pred=s,**score(s,r['gold']))
        rows.append(row)
    return rows


def chunks(data, bsize, maxtokens):
    buf = []
    for row in sorted(data,key=lambda r:r[1].size(1)):
        if buf and (len(buf)>=bsize or (row[1].size(1)+LIMIT+64)*(len(buf)+1)>maxtokens):
            yield buf
            buf=[]
        buf.append(row)
    if buf:
        yield buf


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data',default='items.jsonl')
    p.add_argument('--out',default='answers.jsonl')
    p.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=CONDITIONS)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--budget',type=int,default=23000)
    p.add_argument('--n',type=int,default=100)
    args=p.parse_args()
    assert torch.cuda.is_available() and 1 <= args.n <= 100
    torch.set_num_threads(3)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    items=[json.loads(s) for s in Path(args.data).read_text().splitlines()][:args.n*3]
    assert len({r['id'] for r in items})==3*args.n
    data=[encode(tok,r) for r in items]
    model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,
                        attn_implementation="sdpa",local_files_only=True).to('cuda').eval()
    info=dict(model=MODEL,revision=getattr(model.config,'_commit_hash',None),
              gpu=torch.cuda.get_device_name(),dtype=str(model.dtype),limit=LIMIT,
              prompt=kv.COT_QUESTION_TEMPLATE,source=sha(kv.__file__),
              data=sha(args.data),code=sha(__file__),scoring=sha('score.py'),
              versions={k:version(k) for k in ['torch','transformers','kvpress']})
    print(json.dumps(info))
    meta=Path(args.out+'.meta.json')
    if meta.exists():
        assert info==json.loads(meta.read_text()),'Cannot mix incompatible runs'
    else:
        meta.write_text(json.dumps(info,indent=2)+'\n')
    output=Path(args.out)
    rows=[] if not output.exists() else [json.loads(s) for s in output.read_text().splitlines()]
    done={(r['id'],r['condition']) for r in rows}
    assert len(done)==len(rows)
    start=time.monotonic()
    with output.open('a') as f:
        for cond in args.conditions:
            pending=[x for x in data if (x[0]['id'],cond) not in done]
            for batch in chunks(pending,args.batch,args.budget):
                new=run_batch(model,tok,batch,cond)
                for row in new:
                    f.write(json.dumps(row)+'\n')
                f.flush()
                rows.extend(new)
                stats=[]
                for t in (1,2,3):
                    part=[r for r in rows if r['condition']==cond and r['task']==t]
                    stats.append(f"T{t}={sum(r['exact'] for r in part)}/{len(part)}")
                print(f"{time.monotonic()-start:.1f}s {cond} {' '.join(stats)} n={len(rows)} "
                      f"peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB",flush=True)
    print('done',flush=True)

if __name__=='__main__':
    main()
