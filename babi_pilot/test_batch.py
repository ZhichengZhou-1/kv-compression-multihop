"""Check masks, cache packing and decoding against the project's single-item loop on CPU."""
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from evaluate import CONDITIONS, prepare_cache, merge, decode, kv


class Tokens:
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens=True):
        return str([int(x) for x in ids if int(x) != 2])


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    torch.manual_seed(10)
    cfg = Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=1024, eos_token_id=2, pad_token_id=0,
                      attn_implementation="sdpa")
    model = Qwen2ForCausalLM(cfg).eval()
    lengths = [40, 65, 85]
    contexts = [torch.randint(3, 256, (1, n)) for n in lengths]
    qs = [torch.randint(3, 256, (n,)).tolist() for n in (5, 13, 7)]
    for cond in CONDITIONS:
        cs = [prepare_cache(model, p, cond, i) for i, p in enumerate(contexts)]
        packed, lens = merge(cs)
        predictions = decode(model, Tokens(), packed, lens, qs, lengths, 9)
        for p, q, c, pred in zip(contexts, qs, cs, predictions):
            expected, _ = kv.answer_question(model, Tokens(), c, torch.tensor([q]),
                                             torch.tensor([[7]]), p.size(1), 9)
            assert pred[0] == expected, (cond, p.size(1), pred, expected)
        print(cond, 'matched reference for all three lengths')


if __name__ == '__main__':
    check()
