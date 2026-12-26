"""Экспорт чекпойнта 0.1 в GGUF (архитектура llama) для llama.cpp / Ollama.

    pip install gguf
    python export_gguf.py --model work --out work/lowllm-0.1-f16.gguf

Архитектура 0.1 (RMSNorm, RoPE, GQA 16Q/4KV, SwiGLU, tied embeddings, без bias'ов)
один-в-один ложится на llama-архитектуру llama.cpp. Веса пишутся в f16 (нормы —
в f32); дальше можно квантовать штатным llama-quantize (Q8_0, Q4_K_M).

Важно про токенизатор: наш BPE — SentencePiece-подобный (маркер ▁, свой
пре-сплиттер), а не байтовый GPT-2. В GGUF он пишется как tokenizer.model =
"llama" (SPM) с порядком слияний в scores. Совпадение токенизации с
llama.cpp нужно проверить через `llama-tokenize` на фразах с пунктуацией и
тегами <вопрос>/<ответ>; если где-то расходятся — правьте экспорт токенизатора
(0.1.1), веса при этом верны.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFWriter, TokenType

from bpe import BPE
from model import config_from_checkpoint


def load_ckpt(model_dir):
    for name in ("model_weights.pt", "model.pt"):
        p = Path(model_dir) / name
        if p.exists():
            try:
                return torch.load(p, map_location="cpu", weights_only=False)
            except TypeError:
                return torch.load(p, map_location="cpu")
    raise SystemExit(f"в {model_dir} нет model.pt или model_weights.pt")


def collect_tensors(sd, cfg):
    n_layer = cfg["n_layer"]
    expected = set()
    out = {}

    def take(key, gguf_name):
        if key not in sd:
            raise SystemExit(f"нет тензора {key} в чекпойнте")
        expected.add(key)
        out[gguf_name] = sd[key]

    take("tok.weight", "token_embd.weight")
    take("tok.weight", "output.weight")
    take("ln.weight", "output_norm.weight")
    for i in range(n_layer):
        p = f"blocks.{i}."
        g = f"blk.{i}."
        take(p + "attn_norm.weight", g + "attn_norm.weight")
        take(p + "q_proj.weight", g + "attn_q.weight")
        take(p + "k_proj.weight", g + "attn_k.weight")
        take(p + "v_proj.weight", g + "attn_v.weight")
        take(p + "o_proj.weight", g + "attn_output.weight")
        take(p + "ffn_norm.weight", g + "ffn_norm.weight")
        take(p + "gate_proj.weight", g + "ffn_gate.weight")
        take(p + "up_proj.weight", g + "ffn_up.weight")
        take(p + "down_proj.weight", g + "ffn_down.weight")

    extra = set(sd) - expected
    if extra:
        raise SystemExit(f"неожиданные тензоры в чекпойнте: {sorted(extra)[:5]}")
    return out


def to_numpy(name, t, f16=True):
    a = t.detach().cpu().float().numpy()
    if name.endswith("_norm.weight") or name == "output_norm.weight":
        return a.astype(np.float32)
    return a.astype(np.float16 if f16 else np.float32)


def token_scores(bpe):
    merged_rank = {v: i for i, v in enumerate(bpe.merges.values())}
    return [float(-(merged_rank[t] + 1)) if t in merged_rank else 0.0 for t in bpe.vocab]


def permute_rope(arr, n_head):
    head_dim = arr.shape[0] // n_head
    return arr.reshape(n_head, 2, head_dim // 2, arr.shape[1]).swapaxes(1, 2).reshape(arr.shape)


def export(model_dir, out_path, f16=True):
    model_dir = Path(model_dir)
    ck = load_ckpt(model_dir)
    cfg = config_from_checkpoint(ck)
    if not cfg["modern"]:
        raise SystemExit("GGUF-экспорт поддерживает только 0.1+ (архитектура llama)")
    if not (model_dir / "bpe.json").exists():
        raise SystemExit(f"нет {model_dir / 'bpe.json'}")

    sd = ck["state_dict"] if "state_dict" in ck else ck
    tensors = collect_tensors(sd, cfg)
    bpe = BPE.load(model_dir / "bpe.json")

    if len(bpe.vocab) != cfg["vocab"]:
        raise SystemExit(
            f"словарь {len(bpe.vocab)} не совпадает с vocab модели {cfg['vocab']}"
        )

    w = GGUFWriter(str(out_path), arch="llama")
    w.add_name("Low-LLM 0.1")
    w.add_license_name("MIT")
    w.add_context_length(cfg["seq_len"])
    w.add_embedding_length(cfg["dim"])
    w.add_block_count(cfg["n_layer"])
    w.add_feed_forward_length(cfg["ffn_dim"])
    w.add_head_count(cfg["n_head"])
    w.add_head_count_kv(cfg["n_kv_head"])
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_dimension_count(cfg["dim"] // cfg["n_head"])
    w.add_rope_freq_base(10000.0)
    w.add_file_type(1 if f16 else 0)
    w.add_quantization_version(2)

    unk = bpe.vocab.index("<unk>") if "<unk>" in bpe.vocab else 0
    w.add_tokenizer_model("llama")
    w.add_tokenizer_pre("default")
    w.add_vocab_size(len(bpe.vocab))
    w.add_token_list(list(bpe.vocab))
    w.add_token_scores(token_scores(bpe))
    w.add_token_types(
        [TokenType.UNKNOWN if t == "<unk>" else TokenType.NORMAL for t in bpe.vocab]
    )
    w.add_unk_token_id(unk)
    w.add_bos_token_id(unk)
    w.add_eos_token_id(unk)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)

    for name, t in tensors.items():
        arr = to_numpy(name, t, f16=f16)
        if name.endswith("attn_q.weight"):
            arr = permute_rope(arr, cfg["n_head"])
        elif name.endswith("attn_k.weight"):
            arr = permute_rope(arr, cfg["n_kv_head"])
        w.add_tensor(name, arr)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    size_mb = Path(out_path).stat().st_size / 2**20
    print(
        f"GGUF: {out_path} ({size_mb:.0f} MB) · {cfg['n_layer']} layers · "
        f"dim {cfg['dim']} · ff {cfg['ffn_dim']} · heads {cfg['n_head']}/{cfg['n_kv_head']} · "
        f"vocab {len(bpe.vocab)} · {'f16' if f16 else 'f32'}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="work", help="папка с model.pt и bpe.json")
    ap.add_argument("--out", default="work/lowllm-0.1-f16.gguf")
    ap.add_argument("--f32", action="store_true", help="писать f32 вместо f16")
    args = ap.parse_args()
    export(args.model, args.out, f16=not args.f32)


if __name__ == "__main__":
    main()
