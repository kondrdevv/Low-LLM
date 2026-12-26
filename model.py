import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ legacy (0.0.x)

class Block(nn.Module):
    """Старый GPT-2-подобный блок (0.0.5 / 0.0.6): LayerNorm, MHA, GELU."""

    def __init__(self, dim, n_head, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_head, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim)
        )

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.ff(self.ln2(x))


# ------------------------------------------------------------------ modern (0.1+)

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def _rope_tables(seq_len, head_dim, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    freqs = torch.outer(torch.arange(seq_len, device=device).float(), inv)
    return freqs.cos(), freqs.sin()


def _apply_rope(x, cos, sin):
    """x: (B, H, T, D); cos/sin: (T, D/2). Полу-сдвинутая раскладка как в LLaMA."""
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class ModernBlock(nn.Module):
    """Pre-RMSNorm, RoPE, GQA через SDPA, SwiGLU без bias'ов."""

    def __init__(self, dim, n_head, ffn_dim, n_kv_head=None, dropout=0.0):
        super().__init__()
        if dim % n_head:
            raise ValueError("dim должно делиться на n_head")
        self.n_head = n_head
        self.n_kv_head = n_head if n_kv_head is None else int(n_kv_head)
        if self.n_kv_head < 1 or self.n_head % self.n_kv_head:
            raise ValueError("n_head должно делиться на n_kv_head")
        self.n_rep = self.n_head // self.n_kv_head
        self.head_dim = dim // n_head
        kv_dim = self.n_kv_head * self.head_dim
        self.dropout = dropout
        self.attn_norm = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.ffn_norm = RMSNorm(dim)
        self.gate_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        h = self.attn_norm(x)
        q = self.q_proj(h).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        a = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=(self.dropout if self.training else 0.0)
        )
        a = a.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.o_proj(a)
        h = self.ffn_norm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


# ------------------------------------------------------------------ presets

PRESETS = {
    "0.0.5": dict(n_layer=8, n_head=8, dim=480),
    "0.0.6": dict(n_layer=12, n_head=12, dim=768),
    "0.1": dict(n_layer=26, n_head=16, n_kv_head=4, dim=1024, ffn_dim=3328, modern=True),
}


def _guess_heads(dim):
    """Число голов по ширине: 480 -> 8, 768 -> 12, 1024 -> 16."""
    heads = max(1, round(dim / 64))
    while heads > 1 and dim % heads:
        heads -= 1
    return heads


def config_from_checkpoint(ck):
    """Восстанавливает конфигурацию модели по сохранённым весам.

    Понимает и старую форму (0.0.5 / 0.0.6), и новую modern-архитектуру 0.1.
    """
    sd = ck["state_dict"] if "state_dict" in ck else ck
    meta = ck.get("config", {}) if isinstance(ck, dict) else {}
    dim = int(sd["tok.weight"].shape[1])
    vocab = int(sd["tok.weight"].shape[0])

    modern = any(k.endswith("q_proj.weight") for k in sd)
    layers = {int(k.split(".")[1]) for k in sd if k.startswith("blocks.")}
    n_layer = max(layers) + 1 if layers else 0
    n_head = int(meta.get("n_head") or _guess_heads(dim))

    if modern:
        ffn_dim = int(sd["blocks.0.gate_proj.weight"].shape[0])
        seq_len = int(meta.get("seq_len", 1024))
        head_dim = dim // n_head
        kv_dim = int(sd["blocks.0.k_proj.weight"].shape[0])
        n_kv_head = kv_dim // head_dim if head_dim and kv_dim % head_dim == 0 else n_head
    else:
        ffn_dim = 4 * dim
        seq_len = int(sd["pos.weight"].shape[0])
        n_kv_head = n_head

    return dict(
        vocab=vocab, n_layer=n_layer, n_head=n_head, n_kv_head=n_kv_head, dim=dim,
        seq_len=seq_len, ffn_dim=ffn_dim, modern=modern,
    )


class LowLLM(nn.Module):
    def __init__(self, vocab, n_layer=8, n_head=8, dim=480, seq_len=512, dropout=0.05,
                 ffn_dim=None, modern=False, n_kv_head=None):
        super().__init__()
        self.vocab = vocab
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_kv_head = n_head if n_kv_head is None else int(n_kv_head)
        self.dim = dim
        self.seq_len = seq_len
        self.modern = modern
        self.tok = nn.Embedding(vocab, dim)

        if modern:
            if ffn_dim is None:
                ffn_dim = int(8 * dim / 3)
                ffn_dim = ((ffn_dim + 255) // 256) * 256
            self.ffn_dim = ffn_dim
            self.head_dim = dim // n_head
            self.blocks = nn.ModuleList(
                [ModernBlock(dim, n_head, ffn_dim, n_kv_head, dropout) for _ in range(n_layer)]
            )
            self.ln = RMSNorm(dim)
            self.head = None  # tied: logits = x @ tok.weight.T
            self._rope_cache = None
        else:
            self.ffn_dim = 4 * dim
            self.pos = nn.Embedding(seq_len, dim)
            self.blocks = nn.ModuleList([Block(dim, n_head, dropout) for _ in range(n_layer)])
            self.ln = nn.LayerNorm(dim)
            self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, idx):
        b, t = idx.shape

        if self.modern:
            x = self.tok(idx)
            key = (t, idx.device)
            if self._rope_cache is None or self._rope_cache[0] != key:
                cos, sin = _rope_tables(t, self.head_dim, idx.device)
                self._rope_cache = (key, cos, sin)
            _, cos, sin = self._rope_cache
            for blk in self.blocks:
                x = blk(x, cos, sin)
            return F.linear(self.ln(x), self.tok.weight)

        pos = torch.arange(t, device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None]
        mask = torch.triu(torch.full((t, t), float("-inf"), device=idx.device), 1)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.ln(x))

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def from_checkpoint(cls, ck, n_head=None):
        """Собирает модель точно под сохранённые веса."""
        cfg = config_from_checkpoint(ck)
        if n_head:
            cfg["n_head"] = int(n_head)
        model = cls(
            cfg["vocab"],
            n_layer=cfg["n_layer"],
            n_head=cfg["n_head"],
            n_kv_head=cfg["n_kv_head"],
            dim=cfg["dim"],
            seq_len=cfg["seq_len"],
            dropout=0.0,
            ffn_dim=cfg["ffn_dim"],
            modern=cfg["modern"],
        )
        sd = ck["state_dict"] if "state_dict" in ck else ck
        model.load_state_dict(sd)
        return model


if __name__ == "__main__":
    for name, cfg in PRESETS.items():
        m = LowLLM(vocab=16384 if name == "0.1" else 8192, seq_len=1024 if name == "0.1" else 512, **cfg)
        print(f"{name}: {m.count_params():,} params")
