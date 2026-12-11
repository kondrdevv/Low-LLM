import torch
import torch.nn as nn


class Block(nn.Module):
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


PRESETS = {
    "0.0.5": dict(n_layer=8, n_head=8, dim=480),
    "0.0.6": dict(n_layer=12, n_head=12, dim=768),
}


def _guess_heads(dim):
    """Число голов по ширине: 480 -> 8, 768 -> 12."""
    heads = max(1, round(dim / 64))
    while heads > 1 and dim % heads:
        heads -= 1
    return heads


def config_from_checkpoint(ck):
    """Восстанавливает размеры модели по сохранённым весам.

    Работает с любым чекпойнтом: 0.0.5 (8x480), 0.0.6 (12x768) и будущими.
    Число голов из весов не выводится — берётся из ck["config"] либо угадывается.
    """
    sd = ck["state_dict"] if "state_dict" in ck else ck
    dim = int(sd["tok.weight"].shape[1])
    vocab = int(sd["tok.weight"].shape[0])
    seq_len = int(sd["pos.weight"].shape[0])

    layers = {int(k.split(".")[1]) for k in sd if k.startswith("blocks.")}
    n_layer = max(layers) + 1 if layers else 0

    meta = ck.get("config", {}) if isinstance(ck, dict) else {}
    n_head = int(meta.get("n_head") or _guess_heads(dim))

    return dict(vocab=vocab, n_layer=n_layer, n_head=n_head, dim=dim, seq_len=seq_len)


class LowLLM(nn.Module):
    def __init__(self, vocab, n_layer=8, n_head=8, dim=480, seq_len=512, dropout=0.05):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(seq_len, dim)
        self.blocks = nn.ModuleList([Block(dim, n_head, dropout) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.seq_len = seq_len

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=idx.device), 1)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.ln(x))

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def from_checkpoint(cls, ck, n_head=None):
        """Собирает модель точно под сохранённые веса.

        Не зависит от умолчаний конструктора: 0.0.5 останется 8x480,
        0.0.6 — 12x768, и ни одна версия не сломается при смене пресета.
        """
        cfg = config_from_checkpoint(ck)
        if n_head:
            cfg["n_head"] = int(n_head)
        model = cls(
            cfg["vocab"],
            n_layer=cfg["n_layer"],
            n_head=cfg["n_head"],
            dim=cfg["dim"],
            seq_len=cfg["seq_len"],
            dropout=0.0,
        )
        sd = ck["state_dict"] if "state_dict" in ck else ck
        model.load_state_dict(sd)
        return model


if __name__ == "__main__":
    m = LowLLM(vocab=8192)
    print(f"params: {m.count_params():,}")
