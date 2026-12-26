import json
import re
from collections import Counter
from pathlib import Path

SEP = "\u2581"

BASE = (
    ["<unk>"]
    + [chr(c) for c in range(ord("а"), ord("я") + 1)]
    + ["ё"]
    + [chr(c) for c in range(ord("a"), ord("z") + 1)]
    + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    + [str(d) for d in range(10)]
    + list(" .,!?-«»():;\"'/\n\r\t<>_=")
    + [SEP]
)

TOKEN_RE = re.compile(r"\n|[^\W\d_]+|\d+|[^\s\w]", re.UNICODE)


def split_words(text):
    words = []
    for tok in TOKEN_RE.findall(text):
        if tok == "\n" or not tok.strip():
            continue
        if tok[0].isalnum() or tok[0] == "_":
            words.append(SEP + tok)
        else:
            words.append(tok)
    return words


class BPE:
    def __init__(self, vocab, merges):
        self.vocab = list(vocab)
        self.merges = {tuple(k): v for k, v in merges}
        self.stoi = {s: i for i, s in enumerate(self.vocab)}
        self.itos = {i: s for s, i in self.stoi.items()}
        self._rank = {k: i for i, k in enumerate(self.merges)}
        self.unk = self.stoi.get("<unk>", 0)

    @classmethod
    def train(cls, text, vocab_size=16384, max_words=80_000, sample_chars=30_000_000, log=None):
        counts = Counter()
        chunk = 1_000_000
        limit = min(len(text), sample_chars)
        for i in range(0, limit, chunk):
            counts.update(split_words(text[i:i + chunk]))
        top = [w for w, _ in counts.most_common(max_words)]
        if log:
            log(
                f"bpe: sample {limit / 1e6:.0f}M chars, unique words {len(counts):,}, "
                f"learning on top {len(top):,} -> vocab {vocab_size}"
            )
        vocab = list(dict.fromkeys(BASE))
        merges = []
        banned = set()
        word_syms = []
        for w in top:
            syms = list(w)
            for s in syms:
                if s not in vocab:
                    vocab.append(s)
            word_syms.append((syms, counts[w]))

        while len(vocab) < vocab_size:
            pairs = Counter()
            for syms, n in word_syms:
                for i in range(len(syms) - 1):
                    pairs[(syms[i], syms[i + 1])] += n
            if not pairs:
                break
            pick = None
            for cand, _cnt in pairs.most_common():
                if cand in banned:
                    continue
                pick = cand
                break
            if pick is None:
                break
            a, b = pick
            new = a + b
            if new in vocab:
                banned.add((a, b))
                continue
            vocab.append(new)
            merges.append(((a, b), new))
            updated = []
            for syms, n in word_syms:
                out, i = [], 0
                while i < len(syms):
                    if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
                        out.append(new)
                        i += 2
                    else:
                        out.append(syms[i])
                        i += 1
                updated.append((out, n))
            word_syms = updated
        return cls(vocab, merges)

    def encode_word(self, word):
        if word in self.stoi:
            return [self.stoi[word]]
        syms = [s for s in word]
        syms = [s if s in self.stoi else "_" for s in syms]
        while len(syms) > 1:
            best_i, best_rank = -1, 1 << 30
            for i in range(len(syms) - 1):
                r = self._rank.get((syms[i], syms[i + 1]))
                if r is not None and r < best_rank:
                    best_i, best_rank = i, r
            if best_i < 0:
                break
            merged = self.merges[(syms[best_i], syms[best_i + 1])]
            syms = syms[:best_i] + [merged] + syms[best_i + 2:]
        return [self.stoi.get(s, self.stoi.get("_", 0)) for s in syms]

    def encode(self, text):
        out = []
        for tok in TOKEN_RE.findall(text):
            if tok == "\n":
                out.append(self.stoi.get("\n", 0))
            elif tok.strip() and (tok[0].isalnum() or tok[0] == "_"):
                out.extend(self.encode_word(SEP + tok))
            else:
                out.append(self.stoi.get(tok, self.unk))
        return out

    def encode_batch(self, text, chunk_chars=2_000_000, progress=None):
        """encode() с кэшем слов: на больших корпусах даёт 5-20x.

        Тот же результат, что и encode(), но каждое уникальное слово
        кодируется один раз, а не на каждом вхождении. Идёт кусками,
        чтобы не держать весь текст и результат в памяти сразу.
        """
        cache = {}
        stoi = self.stoi
        nl = stoi.get("\n", 0)
        w0 = stoi.get("_", 0)
        findall = TOKEN_RE.findall
        total = len(text)
        done = 0

        while done < total:
            end = min(done + chunk_chars, total)
            if end < total:
                cut = text.rfind("\n\n", done, end)
                if cut > done:
                    end = cut + 2
            part = text[done:end]
            out = []
            for tok in findall(part):
                if tok == "\n":
                    out.append(nl)
                elif tok[0].isalnum() or tok[0] == "_":
                    w = SEP + tok
                    ids = cache.get(w)
                    if ids is None:
                        ids = self.encode_word(w) if w not in stoi else [stoi[w]]
                        cache[w] = ids
                    out.extend(ids)
                else:
                    out.append(stoi.get(tok, w0))
            yield out
            done = end
            if progress:
                progress(done, total, len(cache))

    def encode_to_array(self, text, dtype="uint16", chunk_chars=2_000_000, log_every=10):
        """Кодирует текст кусками и возвращает один numpy-массив."""
        import numpy as np

        t0 = __import__("time").time()
        parts = []
        chunk = 0
        for ids in self.encode_batch(text, chunk_chars):
            parts.append(np.asarray(ids, dtype=np.dtype(dtype)))
            chunk += 1
            if chunk % log_every == 0:
                n = sum(len(p) for p in parts)
                done_chars = chunk * chunk_chars
                speed = done_chars / max(1e-6, __import__("time").time() - t0)
                print(
                    f"  encoded {done_chars / 1e6:.0f}M chars -> {n / 1e6:.1f}M tokens "
                    f"({speed / 1e3:.0f}k chars/s)",
                    flush=True,
                )
        return np.concatenate(parts) if parts else np.asarray([], dtype=np.dtype(dtype))


    def decode(self, ids):
        return "".join(self.itos.get(i, "") for i in ids).replace(SEP, " ")

    def save(self, path):
        Path(path).write_text(
            json.dumps(
                {"vocab": self.vocab, "merges": [[list(k), v] for k, v in self.merges.items()]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["vocab"], [(tuple(k), v) for k, v in d["merges"]])
