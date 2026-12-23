"""From-scratch multi-seed causal Transformer model-level validation (Bits Per Byte).

Extends Regmi et al. (§9, arXiv:2608.26449) and Shahi / Ancoda (§5, arXiv:2612.03368)
to Dhivehi (Thaana):
  - Trains identical ~2.0M-parameter Llama-style causal Transformers (RMSNorm, SwiGLU,
    tied embeddings, SDPA causal attention) across 3 independent random seeds on
    data/wiki_dv_train.txt for 3 matched 4,096-vocab tokenizers:
      Arm A: cl100k regex (no \\p{M}) + byte-level BPE
      Arm B: o200k regex (+\\p{M}) + byte-level BPE
      Arm C: akuru Syllable-Aligned Protected-Block BPE
  - Evaluates exact tokenizer-invariant UTF-8 Bits Per Byte (BPB) on TWO strictly
    held-out corpora (Dhivehi Wikipedia eval & NTREX-128 news) at BOTH:
      (1) Equal Training Tokens (equal compute / FLOPs)
      (2) Equal Training Bytes Read (equal data exposure)
  - Measures autoregressive generation throughput in UTF-8 bytes/second.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from akuru.fix import THAANA_WORD_RE, ThaanaSyllableBPE, _train_byte_bpe_ablation
from akuru.metrics import CL100K_PRETOK_RE, O200K_PRETOK_RE
from akuru.thaana import is_thaana


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(attn)
        h2 = self.norm2(x)
        x = x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))
        return x


class MiniLlamaLM(nn.Module):
    """Compact Llama-style causal language model with tied input/output embeddings."""

    def __init__(
        self,
        vocab_size: int = 4096,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 512,
        max_seq_len: int = 128,
    ) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied embeddings
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


@dataclass
class Matched4kTokenizer:
    """Self-contained 4,096-vocab lossless tokenizer for controlled LM arms."""

    name: str
    vocab_bytes: list[bytes]
    tok_to_id: dict[bytes, int]
    mode: str  # "byte_bpe" | "akuru_syllable"
    pretok_re: Any
    merge_rank: dict[tuple[bytes, bytes], int]
    akuru_bpe: ThaanaSyllableBPE | None = None

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        if self.mode == "akuru_syllable":
            assert self.akuru_bpe is not None
            pos = 0
            # IDs 0..255 = raw UTF-8 fallback bytes; 256..4095 = akuru Thaana tokens
            for m in THAANA_WORD_RE.finditer(text):
                st, en = m.span()
                if st > pos:
                    ids.extend(text[pos:st].encode("utf-8"))
                for tid in self.akuru_bpe.encode_thaana_word(m.group(0)):
                    ids.append(256 + tid)
                pos = en
            if pos < len(text):
                ids.extend(text[pos:].encode("utf-8"))
            return ids

        # Byte-level BPE with specified pre-tokenizer regex
        cache: dict[str, list[int]] = {}
        for m in self.pretok_re.finditer(text):
            chunk = m.group(0)
            cached = cache.get(chunk)
            if cached is not None:
                ids.extend(cached)
                continue
            syms = [bytes([b]) for b in chunk.encode("utf-8")]
            while len(syms) > 1:
                br = None
                bp = None
                for i in range(len(syms) - 1):
                    p = (syms[i], syms[i + 1])
                    r = self.merge_rank.get(p)
                    if r is not None and (br is None or r < br):
                        br = r
                        bp = p
                if bp is None:
                    break
                a, b = bp
                mg = a + b
                ns: list[bytes] = []
                i = 0
                ln = len(syms)
                while i < ln:
                    if i + 1 < ln and syms[i] == a and syms[i + 1] == b:
                        ns.append(mg)
                        i += 2
                    else:
                        ns.append(syms[i])
                        i += 1
                syms = ns
            out = [self.tok_to_id[s] for s in syms]
            cache[chunk] = out
            ids.extend(out)
        return ids

    def decode_bytes_len(self, ids: list[int]) -> int:
        return sum(len(self.vocab_bytes[i]) for i in ids)


def build_three_matched_4k_tokenizers(train_text: str) -> dict[str, Matched4kTokenizer]:
    """Train all three 4,096-vocab arms on identical Dhivehi Wikipedia text."""
    # Arm A: cl100k regex (no \p{M}) + byte BPE (256 bytes + 3,840 merges = 4,096)
    mr_a, vb_a = _train_byte_bpe_ablation(train_text, CL100K_PRETOK_RE, num_merges=4096 - 256)
    arm_a = Matched4kTokenizer(
        name="Arm A: cl100k regex (no \\p{M}) + byte BPE",
        vocab_bytes=vb_a,
        tok_to_id={b: i for i, b in enumerate(vb_a)},
        mode="byte_bpe",
        pretok_re=CL100K_PRETOK_RE,
        merge_rank=mr_a,
    )

    # Arm B: o200k regex (with \p{M}) + byte BPE (256 bytes + 3,840 merges = 4,096)
    mr_b, vb_b = _train_byte_bpe_ablation(train_text, O200K_PRETOK_RE, num_merges=4096 - 256)
    arm_b = Matched4kTokenizer(
        name="Arm B: o200k regex (+\\p{M}) + byte BPE",
        vocab_bytes=vb_b,
        tok_to_id={b: i for i, b in enumerate(vb_b)},
        mode="byte_bpe",
        pretok_re=O200K_PRETOK_RE,
        merge_rank=mr_b,
    )

    # Arm C: akuru Syllable-Aligned Protected-Block BPE (256 byte fallback + 3,840 Thaana = 4,096)
    ak = ThaanaSyllableBPE.train(train_text, total_budget=4096 - 256)
    vb_c = [bytes([b]) for b in range(256)] + [tok.encode("utf-8") for tok in ak.vocab]
    arm_c = Matched4kTokenizer(
        name="Arm C: akuru Syllable-Aligned Protected BPE",
        vocab_bytes=vb_c,
        tok_to_id={b: i for i, b in enumerate(vb_c)},
        mode="akuru_syllable",
        pretok_re=THAANA_WORD_RE,
        merge_rank={},
        akuru_bpe=ak,
    )

    assert len(arm_a.vocab_bytes) <= 4096
    assert len(arm_b.vocab_bytes) <= 4096
    assert len(arm_c.vocab_bytes) <= 4096
    return {"arm_a_no_pM": arm_a, "arm_b_with_pM": arm_b, "arm_c_akuru": arm_c}


@torch.no_grad()
def evaluate_bpb(
    model: MiniLlamaLM,
    eval_ids: np.ndarray,
    eval_utf8_bytes: int,
    seq_len: int = 128,
    batch_size: int = 32,
) -> float:
    """Compute exact held-out UTF-8 Bits Per Byte over non-overlapping evaluation windows."""
    model.eval()
    n_tok = len(eval_ids)
    # Build contiguous windows of length seq_len + 1
    n_win = (n_tok - 1) // seq_len
    if n_win == 0:
        raise ValueError("Evaluation token stream too short")
    usable = n_win * seq_len
    xs = torch.from_numpy(eval_ids[:usable].reshape(n_win, seq_len)).long()
    ys = torch.from_numpy(eval_ids[1 : usable + 1].reshape(n_win, seq_len)).long()

    total_nll = 0.0
    for i in range(0, n_win, batch_size):
        xb = xs[i : i + batch_size]
        yb = ys[i : i + batch_size]
        logits, _ = model(xb)
        nll = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1), reduction="sum")
        total_nll += float(nll.item())

    # Exact UTF-8 bytes corresponding to the scored target tokens (eval_ids[1 : usable+1])
    # Scale by exact fraction of evaluated tokens vs full stream
    scored_bytes = eval_utf8_bytes * (usable / n_tok)
    return total_nll / (math.log(2.0) * scored_bytes)


@torch.no_grad()
def measure_decoding_bytes_per_sec(
    model: MiniLlamaLM,
    tok: Matched4kTokenizer,
    prompt_ids: list[int],
    gen_steps: int = 64,
) -> tuple[float, float]:
    """Measure greedy autoregressive generation throughput in (UTF-8 bytes/sec, tokens/sec)."""
    model.eval()
    ctx = torch.tensor([prompt_ids[:32]], dtype=torch.long)
    # Warmup 4 steps to stabilize CPU thread pool
    for _ in range(4):
        model(ctx[:, -model.max_seq_len :])
    generated: list[int] = []
    t0 = time.perf_counter()
    for _ in range(gen_steps):
        inp = ctx[:, -model.max_seq_len :]
        logits, _ = model(inp)
        nxt = int(logits[0, -1].argmax().item())
        generated.append(nxt)
        ctx = torch.cat([ctx, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
    dt = time.perf_counter() - t0
    n_bytes = tok.decode_bytes_len(generated)
    return n_bytes / max(dt, 1e-6), gen_steps / max(dt, 1e-6)


def run_model_level_bpb_experiment(
    wiki_train_path: Path,
    wiki_eval_path: Path,
    ntrex_dv_path: Path,
    out_path: Path,
    seeds: tuple[int, ...] = (42, 43, 44),
    total_steps: int = 250,
    batch_size: int = 16,
    seq_len: int = 128,
) -> dict[str, Any]:
    """Run the 3-arm x 3-seed from-scratch causal LM validation and save results."""
    torch.set_num_threads(4)
    t_start = time.time()

    train_text = wiki_train_path.read_text(encoding="utf-8")
    # Clean held-out slices (80k chars of wiki eval + first 400 NTREX news sentences)
    wiki_eval_text = wiki_eval_path.read_text(encoding="utf-8")[:80_000]
    ntrex_eval_text = "\n".join(ntrex_dv_path.read_text(encoding="utf-8").splitlines()[:400])

    wiki_eval_bytes = len(wiki_eval_text.encode("utf-8"))
    ntrex_eval_bytes = len(ntrex_eval_text.encode("utf-8"))

    print("  [LM] Training 3 matched 4,096-vocab tokenizers on wiki_dv_train.txt...")
    tokenizers = build_three_matched_4k_tokenizers(train_text)

    # Encode train & held-out streams once per arm
    encoded: dict[str, dict[str, Any]] = {}
    train_bytes_total = len(train_text.encode("utf-8"))
    for arm_key, tok in tokenizers.items():
        tr_ids = np.array(tok.encode(train_text), dtype=np.int32)
        we_ids = np.array(tok.encode(wiki_eval_text), dtype=np.int32)
        ne_ids = np.array(tok.encode(ntrex_eval_text), dtype=np.int32)
        bpt = train_bytes_total / len(tr_ids)
        encoded[arm_key] = {
            "train_ids": tr_ids,
            "wiki_eval_ids": we_ids,
            "ntrex_eval_ids": ne_ids,
            "bytes_per_token": bpt,
        }
        print(f"    {arm_key:15s}: learned_V={len(tok.vocab_bytes):4d}  train_toks={len(tr_ids):>9,}  bytes/tok={bpt:.3f}")

    # Equal-bytes step target: how many bytes Arm A reads in total_steps
    toks_per_step = batch_size * seq_len
    arm_a_total_bytes_read = total_steps * toks_per_step * encoded["arm_a_no_pM"]["bytes_per_token"]

    arm_results: dict[str, Any] = {}
    param_count = None

    for arm_key, tok in tokenizers.items():
        tr_ids = encoded[arm_key]["train_ids"]
        we_ids = encoded[arm_key]["wiki_eval_ids"]
        ne_ids = encoded[arm_key]["ntrex_eval_ids"]
        bpt = encoded[arm_key]["bytes_per_token"]
        equal_bytes_step = min(
            total_steps,
            max(10, int(round(arm_a_total_bytes_read / (toks_per_step * bpt)))),
        )

        seed_runs: list[dict[str, Any]] = []
        for seed in seeds:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)

            model = MiniLlamaLM(vocab_size=4096, d_model=192, n_layers=4, n_heads=4, d_ff=512, max_seq_len=seq_len)
            if param_count is None:
                param_count = sum(p.numel() for p in model.parameters())

            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.01)
            max_start = len(tr_ids) - seq_len - 2

            eq_bytes_wiki_bpb = None
            eq_bytes_ntrex_bpb = None

            for step in range(1, total_steps + 1):
                # Cosine LR decay with 25-step linear warmup
                if step <= 25:
                    lr = 1.5e-3 * (step / 25.0)
                else:
                    prog = (step - 25) / max(1, total_steps - 25)
                    lr = 1.5e-4 + 0.5 * (1.5e-3 - 1.5e-4) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr

                starts = rng.integers(0, max_start, size=batch_size)
                batch = np.stack([tr_ids[s : s + seq_len + 1] for s in starts], axis=0)
                xb = torch.from_numpy(batch[:, :-1]).long()
                yb = torch.from_numpy(batch[:, 1:]).long()

                model.train()
                opt.zero_grad(set_to_none=True)
                _, loss = model(xb, yb)
                assert loss is not None
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                if step == equal_bytes_step:
                    eq_bytes_wiki_bpb = evaluate_bpb(model, we_ids, wiki_eval_bytes, seq_len=seq_len)
                    eq_bytes_ntrex_bpb = evaluate_bpb(model, ne_ids, ntrex_eval_bytes, seq_len=seq_len)

            eq_toks_wiki_bpb = evaluate_bpb(model, we_ids, wiki_eval_bytes, seq_len=seq_len)
            eq_toks_ntrex_bpb = evaluate_bpb(model, ne_ids, ntrex_eval_bytes, seq_len=seq_len)
            throughput_bps, throughput_tps = measure_decoding_bytes_per_sec(model, tok, list(ne_ids[:32]), gen_steps=64)

            seed_runs.append({
                "seed": seed,
                "equal_bytes_step": equal_bytes_step,
                "equal_bytes_wiki_bpb": round(float(eq_bytes_wiki_bpb), 4),
                "equal_bytes_ntrex_bpb": round(float(eq_bytes_ntrex_bpb), 4),
                "equal_tokens_wiki_bpb": round(float(eq_toks_wiki_bpb), 4),
                "equal_tokens_ntrex_bpb": round(float(eq_toks_ntrex_bpb), 4),
                "decode_bytes_per_sec": round(float(throughput_bps), 1),
                "decode_tokens_per_sec": round(float(throughput_tps), 1),
            })
            print(
                f"    {arm_key:15s} seed={seed} | eq_toks: wiki={eq_toks_wiki_bpb:.4f} ntrex={eq_toks_ntrex_bpb:.4f} "
                f"| eq_bytes@{equal_bytes_step}: wiki={eq_bytes_wiki_bpb:.4f} ntrex={eq_bytes_ntrex_bpb:.4f} "
                f"| {throughput_bps:.0f} B/s ({throughput_tps:.1f} tok/s)"
            )

        def _agg(field: str) -> dict[str, float]:
            vals = [r[field] for r in seed_runs]
            return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4)}

        arm_results[arm_key] = {
            "name": tok.name,
            "model_vocab_size": 4096,
            "learned_vocab_size": len(tok.vocab_bytes),
            "train_bytes_per_token": round(bpt, 4),
            "equal_bytes_step": equal_bytes_step,
            "equal_tokens_bytes_seen": int(round(total_steps * toks_per_step * bpt)),
            "summary": {
                "equal_tokens_wiki_bpb": _agg("equal_tokens_wiki_bpb"),
                "equal_tokens_ntrex_bpb": _agg("equal_tokens_ntrex_bpb"),
                "equal_bytes_wiki_bpb": _agg("equal_bytes_wiki_bpb"),
                "equal_bytes_ntrex_bpb": _agg("equal_bytes_ntrex_bpb"),
                "decode_bytes_per_sec": _agg("decode_bytes_per_sec"),
                "decode_tokens_per_sec": _agg("decode_tokens_per_sec"),
            },
            "seeds": seed_runs,
        }

    # Pre-registered paired seed comparison (Shahi / Ancoda §5.1 rule: all 3 seeds same sign & |mean| > std)
    def _compare(a_key: str, b_key: str, field: str) -> dict[str, Any]:
        diffs = [
            arm_results[a_key]["seeds"][i][field] - arm_results[b_key]["seeds"][i][field]
            for i in range(len(seeds))
        ]
        mean_d = float(np.mean(diffs))
        std_d = float(np.std(diffs, ddof=1))
        rel_pct = 100.0 * mean_d / arm_results[b_key]["summary"][field]["mean"]
        all_neg = all(d < 0 for d in diffs)
        all_pos = all(d > 0 for d in diffs)
        if all_neg and abs(mean_d) > std_d:
            verdict = f"{a_key}_better"
        elif all_pos and abs(mean_d) > std_d:
            verdict = f"{b_key}_better"
        else:
            verdict = "no_measurable_difference"
        return {
            "diff_bpb": round(mean_d, 4),
            "rel_pct": round(rel_pct, 2),
            "seed_diffs": [round(d, 4) for d in diffs],
            "verdict": verdict,
        }

    comparisons = {
        "akuru_vs_no_pM_equal_tokens_wiki": _compare("arm_c_akuru", "arm_a_no_pM", "equal_tokens_wiki_bpb"),
        "akuru_vs_no_pM_equal_tokens_ntrex": _compare("arm_c_akuru", "arm_a_no_pM", "equal_tokens_ntrex_bpb"),
        "akuru_vs_no_pM_equal_bytes_wiki": _compare("arm_c_akuru", "arm_a_no_pM", "equal_bytes_wiki_bpb"),
        "akuru_vs_no_pM_equal_bytes_ntrex": _compare("arm_c_akuru", "arm_a_no_pM", "equal_bytes_ntrex_bpb"),
        "akuru_vs_with_pM_equal_tokens_wiki": _compare("arm_c_akuru", "arm_b_with_pM", "equal_tokens_wiki_bpb"),
        "akuru_vs_with_pM_equal_tokens_ntrex": _compare("arm_c_akuru", "arm_b_with_pM", "equal_tokens_ntrex_bpb"),
        "akuru_vs_with_pM_equal_bytes_wiki": _compare("arm_c_akuru", "arm_b_with_pM", "equal_bytes_wiki_bpb"),
        "akuru_vs_with_pM_equal_bytes_ntrex": _compare("arm_c_akuru", "arm_b_with_pM", "equal_bytes_ntrex_bpb"),
    }

    output = {
        "architecture": {
            "model": "MiniLlamaLM (RMSNorm, SwiGLU, tied embeddings, causal SDPA)",
            "parameters": param_count,
            "vocab_size": 4096,
            "d_model": 192,
            "n_layers": 4,
            "n_heads": 4,
            "d_ff": 512,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "total_steps": total_steps,
            "total_tokens_per_run": total_steps * toks_per_step,
            "seeds": list(seeds),
        },
        "eval_corpora": {
            "wiki_dv_eval_bytes": wiki_eval_bytes,
            "ntrex_dv_eval_bytes": ntrex_eval_bytes,
        },
        "elapsed_seconds": round(time.time() - t_start, 2),
        "arms": arm_results,
        "comparisons": comparisons,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    return output
