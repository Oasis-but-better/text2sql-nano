"""
Decoder-only GPT-style Transformer with RoPE positional encoding.
Target: ~15M parameters. MPS-compatible.
"""

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as grad_ckpt


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    vocab_size: int                    # required, no default
    n_layer: int    = 6
    n_head: int     = 6
    d_model: int    = 384
    d_ff: int       = 1590
    max_seq_len: int = 256
    dropout: float  = 0.1
    # Vertical 5 — architecture upgrades (default OFF for checkpoint compatibility)
    use_rmsnorm: bool = False          # True → RMSNorm instead of LayerNorm
    use_swiglu: bool  = False          # True → SwiGLU MLP (h ≈ 8/3 * d_model)
    # New flags — all default to no-behavior-change for checkpoint compat
    residual_scale_init: bool = True   # GPT-2 style 1/sqrt(2*n_layer) residual scale at init
    gradient_checkpointing: bool = False  # wrap Block forward in torch.utils.checkpoint


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------

def _rope_freqs(head_dim: int, seq_len: int, device: torch.device) -> torch.Tensor:
    """Precompute cos/sin for RoPE. Returns (seq_len, head_dim)."""
    assert head_dim % 2 == 0
    theta = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(positions, theta)           # (T, head_dim/2)
    freqs = torch.cat([freqs, freqs], dim=-1)       # (T, head_dim)
    return freqs


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to x: (B, n_head, T, head_dim)."""
    cos = freqs.cos()[None, None, :, :]   # (1,1,T,head_dim)
    sin = freqs.sin()[None, None, :, :]
    return x * cos + _rotate_half(x) * sin


# ---------------------------------------------------------------------------
# Attention (with optional KV cache)
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head   = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.d_model  = cfg.d_model
        self.max_seq_len = cfg.max_seq_len

        self.qkv_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj  = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        # Cache RoPE freqs as buffer (not a parameter)
        freqs = _rope_freqs(self.head_dim, cfg.max_seq_len, device=torch.device("cpu"))
        self.register_buffer("rope_freqs", freqs, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[tuple] = None,  # (k_cache, v_cache) or None
    ) -> tuple:
        """
        Returns (output, (new_k, new_v)) always.
        kv_cache: None for full-sequence forward (training/prefill).
                  (k_cache, v_cache) tensors of shape (B, n_head, past_len, head_dim)
                  for incremental decode.
        """
        B, T, C = x.shape
        qkv = self.qkv_proj(x)                         # (B, T, 3*C)
        q, k, v = qkv.split(self.d_model, dim=-1)

        # Reshape to (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            # Incremental decode: new token(s) at positions [past_len, past_len+T)
            k_past, v_past = kv_cache
            past_len = k_past.shape[2]
            # Apply RoPE at correct positions
            freqs_q = self.rope_freqs[past_len : past_len + T].to(x.device)
            freqs_k = self.rope_freqs[past_len : past_len + T].to(x.device)
            q = apply_rope(q, freqs_q)
            k = apply_rope(k, freqs_k)
            # Concat with past
            k = torch.cat([k_past, k], dim=2)   # (B, n_head, past_len+T, head_dim)
            v = torch.cat([v_past, v], dim=2)
            # is_causal=False: query(s) legitimately attend to all past keys
            y = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=0.0,
                is_causal=False,
            )
        else:
            # Full-sequence forward (training or prefill)
            freqs = self.rope_freqs[:T].to(x.device)
            q = apply_rope(q, freqs)
            k = apply_rope(k, freqs)
            # Scaled dot-product attention (fused, causal)
            y = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                is_causal=True,
            )  # (B, n_head, T, head_dim)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_drop(self.out_proj(y))
        return out, (k, v)


# ---------------------------------------------------------------------------
# RMSNorm (Vertical 5 — used when use_rmsnorm=True)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no bias, no mean subtraction)."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., d_model)
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x.float() / rms).to(x.dtype) * self.weight


# ---------------------------------------------------------------------------
# MLP (standard GELU — used when use_swiglu=False)
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.fc1  = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.fc2  = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


# ---------------------------------------------------------------------------
# SwiGLU MLP (Vertical 5 — used when use_swiglu=True)
#
# Hidden dim h ≈ (8/3)*d_model rounded to nearest multiple of 128 so that
# parameter count ≈ standard 4*d_model FFN:
#   standard: 2 * d*4d = 8d²
#   SwiGLU:   3 * d*h  = 3 * d * (8/3)d = 8d²  ✓
# ---------------------------------------------------------------------------

def _swiglu_hidden(d_model: int) -> int:
    """Return SwiGLU hidden dim h ≈ (8/3)*d_model, rounded to nearest 128."""
    raw = (8 / 3) * d_model
    return round(raw / 128) * 128


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        h = _swiglu_hidden(cfg.d_model)
        self.gate = nn.Linear(cfg.d_model, h, bias=False)
        self.up   = nn.Linear(cfg.d_model, h, bias=False)
        self.down = nn.Linear(h, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.down(F.silu(self.gate(x)) * self.up(x)))


# ---------------------------------------------------------------------------
# Transformer Block (pre-norm)
#
# When use_rmsnorm=False and use_swiglu=False (defaults), the module tree is
# IDENTICAL to before (ln1/ln2 are LayerNorm, mlp is MLP with fc1/fc2), so
# existing checkpoints (75M/150M) load without any key mismatches.
# ---------------------------------------------------------------------------

def _make_norm(cfg: ModelConfig) -> nn.Module:
    if cfg.use_rmsnorm:
        return RMSNorm(cfg.d_model)
    return nn.LayerNorm(cfg.d_model)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1  = _make_norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.ln2  = _make_norm(cfg)
        self.mlp  = SwiGLUMLP(cfg) if cfg.use_swiglu else MLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[tuple] = None,
    ) -> tuple:
        """Returns (x, new_kv_cache)."""
        attn_out, new_kv = self.attn(self.ln1(x), kv_cache=kv_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, new_kv

    def forward_no_cache(self, x: torch.Tensor) -> torch.Tensor:
        """Gradient-checkpointing-safe forward (no KV cache, returns tensor only)."""
        attn_out, _ = self.attn(self.ln1(x), kv_cache=None)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# GPT Model
# ---------------------------------------------------------------------------

class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_drop  = nn.Dropout(cfg.dropout)
        self.blocks    = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f      = nn.LayerNorm(cfg.d_model)
        self.lm_head   = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Weight tying
        self.lm_head.weight = self.token_emb.weight

        # Init weights
        self.apply(self._init_weights)

        # Residual scaling (GPT-2 style): scale out_proj + MLP down proj
        # by 1/sqrt(2*n_layer) AFTER base init.
        # Gate: residual_scale_init=True (default). Applies to NEW models only
        # — existing checkpoints override these values on load.
        if cfg.residual_scale_init:
            scale = 1.0 / math.sqrt(2 * cfg.n_layer)
            for block in self.blocks:
                nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=0.02 * scale)
                # MLP down proj: fc2 (standard MLP) or down (SwiGLU)
                down = getattr(block.mlp, "fc2", None) or getattr(block.mlp, "down", None)
                if down is not None:
                    nn.init.normal_(down.weight, mean=0.0, std=0.02 * scale)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    # ------------------------------------------------------------------

    def forward(
        self,
        idx: torch.Tensor,                          # (B, T)
        targets: Optional[torch.Tensor] = None,     # (B, T)
        loss_mask: Optional[torch.Tensor] = None,   # (B, T) 1/0
    ):
        B, T = idx.shape
        assert T <= self.cfg.max_seq_len, f"Sequence length {T} > max_seq_len {self.cfg.max_seq_len}"

        x = self.emb_drop(self.token_emb(idx))     # (B, T, d_model)

        use_gc = self.cfg.gradient_checkpointing and self.training
        for block in self.blocks:
            if use_gc:
                x = grad_ckpt.checkpoint(block.forward_no_cache, x, use_reentrant=False)
            else:
                x, _ = block(x, kv_cache=None)

        x = self.ln_f(x)
        logits = self.lm_head(x)                   # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Standard next-token shift: predict t+1 from t
            shift_logits = logits[:, :-1, :].contiguous()   # (B, T-1, V)
            shift_targets = targets[:, 1:].contiguous()     # (B, T-1)

            if loss_mask is not None:
                shift_mask = loss_mask[:, 1:].contiguous()  # (B, T-1)
                # Per-token cross-entropy, then mask
                per_token_loss = F.cross_entropy(
                    shift_logits.view(-1, self.cfg.vocab_size),
                    shift_targets.view(-1),
                    reduction="none",
                )  # (B*(T-1),)
                per_token_loss = per_token_loss.view(B, T - 1)
                masked = per_token_loss * shift_mask.float()
                denom = shift_mask.float().sum().clamp(min=1.0)
                loss = masked.sum() / denom
            else:
                loss = F.cross_entropy(
                    shift_logits.view(-1, self.cfg.vocab_size),
                    shift_targets.view(-1),
                )

        return logits, loss

    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,          # (B, T) seed tokens
        max_new_tokens: int,
        eos_id: int,
        temperature: float = 1.0,
        greedy: bool = True,
        use_cache: bool = False,    # KV-cache incremental decode
    ) -> torch.Tensor:
        """
        Greedy/sampling autoregressive generation.

        use_cache=True: incremental KV-cache decode — O(T) per step.
        use_cache=False: full recompute each step (original behavior, fallback).
        Both paths are guaranteed bit-identical under greedy + eval().
        """
        if use_cache:
            return self._generate_cached(idx, max_new_tokens, eos_id, temperature, greedy)

        # Original full-recompute path (unchanged)
        for _ in range(max_new_tokens):
            # Crop to max_seq_len
            idx_cond = idx[:, -self.cfg.max_seq_len:]
            logits, _ = self.forward(idx_cond)
            logits = logits[:, -1, :]               # (B, vocab_size)

            if greedy:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_token], dim=1)

            # Stop if all sequences in batch have emitted eos_id
            if (next_token == eos_id).all():
                break

        return idx

    @torch.no_grad()
    def _generate_cached(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        eos_id: int,
        temperature: float,
        greedy: bool,
    ) -> torch.Tensor:
        """KV-cache incremental decode. Prefills with full sequence, then appends."""
        # --- Prefill: run full forward on the seed to populate cache ---
        T0 = idx.shape[1]
        # Can't exceed max_seq_len at start
        if T0 > self.cfg.max_seq_len:
            idx = idx[:, -self.cfg.max_seq_len:]
            T0 = idx.shape[1]

        x = self.emb_drop(self.token_emb(idx))
        kv_caches = []          # one (k, v) per layer
        for block in self.blocks:
            x, kv = block(x, kv_cache=None)  # full causal forward, stores all k,v
            kv_caches.append(kv)
        x = self.ln_f(x)
        logits_prefill = self.lm_head(x)
        logits = logits_prefill[:, -1, :]   # last position

        if greedy:
            next_token = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        idx = torch.cat([idx, next_token], dim=1)
        if (next_token == eos_id).all():
            return idx

        # --- Incremental decode: one new token at a time ---
        for _ in range(max_new_tokens - 1):
            # Check sequence length budget
            if idx.shape[1] >= self.cfg.max_seq_len:
                # Can't grow further; fall back to cropped full forward
                idx_cond = idx[:, -self.cfg.max_seq_len:]
                logits_full, _ = self.forward(idx_cond)
                logits = logits_full[:, -1, :]
                kv_caches = None   # signal: reset cache on next step (won't happen)
            else:
                x = self.token_emb(next_token)          # (B, 1, d_model)
                x = self.emb_drop(x)
                new_kv_caches = []
                for block, kv in zip(self.blocks, kv_caches):
                    x, new_kv = block(x, kv_cache=kv)
                    new_kv_caches.append(new_kv)
                kv_caches = new_kv_caches
                x = self.ln_f(x)
                logits = self.lm_head(x)[:, -1, :]

            if greedy:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_token], dim=1)
            if (next_token == eos_id).all():
                break

        return idx

    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate_beam(
        self,
        idx: torch.Tensor,   # (1, T) seed tokens — batch size MUST be 1
        max_new_tokens: int,
        eos_id: int,
        beam_width: int = 5,
    ) -> torch.Tensor:
        """Length-normalized beam search. Returns (1, T_total) best sequence.

        Scoring: sum(log_probs) / length, where length = number of generated
        tokens INCLUDING the eos_id token (if emitted). Finished beams (those
        that emitted eos_id) are held until all beams finish or max_new_tokens
        is exhausted; then best length-normalized score among finished ∪ active
        is returned.

        Prefix tokens are NOT counted in the length denominator.
        """
        assert idx.shape[0] == 1, "generate_beam requires batch size 1"
        device = idx.device

        # Each beam: (seq_tensor, cumulative_log_prob, finished)
        beams: list[tuple[torch.Tensor, float, bool]] = [(idx.clone(), 0.0, False)]
        finished: list[tuple[torch.Tensor, float]] = []

        for _ in range(max_new_tokens):
            # Separate active from done
            active = [(seq, score) for seq, score, done in beams if not done]
            if not active:
                break

            # Collect next-token log-probs for each active beam
            all_candidates: list[tuple[torch.Tensor, float]] = []
            for seq, score in active:
                idx_cond = seq[:, -self.cfg.max_seq_len:]
                logits, _ = self.forward(idx_cond)
                log_probs = F.log_softmax(logits[:, -1, :], dim=-1)  # (1, V)

                # Top-k for efficiency (k = beam_width)
                topk_lp, topk_ids = torch.topk(log_probs[0], beam_width)
                for lp, tok_id in zip(topk_lp.tolist(), topk_ids.tolist()):
                    new_seq = torch.cat(
                        [seq, torch.tensor([[tok_id]], device=device, dtype=torch.long)],
                        dim=1,
                    )
                    all_candidates.append((new_seq, score + lp))

            # Keep top beam_width by raw cumulative log-prob
            all_candidates.sort(key=lambda x: x[1], reverse=True)
            all_candidates = all_candidates[:beam_width]

            # Rebuild beams; move finished ones to finished list
            beams = []
            prefix_len = idx.shape[1]  # used for length normalization
            for seq, score in all_candidates:
                gen_len = seq.shape[1] - prefix_len
                last_tok = seq[0, -1].item()
                if last_tok == eos_id:
                    norm_score = score / max(gen_len, 1)
                    finished.append((seq, norm_score))
                else:
                    beams.append((seq, score, False))

            if not beams:
                break

        # Collect remaining active beams into finished (length-normalize)
        prefix_len = idx.shape[1]
        for seq, score, _ in beams:
            gen_len = seq.shape[1] - prefix_len
            norm_score = score / max(gen_len, 1)
            finished.append((seq, norm_score))

        # Pick best by length-normalized score
        finished.sort(key=lambda x: x[1], reverse=True)
        best_seq = finished[0][0]  # (1, T_total)
        return best_seq

    # ------------------------------------------------------------------

    def num_params(self) -> int:
        """Total trainable parameters (excluding tied lm_head duplication)."""
        # lm_head.weight is tied to token_emb.weight — count only once
        params = {id(p): p for p in self.parameters()}
        return sum(p.numel() for p in params.values())


# ---------------------------------------------------------------------------
# Quick self-test (run directly: python3 src/model.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    print("=== MPS availability ===")
    print(f"torch.backends.mps.is_available(): {torch.backends.mps.is_available()}")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}\n")

    # ---- Config ----
    cfg = ModelConfig(vocab_size=3000)
    print("=== ModelConfig defaults ===")
    print(f"  vocab_size={cfg.vocab_size}, n_layer={cfg.n_layer}, n_head={cfg.n_head}")
    print(f"  d_model={cfg.d_model}, d_ff={cfg.d_ff} (tuned from 1536→1590 to hit 12M+), max_seq_len={cfg.max_seq_len}, dropout={cfg.dropout}\n")

    model = GPT(cfg).to(device)
    n = model.num_params()
    print(f"=== num_params() = {n:,} ({n/1e6:.2f}M) ===\n")
    assert 12_000_000 <= n <= 16_000_000, f"FAIL: param count {n} outside 12–16M"
    print("PASS: param count in range\n")

    # ---- Forward pass shape ----
    B, T = 2, 32
    idx = torch.randint(0, cfg.vocab_size, (B, T), device=device)
    logits, loss = model(idx)
    assert logits.shape == (B, T, cfg.vocab_size), f"FAIL: logits shape {logits.shape}"
    assert loss is None, "FAIL: loss should be None without targets"
    print(f"PASS: forward logits shape = {logits.shape}\n")

    # ---- Loss with mask ----
    targets = torch.randint(0, cfg.vocab_size, (B, T), device=device)

    # All-ones mask
    mask_ones = torch.ones(B, T, device=device)
    _, loss_ones = model(idx, targets=targets, loss_mask=mask_ones)
    assert loss_ones is not None and loss_ones.isfinite(), "FAIL: loss_ones not finite"

    # All-zeros mask (only first position unmasked to avoid div-by-zero)
    mask_zeros = torch.zeros(B, T, device=device)
    mask_zeros[:, 1] = 1   # at least one masked-in position after shift
    _, loss_zeros = model(idx, targets=targets, loss_mask=mask_zeros)
    assert loss_zeros is not None and loss_zeros.isfinite(), "FAIL: loss_zeros not finite"

    assert not torch.isclose(loss_ones, loss_zeros), \
        f"FAIL: masked vs full-mask loss identical: {loss_ones.item():.4f} vs {loss_zeros.item():.4f}"
    print(f"PASS: loss_mask works — ones_loss={loss_ones.item():.4f}, zeros_loss={loss_zeros.item():.4f}\n")

    # ---- Overfit sanity ----
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x_of = torch.randint(0, cfg.vocab_size, (1, 64), device=device)
    t_of = torch.randint(0, cfg.vocab_size, (1, 64), device=device)

    losses = []
    for step in range(50):
        opt.zero_grad()
        _, loss_of = model(x_of, targets=t_of)
        loss_of.backward()
        opt.step()
        if step == 0 or step == 49:
            losses.append(loss_of.item())

    start_loss, end_loss = losses[0], losses[1]
    print(f"=== Overfit sanity ===")
    print(f"  start loss: {start_loss:.4f}  →  end loss: {end_loss:.4f}")
    assert end_loss < start_loss * 0.5, \
        f"FAIL: loss did not drop enough: {start_loss:.4f} -> {end_loss:.4f}"
    print("PASS: loss dropped substantially\n")

    # ---- Generate ----
    model.eval()
    prefix = torch.randint(0, cfg.vocab_size, (1, 8), device=device)
    generated = model.generate(prefix, max_new_tokens=20, eos_id=0, temperature=1.0, greedy=True)
    assert generated.shape[1] <= 8 + 20 + 1, f"FAIL: generated too long: {generated.shape}"
    assert generated.shape[1] >= 8, "FAIL: generated shorter than prefix"
    print(f"PASS: generate() output shape = {generated.shape}\n")

    print("=== ALL TESTS PASSED ===")
