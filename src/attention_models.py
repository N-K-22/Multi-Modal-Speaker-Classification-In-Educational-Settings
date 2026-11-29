"""Attention-based INTERMEDIATE FUSION modules (each its own class) + the model factory.

All of them subclass `IntermediateFusion` (see multimodal_model.py), exactly like `ConcatMLPFusion`, so every
fusion type plugs into the same encoders -> fusion -> classifier pipeline:

  concat_mlp        ConcatMLPFusion            [text CLS ; audio pooled] -> MLP
  cross_attention   CrossAttentionFusion       text tokens (queries) attend over audio frames (keys/values)
  dual_head         DualHeadAttentionFusion    two heads: text->audio AND audio->text, outputs concatenated
  multihead_concat  MultiHeadConcatFusion      N independent single-head cross-attentions, outputs concatenated

With keep_fusion_residual=True (default) the pooled [text CLS ; audio pooled] vectors are concatenated to the
attention output, so plain concatenation fusion stays the core and attention is an add-on."""
from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from .multimodal_model import (ConcatMLPFusion, IntermediateFusion, MultiModalClassifier, TransformerMultiModal,
                               masked_mean)

MODEL_TYPES = ("concat_mlp", "cross_attention", "dual_head", "multihead_concat")
ATTENTION_TYPES = MODEL_TYPES[1:]


class CrossAttentionBlock(nn.Module):
    """query sequence attends to context sequence; returns the masked-mean pooled, residual+LayerNorm output."""

    def __init__(self, q_dim, kv_dim, attn_dim, num_heads, dropout):
        super().__init__()
        self.q_proj, self.kv_proj = nn.Linear(q_dim, attn_dim), nn.Linear(kv_dim, attn_dim)
        self.attn = nn.MultiheadAttention(attn_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(attn_dim)

    def forward(self, q, q_mask, kv, kv_mask):
        q, kv = self.q_proj(q), self.kv_proj(kv)
        out, _ = self.attn(q, kv, kv, key_padding_mask=~kv_mask, need_weights=False)
        return masked_mean(self.norm(q + out), q_mask)


class _AttentionFusion(IntermediateFusion, ABC):
    """Shared logic: attention output (+ optional pooled concat residual) -> mix() -> shared MLP projection."""

    def __init__(self, audio_dim, text_dim, attn_out_dim, fusion_dim, dropout, use_layernorm,
                 audio_pool, text_pool, keep_fusion_residual):
        in_dim = attn_out_dim + (audio_dim + text_dim if keep_fusion_residual else 0)
        super().__init__(in_dim, fusion_dim, dropout, use_layernorm, audio_pool, text_pool)
        self.keep_fusion_residual = keep_fusion_residual

    @abstractmethod
    def attend(self, a_seq, a_mask, t_seq, t_mask):
        """-> (batch, attn_out_dim) attention-based cross-modal features."""

    def mix(self, a_seq, a_mask, t_seq, t_mask):
        feats = [self.attend(a_seq, a_mask, t_seq, t_mask)]
        if self.keep_fusion_residual:
            feats += [self.pool_text(t_seq, t_mask), self.pool_audio(a_seq, a_mask)]
        return torch.cat(feats, dim=1)


class CrossAttentionFusion(_AttentionFusion):
    def __init__(self, audio_dim, text_dim, fusion_dim=512, attn_dim=256, num_heads=4, dropout=0.3,
                 use_layernorm=True, audio_pool="max", text_pool="cls", keep_fusion_residual=True, attn_dropout=0.1):
        super().__init__(audio_dim, text_dim, attn_dim, fusion_dim, dropout, use_layernorm,
                         audio_pool, text_pool, keep_fusion_residual)
        self.t2a = CrossAttentionBlock(text_dim, audio_dim, attn_dim, num_heads, attn_dropout)

    def attend(self, a_seq, a_mask, t_seq, t_mask):
        return self.t2a(t_seq, t_mask, a_seq, a_mask)


class DualHeadAttentionFusion(_AttentionFusion):
    def __init__(self, audio_dim, text_dim, fusion_dim=512, attn_dim=256, num_heads=4, dropout=0.3,
                 use_layernorm=True, audio_pool="max", text_pool="cls", keep_fusion_residual=True, attn_dropout=0.1):
        super().__init__(audio_dim, text_dim, 2 * attn_dim, fusion_dim, dropout, use_layernorm,
                         audio_pool, text_pool, keep_fusion_residual)
        self.t2a = CrossAttentionBlock(text_dim, audio_dim, attn_dim, num_heads, attn_dropout)
        self.a2t = CrossAttentionBlock(audio_dim, text_dim, attn_dim, num_heads, attn_dropout)

    def attend(self, a_seq, a_mask, t_seq, t_mask):
        return torch.cat([self.t2a(t_seq, t_mask, a_seq, a_mask),
                          self.a2t(a_seq, a_mask, t_seq, t_mask)], dim=1)


class MultiHeadConcatFusion(_AttentionFusion):
    """num_heads independent single-head cross-attentions (own Q/K/V projections, head_dim = attn_dim/num_heads);
    pooled outputs are concatenated (no shared output projection)."""

    def __init__(self, audio_dim, text_dim, fusion_dim=512, attn_dim=256, num_heads=4, dropout=0.3,
                 use_layernorm=True, audio_pool="max", text_pool="cls", keep_fusion_residual=True, attn_dropout=0.1):
        assert attn_dim % num_heads == 0, "attn_dim must be divisible by num_heads"
        head_dim = attn_dim // num_heads
        super().__init__(audio_dim, text_dim, head_dim * num_heads, fusion_dim, dropout, use_layernorm,
                         audio_pool, text_pool, keep_fusion_residual)
        self.heads = nn.ModuleList(
            [CrossAttentionBlock(text_dim, audio_dim, head_dim, 1, attn_dropout) for _ in range(num_heads)])

    def attend(self, a_seq, a_mask, t_seq, t_mask):
        return torch.cat([h(t_seq, t_mask, a_seq, a_mask) for h in self.heads], dim=1)


FUSION_MODULES = {"concat_mlp": ConcatMLPFusion, "cross_attention": CrossAttentionFusion,
                  "dual_head": DualHeadAttentionFusion, "multihead_concat": MultiHeadConcatFusion}


class AttentionMultiModal(MultiModalClassifier):
    """Encoders -> attention-based INTERMEDIATE fusion module -> classifier (fusion_type picks the module)."""

    def __init__(self, audio_encoder, text_encoder, fusion_type="cross_attention", fusion_dim=512,
                 attn_dim=256, num_heads=4, num_classes=2, dropout=0.3, unfreeze_last=2,
                 audio_pool="max", text_pool="cls", keep_fusion_residual=True, use_layernorm=True):
        assert fusion_type in ATTENTION_TYPES, f"fusion_type must be one of {list(ATTENTION_TYPES)}"
        cls = FUSION_MODULES[fusion_type]
        factory = lambda ad, td: cls(ad, td, fusion_dim=fusion_dim, attn_dim=attn_dim, num_heads=num_heads,
                                     dropout=dropout, use_layernorm=use_layernorm, audio_pool=audio_pool,
                                     text_pool=text_pool, keep_fusion_residual=keep_fusion_residual)
        super().__init__(audio_encoder, text_encoder, factory, num_classes, unfreeze_last)
        self.fusion_type = fusion_type


_COMMON = {"fusion_dim", "num_classes", "dropout", "unfreeze_last", "audio_pool", "text_pool", "use_layernorm"}
_CONCAT_ONLY = {"modality"}
_ATTN_ONLY = {"attn_dim", "num_heads", "keep_fusion_residual"}


def build_model(model_type, audio_encoder, text_encoder, **kw):
    """model_type in MODEL_TYPES. Irrelevant keyword arguments are ignored, so one config dict works for all."""
    assert model_type in MODEL_TYPES, f"unknown model_type {model_type}; choose from {MODEL_TYPES}"
    if model_type == "concat_mlp":
        kw = {k: v for k, v in kw.items() if k in _COMMON | _CONCAT_ONLY}
        return TransformerMultiModal(audio_encoder, text_encoder, **kw)
    kw = {k: v for k, v in kw.items() if k in _COMMON | _ATTN_ONLY}
    return AttentionMultiModal(audio_encoder, text_encoder, fusion_type=model_type, **kw)