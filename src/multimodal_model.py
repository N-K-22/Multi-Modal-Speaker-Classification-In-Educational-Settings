"""Intermediate-fusion multimodal classifier.

    audio -> wav2vec2 encoder --\
                                 >-- INTERMEDIATE FUSION MODULE --> joint vector --> Linear classifier
    text  -> BERT encoder -------/

Each encoder produces a hidden-state sequence (audio frames / text tokens). The fusion module combines those
intermediate representations - after feature extraction, before the decision layer - into ONE joint vector.
Every fusion type (concat+MLP here, cross-attention / dual-head / multi-head-concat in attention_models.py)
is an `IntermediateFusion` subclass with the same interface and the same MLP projection, so the encoders,
classifier and training recipe are identical and only the fusion mechanism changes.

The audio (wav2vec2) and text (BERT) encoders are loaded from the fine-tuned folders, are frozen except for
the last `unfreeze_last` transformer layers (default 2), and give 768-d features, as in the original code."""
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from transformers import AutoModel


def masked_mean(x, mask):
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp(min=1.0)


def masked_max(x, mask):
    return x.masked_fill(~mask.unsqueeze(-1), torch.finfo(x.dtype).min).max(dim=1).values


def _layers(encoder):
    enc = encoder.encoder
    return enc.layers if hasattr(enc, "layers") else enc.layer   # wav2vec2: .layers, BERT: .layer


def fusion_mlp(in_dim, fusion_dim, dropout, use_layernorm=True):
    layers = [nn.Linear(in_dim, fusion_dim)]
    if use_layernorm:
        layers.append(nn.LayerNorm(fusion_dim))
    layers += [nn.ReLU(), nn.Dropout(dropout)]
    return nn.Sequential(*layers)


class IntermediateFusion(nn.Module, ABC):
    """Base class of every fusion module (abstract: it cannot be instantiated on its own).

    A subclass only implements `mix()` - how the audio and text hidden states are combined into one vector of
    size `in_dim`. forward() then applies the shared MLP projection to `fusion_dim` (the joint representation)."""

    fusion_stage = "intermediate"

    def __init__(self, in_dim, fusion_dim=512, dropout=0.3, use_layernorm=True, audio_pool="max", text_pool="cls"):
        super().__init__()
        self.out_dim = fusion_dim
        self.audio_pool, self.text_pool = audio_pool, text_pool
        self.projection = fusion_mlp(in_dim, fusion_dim, dropout, use_layernorm)

    def pool_audio(self, a_seq, a_mask):
        return masked_max(a_seq, a_mask) if self.audio_pool == "max" else masked_mean(a_seq, a_mask)

    def pool_text(self, t_seq, t_mask):
        return t_seq[:, 0, :] if self.text_pool == "cls" else masked_mean(t_seq, t_mask)

    @abstractmethod
    def mix(self, a_seq, a_mask, t_seq, t_mask):
        """-> (batch, in_dim) tensor combining the two modalities."""

    def forward(self, a_seq, a_mask, t_seq, t_mask):
        return self.projection(self.mix(a_seq, a_mask, t_seq, t_mask))


class ConcatMLPFusion(IntermediateFusion):
    """Intermediate fusion by CONCATENATION + MLP: [text CLS ; pooled audio] -> Linear/LayerNorm/ReLU/Dropout.
    modality='audio' or 'text' gives unimodal baselines through the very same module (used in the ablation)."""

    def __init__(self, audio_dim, text_dim, fusion_dim=512, dropout=0.3, use_layernorm=True,
                 audio_pool="max", text_pool="cls", modality="both"):
        use_audio, use_text = modality in ("both", "audio"), modality in ("both", "text")
        super().__init__((audio_dim if use_audio else 0) + (text_dim if use_text else 0), fusion_dim,
                         dropout, use_layernorm, audio_pool, text_pool)
        self.modality, self.use_audio, self.use_text = modality, use_audio, use_text

    def mix(self, a_seq, a_mask, t_seq, t_mask):
        parts = []
        if self.use_text:
            parts.append(self.pool_text(t_seq, t_mask))
        if self.use_audio:
            parts.append(self.pool_audio(a_seq, a_mask))
        return torch.cat(parts, dim=1)


class MultiModalClassifier(nn.Module):
    """Encoders -> intermediate fusion module -> classifier. `fusion_factory(audio_dim, text_dim)` builds the fusion."""

    fusion_stage = "intermediate"

    def __init__(self, audio_encoder, text_encoder, fusion_factory, num_classes=2, unfreeze_last=2,
                 use_audio=True, use_text=True):
        super().__init__()
        load = lambda x: x if isinstance(x, nn.Module) else AutoModel.from_pretrained(x)
        self.audio_encoder, self.text_encoder = load(audio_encoder), load(text_encoder)
        self.audio_dim = self.audio_encoder.config.hidden_size
        self.text_dim = self.text_encoder.config.hidden_size
        self.unfreeze_last, self.use_audio, self.use_text = unfreeze_last, use_audio, use_text
        self._configure_freezing()
        self.intermediate_fusion = fusion_factory(self.audio_dim, self.text_dim)
        self.classifier = nn.Linear(self.intermediate_fusion.out_dim, num_classes)

    # ---- freezing (identical for every fusion type) -------------------------------------
    def _configure_freezing(self):
        k = self.unfreeze_last
        for enc, used in ((self.audio_encoder, self.use_audio), (self.text_encoder, self.use_text)):
            for p in enc.parameters():
                p.requires_grad = False
            if used and k > 0:
                for p in _layers(enc)[-k:].parameters():
                    p.requires_grad = True
        self._audio_trainable = self.use_audio and k > 0
        self._text_trainable = self.use_text and k > 0

    def train(self, mode=True):
        """Frozen layers stay in eval mode (no dropout) even during training, as in the original code."""
        super().train(mode)
        if mode:
            for enc in (self.audio_encoder, self.text_encoder):
                enc.eval()
            k = self.unfreeze_last
            if k > 0:
                if self.use_audio:
                    for layer in _layers(self.audio_encoder)[-k:]:
                        layer.train()
                if self.use_text:
                    for layer in _layers(self.text_encoder)[-k:]:
                        layer.train()
        return self

    def parameter_groups(self, lr_head, lr_encoder):
        enc, head = [], []
        for n, p in self.named_parameters():
            if p.requires_grad:
                (enc if n.startswith(("audio_encoder.", "text_encoder.")) else head).append(p)
        groups = [{"params": head, "lr": lr_head}]
        if enc:
            groups.append({"params": enc, "lr": lr_encoder})
        return groups

    # ---- encoding + fusion --------------------------------------------------------------
    def _audio_frame_mask(self, lengths, n_frames, device):
        lengths = lengths.to(device)
        try:
            frames = self.audio_encoder._get_feat_extract_output_lengths(lengths)
        except Exception:
            frames = torch.ceil(lengths.float() / lengths.max().float() * n_frames).long()
        frames = frames.clamp(1, n_frames)
        return torch.arange(n_frames, device=device)[None, :] < frames[:, None]

    def encode(self, batch):
        a_seq = a_mask = t_seq = t_mask = None
        if self.use_audio:
            with torch.set_grad_enabled(torch.is_grad_enabled() and self._audio_trainable):
                a_seq = self.audio_encoder(input_values=batch["input_values"]).last_hidden_state
            a_mask = self._audio_frame_mask(batch["audio_lengths"], a_seq.shape[1], a_seq.device)
        if self.use_text:
            with torch.set_grad_enabled(torch.is_grad_enabled() and self._text_trainable):
                t_seq = self.text_encoder(input_ids=batch["input_ids"],
                                          attention_mask=batch["attention_mask"]).last_hidden_state
            t_mask = batch["attention_mask"].bool()
        return a_seq, a_mask, t_seq, t_mask

    def forward(self, batch):
        a_seq, a_mask, t_seq, t_mask = self.encode(batch)
        joint = self.intermediate_fusion(a_seq, a_mask, t_seq, t_mask)     # intermediate fusion
        return self.classifier(joint)

    def describe(self):
        f = self.intermediate_fusion
        return (f"[ARCH] {type(self.audio_encoder).__name__}({self.audio_dim}d) + "
                f"{type(self.text_encoder).__name__}({self.text_dim}d) -> {f.fusion_stage.upper()} FUSION "
                f"[{type(f).__name__}] -> {f.out_dim}d joint vector -> Linear classifier")


class TransformerMultiModal(MultiModalClassifier):
    """Intermediate fusion by concatenation + MLP (the original 'transformer multimodal' model)."""

    def __init__(self, audio_encoder, text_encoder, fusion_dim=512, num_classes=2, dropout=0.3, unfreeze_last=2,
                 audio_pool="max", text_pool="cls", modality="both", use_layernorm=True):
        factory = lambda ad, td: ConcatMLPFusion(ad, td, fusion_dim, dropout, use_layernorm,
                                                 audio_pool, text_pool, modality)
        super().__init__(audio_encoder, text_encoder, factory, num_classes, unfreeze_last,
                         use_audio=modality in ("both", "audio"), use_text=modality in ("both", "text"))
        self.modality = modality