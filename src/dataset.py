"""Unified dataset layer used by preprocessing, encoder fine-tuning and multimodal training.

1. build_manifest()  : audio files -> DataFrame (path, recording, row, label, transcript, duration)
2. make_splits()     : stratified, seeded splits stored IN the manifest so every script sees the same data
                         stage='encoder'    -> used ONLY to fine-tune the audio/text encoders (train/val)
                         stage='downstream' -> used for multimodal train/val/test (never seen by encoders)
3. SpeakerDataset    : torch Dataset (mode = 'audio' | 'text' | 'multimodal')
4. MultimodalCollator / FilteredCollator : batching + tokenisation / feature extraction
"""
import glob
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from .preprocessing import SAMPLE_RATE, get_waveform

ID2LABEL = {0: "TEACHER", 1: "STUDENT"}
LABEL2ID = {"TEACHER": 0, "STUDENT": 1}
DEFAULT_TRANSCRIPT_TEMPLATE = "labeled_data/processed_data_combined_{file}_processed_data.xlsx"

_LABEL_RE = re.compile(r"SPEAKER(\d+)")
_ROW_RE = re.compile(r"ROW(\d+)")
_REC_RE = re.compile(r"ed_wav/(\d+)/")


# ----------------------------------------------------------------------------- manifest
def parse_audio_path(path):
    """-> (label, row, recording) or None. Filenames look like  .../ed_wav/<rec>/..._ROW<r>_SPEAKER<s>.wav"""
    name = os.path.basename(path)
    m_label = _LABEL_RE.search(name) or _LABEL_RE.search(path)
    m_row = _ROW_RE.search(name) or _ROW_RE.search(path)
    if not m_label:
        return None
    parent = os.path.basename(os.path.dirname(path))
    m_rec = _REC_RE.search(path)
    rec = int(m_rec.group(1)) if m_rec else (int(parent) if parent.isdigit() else None)
    return int(m_label.group(1)), (int(m_row.group(1)) if m_row else None), rec


def find_audio_files(audio_glob):
    if os.path.isdir(audio_glob):
        files = []
        for ext in ("wav", "flac", "mp3"):
            files += glob.glob(os.path.join(audio_glob, "**", f"*.{ext}"), recursive=True)
    else:
        files = glob.glob(audio_glob, recursive=True)
    return sorted(set(files))


def _read_transcripts(path):
    try:
        return pd.read_excel(path, usecols=["Transcript"])["Transcript"].tolist()
    except Exception as e:
        print(f"[DATASET][WARN] cannot read transcripts {path}: {e}")
        return None


def build_manifest(audio_glob, transcript_template=DEFAULT_TRANSCRIPT_TEMPLATE, min_duration=0.3,
                   min_bytes=1000, require_transcript=True, max_files=None):
    import soundfile as sf
    files = find_audio_files(audio_glob)
    if max_files:
        files = files[:max_files]
    print(f"[DATASET] Found {len(files)} audio files")
    drops, records, tcache = Counter(), [], {}
    for f in files:
        if os.path.getsize(f) < min_bytes:
            drops["too_small(corrupt)"] += 1
            continue
        parsed = parse_audio_path(f)
        if parsed is None or parsed[0] not in (0, 1):
            drops["bad_filename/label"] += 1
            continue
        label, row, rec = parsed
        try:
            duration = float(sf.info(f).duration)
        except Exception:
            drops["unreadable"] += 1
            continue
        if duration < min_duration or duration <= 0:
            drops[f"shorter_than_{min_duration}s"] += 1
            continue
        text = ""
        if require_transcript:
            if rec is None or row is None:
                drops["no_row/recording_in_name"] += 1
                continue
            if rec not in tcache:
                tcache[rec] = _read_transcripts(transcript_template.format(file=rec))
            tr = tcache[rec]
            if tr is None or row >= len(tr):
                drops["transcript_missing"] += 1
                continue
            text = tr[row]
            if not isinstance(text, str) or not text.strip():
                drops["empty_transcript"] += 1
                continue
        records.append(dict(audio_path=f, recording=rec, row=row, label=label,
                            transcript=text, duration=duration))
    df = pd.DataFrame(records)
    print(f"[DATASET] Kept {len(df)} / {len(files)} files. Dropped: {dict(drops)}")
    return df


def _strat(labels):
    labels = pd.Series(labels)
    return labels if labels.value_counts().min() >= 2 and labels.nunique() > 1 else None


def make_splits(df, seed=42, encoder_frac=0.5, ratios=(0.70, 0.15, 0.15), encoder_val_frac=0.2):
    """Adds columns `stage` and `split` (see module docstring). Stratified by label, seeded."""
    df = df.reset_index(drop=True).copy()
    df["stage"], df["split"] = "", ""
    idx = df.index.to_numpy()
    enc, down = train_test_split(idx, train_size=encoder_frac, random_state=seed,
                                 stratify=_strat(df.label))
    df.loc[enc, "stage"], df.loc[down, "stage"] = "encoder", "downstream"
    e_tr, e_va = train_test_split(enc, test_size=encoder_val_frac, random_state=seed,
                                  stratify=_strat(df.label[enc]))
    d_tr, rest = train_test_split(down, train_size=ratios[0], random_state=seed,
                                  stratify=_strat(df.label[down]))
    d_va, d_te = train_test_split(rest, train_size=ratios[1] / (ratios[1] + ratios[2]),
                                  random_state=seed, stratify=_strat(df.label[rest]))
    for ids, s in ((e_tr, "train"), (e_va, "val"), (d_tr, "train"), (d_va, "val"), (d_te, "test")):
        df.loc[ids, "split"] = s
    return df


def describe_splits(df):
    rows = []
    for (stage, split), g in df.groupby(["stage", "split"]):
        c = g.label.value_counts()
        rows.append(f"    {stage:<10}{split:<6} n={len(g):<6} teacher(0)={c.get(0, 0):<6} student(1)={c.get(1, 0)}")
    print("[DATASET] Split summary:\n" + "\n".join(rows))


def load_manifest(path):
    df = pd.read_csv(path)
    df["transcript"] = df["transcript"].fillna("").astype(str)
    return df


def get_split(df, stage, split, max_samples=None, seed=42):
    sub = df[(df.stage == stage) & (df.split == split)]
    if max_samples and len(sub) > max_samples:
        sub = sub.sample(n=max_samples, random_state=seed)
    return sub.reset_index(drop=True)


# ----------------------------------------------------------------------------- torch dataset
class SpeakerDataset(Dataset):
    """mode: 'audio' | 'text' | 'multimodal'. `masker` (AudioMasker) is only passed for the train split."""

    def __init__(self, df, mode="multimodal", sr=SAMPLE_RATE, denoise=True, masker=None, cache_dir=None):
        assert mode in ("audio", "text", "multimodal")
        self.rows = df.to_dict("records")
        self.mode, self.sr, self.denoise = mode, sr, denoise
        self.masker, self.cache_dir, self.epoch = masker, cache_dir, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.rows)

    def labels(self):
        return [int(r["label"]) for r in self.rows]

    def __getitem__(self, i):
        r = self.rows[i]
        item = {"label": int(r["label"])}
        if self.mode in ("audio", "multimodal"):
            y = get_waveform(r["audio_path"], self.sr, self.denoise, self.cache_dir)
            item["audio"] = y
            if self.masker is not None:   # mask is applied in the collator, after normalisation (stays exactly 0)
                item["audio_mask"] = self.masker.make_mask(len(y), key=self.epoch * len(self.rows) + i)
        if self.mode in ("text", "multimodal"):
            item["text"] = r["transcript"]
        return item


class MultimodalCollator:
    """Pads/crops audio (first `max_audio_seconds`, like the original 5 s truncation), normalises it with the
    audio feature extractor, tokenises text. Returns tensors only."""

    def __init__(self, audio_extractor=None, text_tokenizer=None, sr=SAMPLE_RATE,
                 max_audio_seconds=5.0, min_audio_seconds=0.5, max_text_length=128):
        self.audio_extractor, self.text_tokenizer, self.sr = audio_extractor, text_tokenizer, sr
        self.max_n, self.min_n = int(max_audio_seconds * sr), int(min_audio_seconds * sr)
        self.max_text_length = max_text_length

    def __call__(self, batch):
        out = {"labels": torch.tensor([b["label"] for b in batch], dtype=torch.long)}
        if "audio" in batch[0]:
            arrays, lengths, masks = [], [], []
            for b in batch:
                a = np.asarray(b["audio"], dtype=np.float32)[: self.max_n]
                m = b.get("audio_mask")
                m = np.zeros(len(a), dtype=bool) if m is None else np.asarray(m, dtype=bool)[: len(a)]
                if len(a) < self.min_n:
                    a = np.pad(a, (0, self.min_n - len(a)))
                    m = np.pad(m, (0, self.min_n - len(m)))
                arrays.append(a)
                masks.append(m)
                lengths.append(len(a))
            feats = self.audio_extractor(arrays, sampling_rate=self.sr, padding=True, return_tensors="pt")
            x = feats["input_values"].float()
            if any(m.any() for m in masks):     # patch masking: zero AFTER normalisation so holes are true zeros
                for r, m in enumerate(masks):
                    x[r, : len(m)][torch.from_numpy(m)] = 0.0
            out["input_values"] = x
            out["audio_lengths"] = torch.tensor(lengths, dtype=torch.long)
        if "text" in batch[0]:
            tok = self.text_tokenizer([b["text"] for b in batch], padding=True, truncation=True,
                                      max_length=self.max_text_length, return_tensors="pt")
            out["input_ids"], out["attention_mask"] = tok["input_ids"], tok["attention_mask"]
        return out


class FilteredCollator:
    """Keeps only the keys a HuggingFace *ForSequenceClassification model accepts."""

    def __init__(self, base, keys):
        self.base, self.keys = base, tuple(keys)

    def __call__(self, batch):
        out = self.base(batch)
        return {k: out[k] for k in self.keys}
