"""Audio preprocessing: loading, optional noise reduction, optional audio masking, disk cache.

No PyTorch needed here (numpy / librosa / noisereduce only)."""
import hashlib
import os
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000


def load_audio(path, sr=SAMPLE_RATE):
    import librosa
    y, _ = librosa.load(str(path), sr=sr)  # resamples to sr when needed
    return y.astype(np.float32)


def denoise_audio(y, sr=SAMPLE_RATE):
    """Spectral-gating noise reduction. Near-silent clips are returned untouched."""
    if len(y) == 0 or np.max(np.abs(y)) < 1e-4:
        return y
    try:
        import noisereduce as nr
    except ImportError:
        print("[PREPROCESS][WARN] noisereduce not installed -> skipping noise reduction")
        return y
    return nr.reduce_noise(y=y, sr=sr).astype(np.float32)


def _cache_file(path, sr, denoise, cache_dir):
    key = hashlib.md5(os.path.abspath(str(path)).encode()).hexdigest()
    return os.path.join(cache_dir, f"{key}_{sr}_{'dn' if denoise else 'raw'}.npy")


def get_waveform(path, sr=SAMPLE_RATE, denoise=True, cache_dir=None):
    """Load (+ denoise) one clip, with an on-disk .npy cache so it's done once per setting."""
    cache = _cache_file(path, sr, denoise, cache_dir) if cache_dir else None
    if cache and os.path.exists(cache):
        try:
            return np.load(cache)
        except Exception:
            pass
    y = load_audio(path, sr)
    if denoise:
        y = denoise_audio(y, sr)
    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = cache + f".{os.getpid()}.tmp.npy"
        np.save(tmp, y)
        os.replace(tmp, cache)
    return y


@dataclass
class AudioMaskConfig:
    """Image-style PATCH masking for audio (like random patch masking / cutout on images).

    The clip is cut into non-overlapping patches of `patch_ms` milliseconds and a random `mask_ratio` share of
    the patches is zeroed out. Only used during TRAINING, so the model learns speech patterns that survive missing
    chunks and stays more robust to noisy / partly corrupted audio.

    enabled     : master toggle (--audio-masking / --no-audio-masking)
    mask_ratio  : fraction of patches removed per masked clip (e.g. 0.2 = 20 %)
    patch_ms    : patch length; small = scattered holes, large = long gaps
    apply_prob  : probability that a given clip is masked at all (the rest stay clean)
    """
    enabled: bool = False
    mask_ratio: float = 0.2
    patch_ms: float = 50.0
    apply_prob: float = 0.8
    seed: int = 42


class AudioMasker:
    """Deterministic per (seed, key): same clip + same epoch -> same mask, so runs are reproducible."""

    def __init__(self, cfg: AudioMaskConfig, sr=SAMPLE_RATE):
        self.cfg, self.sr = cfg, sr

    def make_mask(self, n_samples, key=0):
        """Boolean array (True = zero this sample) or None when this clip is not masked."""
        c = self.cfg
        patch = max(1, int(c.patch_ms * self.sr / 1000))
        n_patches = int(np.ceil(n_samples / patch))
        if not c.enabled or n_patches < 2 or c.mask_ratio <= 0:
            return None
        rng = np.random.default_rng([int(c.seed), int(key)])
        if rng.random() >= c.apply_prob:
            return None
        k = min(n_patches - 1, max(1, int(round(c.mask_ratio * n_patches))))   # never mask everything
        chosen = rng.choice(n_patches, size=k, replace=False)
        patch_mask = np.zeros(n_patches, dtype=bool)
        patch_mask[chosen] = True
        return np.repeat(patch_mask, patch)[:n_samples]

    def __call__(self, y, key=0):
        """Convenience: return a masked copy of waveform y."""
        m = self.make_mask(len(y), key)
        if m is None:
            return y
        y = y.copy()
        y[m] = 0.0
        return y


def warm_cache(paths, sr=SAMPLE_RATE, denoise=True, cache_dir="cache", workers=1):
    """Pre-compute (denoised) waveforms for every file -> fast training later."""
    def _one(p):
        try:
            get_waveform(p, sr, denoise, cache_dir)
            return True
        except Exception as e:
            print(f"[PREPROCESS][SKIP] {p}: {e}")
            return False
    if workers <= 1:
        ok = [_one(p) for p in paths]
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as ex:
            ok = list(ex.map(_one, paths))
    print(f"[PREPROCESS] cached {sum(ok)}/{len(ok)} clips (denoise={denoise}) in {cache_dir}")
