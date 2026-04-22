"""
meldataset_tsm.py
-----------------
HiFi-GAN MelDataset adapted for the WSOLA → DiffATSM → HiFi-GAN pipeline.

Each dataset item returns:
    mel        : (n_mels, frames)   DiffATSM-corrected mel, segment-cropped
    audio      : (segment_size,)    GT waveform, matching time crop
    filename   : str                path to the GT wav (for logging)
    mel_loss   : (n_mels, frames)   mel computed from the GT wav segment
                                    (used for the HiFi-GAN mel-spectrogram loss)

The cache directory is expected to contain files named:
    {stem}_r{rate}.npy     e.g.  LJ001-0001_r0.8.npy
                                   LJ001-0001_r1.2.npy
shape: (n_mels, T)   — squeezed, float32, raw log-mel in the same value
range as the DiffATSM output, i.e. denormalised back from [-1,1] using
the original mel's per-sample min/max.

For each __getitem__ call a rate is sampled uniformly from the available
rates, so the generator sees a balanced mix of r=0.8 and r=1.2 mels.

Segment alignment
-----------------
The corrected mel and the GT wav need to be aligned to the same time crop.
Because the DiffATSM output has length T' ≈ T_orig (it undoes the WSOLA
stretch), we align on the **shorter** of the two lengths, measured in
mel frames, and then extract the corresponding wav samples.
"""

import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data
from librosa.util import normalize
from scipy.io.wavfile import read

# ── Mel computation (mirrors the original HiFi-GAN meldataset.py) ────────────
from librosa.filters import mel as librosa_mel_fn

MAX_WAV_VALUE = 32768.0

_mel_basis  = {}
_hann_window = {}


def _mel_spectrogram(
    y, n_fft, num_mels, sampling_rate, hop_size, win_size, fmin, fmax, center=False
):
    """Compute a log-mel spectrogram — identical to original HiFi-GAN."""
    global _mel_basis, _hann_window

    key = str(fmax) + "_" + str(y.device)
    if key not in _mel_basis:
        mel = librosa_mel_fn(
            sr=sampling_rate, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax
        )
        _mel_basis[key]    = torch.from_numpy(mel).float().to(y.device)
        _hann_window[str(y.device)] = torch.hann_window(win_size).to(y.device)

    y = F.pad(
        y.unsqueeze(1),
        (int((n_fft - hop_size) / 2), int((n_fft - hop_size) / 2)),
        mode="reflect",
    ).squeeze(1)

    spec = torch.stft(
        y,
        n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=_hann_window[str(y.device)],
        center=center,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    spec = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
    spec = torch.matmul(_mel_basis[key], spec)
    spec = torch.log(torch.clamp(spec, min=1e-5))
    return spec


def _load_wav(full_path):
    sampling_rate, data = read(full_path)
    return data, sampling_rate


class TSMMelDataset(torch.utils.data.Dataset):
    """
    Dataset for HiFi-GAN training on WSOLA+DiffATSM mels.

    Args
    ----
    wav_files   : list of absolute paths to the GT .wav files
    cache_dir   : directory containing {stem}_r{rate}.npy files
    rates       : list of float rates that were precomputed, e.g. [0.8, 1.2]
    segment_size: number of waveform samples per training segment
    n_fft       : FFT size
    num_mels    : number of mel bins
    hop_size    : STFT hop
    win_size    : STFT window size
    sampling_rate: target SR — must match the wav files
    fmin        : mel filter fmin
    fmax        : mel filter fmax for vocoder input
    fmax_loss   : mel filter fmax for loss computation (None = same as fmax)
    split       : if True, extract random segments; if False use full audio
    shuffle     : shuffle the file list on init
    n_cache_reuse: how many consecutive items reuse the same loaded wav
                   (reduces disk reads; set to 1 for no reuse)
    """

    def __init__(
        self,
        wav_files: list,
        cache_dir: str,
        rates: list,
        segment_size: int,
        n_fft: int,
        num_mels: int,
        hop_size: int,
        win_size: int,
        sampling_rate: int,
        fmin: int,
        fmax: int,
        fmax_loss=None,
        split: bool = True,
        shuffle: bool = True,
        n_cache_reuse: int = 1,
    ):
        self.segment_size   = segment_size
        self.sampling_rate  = sampling_rate
        self.split          = split
        self.n_fft          = n_fft
        self.num_mels       = num_mels
        self.hop_size       = hop_size
        self.win_size       = win_size
        self.fmin           = fmin
        self.fmax           = fmax
        self.fmax_loss      = fmax_loss if fmax_loss is not None else fmax
        self.cache_dir      = cache_dir
        self.rates          = rates
        self.n_cache_reuse  = n_cache_reuse

        # Validate that every wav has at least one cached rate
        self.wav_files = []
        missing_any = 0
        for wav_path in wav_files:
            stem = os.path.splitext(os.path.basename(wav_path))[0]
            available = [
                r for r in rates
                if os.path.isfile(os.path.join(cache_dir, f"{stem}_r{r}.npy"))
            ]
            if not available:
                missing_any += 1
            else:
                self.wav_files.append((wav_path, stem, available))

        if missing_any:
            print(
                f"[TSMMelDataset] WARNING: {missing_any} wav files had no cached "
                f"mel for any rate and were excluded from the dataset."
            )
        print(
            f"[TSMMelDataset] {len(self.wav_files)} files, "
            f"rates={rates}, cache_dir={cache_dir}"
        )

        if shuffle:
            random.seed(1234)
            random.shuffle(self.wav_files)

        # wav cache state
        self._cached_wav       = None
        self._cached_wav_path  = None
        self._cache_ref_count  = 0

    def __len__(self):
        return len(self.wav_files)

    def _load_wav_cached(self, wav_path: str) -> torch.Tensor:
        """Load wav with simple single-item LRU cache."""
        if wav_path != self._cached_wav_path or self._cache_ref_count == 0:
            audio, sr = _load_wav(wav_path)
            if sr != self.sampling_rate:
                raise ValueError(
                    f"SR mismatch: file has {sr} Hz, expected {self.sampling_rate} Hz"
                    f" ({wav_path})"
                )
            audio = audio / MAX_WAV_VALUE
            audio = normalize(audio) * 0.95
            self._cached_wav      = torch.FloatTensor(audio)   # (T,) 1-D
            self._cached_wav_path = wav_path
            self._cache_ref_count = self.n_cache_reuse
        else:
            self._cache_ref_count -= 1

        return self._cached_wav

    def __getitem__(self, idx: int):
        wav_path, stem, available_rates = self.wav_files[idx]

        # ── 1. Load GT wav ────────────────────────────────────────────────────
        audio = self._load_wav_cached(wav_path)    # (T,) float32 tensor

        # ── 2. Sample a rate and load the corrected mel ───────────────────────
        rate      = random.choice(available_rates)
        mel_path  = os.path.join(self.cache_dir, f"{stem}_r{rate}.npy")
        mel       = torch.from_numpy(np.load(mel_path)).float()   # (n_mels, T')

        # ── 3. Segment extraction ─────────────────────────────────────────────
        if self.split:
            mel, audio = self._extract_segment(mel, audio)
        else:
            # Validation: use full audio, pad mel or audio to match each other
            mel, audio = self._pad_to_match(mel, audio)

        # ── 4. GT mel for loss (computed from the extracted GT audio segment) ─
        audio_for_loss = audio.unsqueeze(0)   # (1, segment_size)
        mel_loss = _mel_spectrogram(
            audio_for_loss,
            self.n_fft,
            self.num_mels,
            self.sampling_rate,
            self.hop_size,
            self.win_size,
            self.fmin,
            self.fmax_loss,
        ).squeeze(0)   # (n_mels, frames)

        return mel, audio, wav_path, mel_loss

    # ── Segment helpers ────────────────────────────────────────────────────────

    def _extract_segment(
        self, mel: torch.Tensor, audio: torch.Tensor
    ):
        """
        Extract a random aligned segment from (mel, audio).

        mel   : (n_mels, T_mel)
        audio : (T_wav,)

        The mel from DiffATSM may have a slightly different frame count than
        what len(audio)//hop_size would give, because the diffusion process
        does not guarantee an exact output length.  We therefore align on
        whichever is shorter (in time), measured in mel frames, then extract
        the corresponding wav samples.
        """
        frames_per_seg = math.ceil(self.segment_size / self.hop_size)
        T_mel = mel.shape[1]

        # Number of mel frames that can be derived from the wav
        T_wav_frames = audio.shape[0] // self.hop_size

        # Use the minimum — this is the safe shared time axis
        T_shared = min(T_mel, T_wav_frames)

        if T_shared >= frames_per_seg:
            mel_start = random.randint(0, T_shared - frames_per_seg)
        else:
            mel_start = 0   # will be padded below

        mel_end   = mel_start + frames_per_seg
        wav_start = mel_start * self.hop_size
        wav_end   = wav_start + self.segment_size

        # Extract mel segment
        mel_seg = mel[:, mel_start: mel_end]
        if mel_seg.shape[1] < frames_per_seg:
            mel_seg = F.pad(mel_seg, (0, frames_per_seg - mel_seg.shape[1]))

        # Extract wav segment
        audio_seg = audio[wav_start: wav_end]
        if audio_seg.shape[0] < self.segment_size:
            audio_seg = F.pad(audio_seg, (0, self.segment_size - audio_seg.shape[0]))

        return mel_seg, audio_seg

    def _pad_to_match(
        self, mel: torch.Tensor, audio: torch.Tensor
    ):
        """
        For validation (split=False): return full mel and audio, padded so
        the mel length and wav length are consistent.
        """
        # Target mel length from audio
        target_frames = audio.shape[0] // self.hop_size
        T_mel = mel.shape[1]
        if T_mel < target_frames:
            mel = F.pad(mel, (0, target_frames - T_mel))
        elif T_mel > target_frames:
            mel = mel[:, :target_frames]
        return mel, audio


# ════════════════════════════════════════════════════════════════════════════
# Factory — builds train and validation datasets from filelists
# ════════════════════════════════════════════════════════════════════════════

def build_datasets(
    train_filelist: str,
    val_filelist: str,
    wav_dir: str,
    cache_dir: str,
    rates: list,
    h,                  # AttrDict / Namespace with hifi-gan config fields
):
    """
    Build TSMMelDataset for training and validation.

    Args
    ----
    train_filelist : path to text file with training wav stems or paths
    val_filelist   : path to text file with validation wav stems or paths
    wav_dir        : directory where LJSpeech .wav files live
    cache_dir      : directory with precomputed .npy mels
    rates          : list of TSM rates used during precompute
    h              : HiFi-GAN config AttrDict (segment_size, n_fft, …)

    Returns (trainset, valset)
    """

    def _read_filelist(flist_path):
        with open(flist_path) as fh:
            entries = [l.strip().split("|")[0] for l in fh if l.strip()]
        paths = []
        for e in entries:
            if os.path.isabs(e) and os.path.isfile(e):
                paths.append(e)
            else:
                stem = os.path.splitext(os.path.basename(e))[0]
                paths.append(os.path.join(wav_dir, stem + ".wav"))
        return paths

    train_files = _read_filelist(train_filelist)
    val_files   = _read_filelist(val_filelist)

    common_kwargs = dict(
        cache_dir     = cache_dir,
        rates         = rates,
        n_fft         = h.n_fft,
        num_mels      = h.num_mels,
        hop_size      = h.hop_size,
        win_size      = h.win_size,
        sampling_rate = h.sampling_rate,
        fmin          = h.fmin,
        fmax          = h.fmax,
        fmax_loss     = getattr(h, "fmax_loss", None),
        segment_size  = h.segment_size,
    )

    trainset = TSMMelDataset(
        wav_files    = train_files,
        split        = True,
        shuffle      = True,
        n_cache_reuse= 1,
        **common_kwargs,
    )
    valset = TSMMelDataset(
        wav_files    = val_files,
        split        = False,
        shuffle      = False,
        n_cache_reuse= 1,
        **common_kwargs,
    )
    return trainset, valset