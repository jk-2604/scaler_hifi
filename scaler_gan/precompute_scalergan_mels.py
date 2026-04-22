"""
precompute_scalergan_mels.py
----------------------------
Offline precompute script for the ScalerGAN → HiFi-GAN training pipeline.

For every LJSpeech wav file and every TSM rate r, this script:

  1.  Load GT wav  (scipy + librosa normalise → float32, shape [1, T])
  2.  pytsmod.wsola(wav, r)              → stretched_wav  (1-D numpy)
  3.  create_mel_from_audio(stretched_wav)→ stretched_mel  (1, 1, F, T_out)
  4.  ScalerGAN.G(stretched_mel,
          output_size=(F, T_orig),
          random_affine=None)            → corrected_mel  (1, 1, F, T')
  5.  np.save cache/{stem}_r{r}.npy      shape: (F, T')  — squeezed

No PPG, no PostNet — generator only.

Requires:
    pip install pytsmod soundfile

Usage
-----
python3 precompute_scalergan_mels.py \\
    --wav_dir        /path/to/LJSpeech-1.1/wavs \\
    --filelist       /path/to/LJSpeech-1.1/training.txt \\
    --cache_dir      cache_scalergan \\
    --generator_ckpt pretrained_models/lj_speech_model.pth.tar \\
    --mel_config     scaler_gan/configs/mel_config.json \\
    --rates 0.8 1.2 \\
    --device cuda

Filelist supports:
  - LJSpeech pipe format:  LJ001-0001|text|text
  - bare stems:            LJ001-0001
  - full paths:            /abs/path/to/LJ001-0001.wav
"""

import argparse
import json
import os
import sys
from argparse import Namespace

import numpy as np
import pytsmod as tsm_lib
import torch
import torch.nn.functional as F
from librosa.util import normalize as librosa_normalize
from scipy.io.wavfile import read as wav_read
from tqdm import tqdm

# ── Repo root on sys.path ─────────────────────────────────────────────────
import git
_repo_root = git.Repo(".", search_parent_directories=True).working_tree_dir
for _p in [_repo_root, os.path.join(_repo_root, "hifi_gan")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scaler_gan.scalergan_utils.scalergan_utils import (
    create_mel_from_audio,
    AttrDict,
)
from scaler_gan.trainer.scalerGAN import ScalerGANTrainer

MAX_WAV_VALUE = 32768.0


# ════════════════════════════════════════════════════════════════════════════
# Conf builder — only fields ScalerGANTrainer.__init__ actually touches
# ════════════════════════════════════════════════════════════════════════════

def _build_conf(args: argparse.Namespace, mel_params: AttrDict) -> Namespace:
    return Namespace(
        device           = args.device,
        mel_params       = mel_params,

        # Generator architecture — must match the checkpoint
        G_base_channels  = 64,
        G_num_resblocks  = 6,
        G_num_downscales = 3,
        G_use_bias       = True,
        G_skip           = True,
        G_noise          = None,

        # Discriminator — constructed in __init__ but unused in inference
        D_base_channels                    = 64,
        D_max_num_scales                   = 5,
        D_scale_factor                     = 1.2,
        D_scale_weights_sigma              = 1.4,
        D_min_input_size                   = 13,
        D_scale_weights_epoch_for_even_scales = 25000,
        D_noise                            = None,

        # Sizes
        input_crop_size        = 256,
        output_crop_size       = 256,
        must_divide            = 8,

        # Optimisation — not used in inference but needed by __init__
        g_lr                   = 0.00005,
        d_lr                   = 0.00005,
        beta1                  = 0.5,
        lr_start_decay_epoch   = None,

        # Curriculum / scale
        curriculum             = True,
        epoch_for_max_range    = 200,
        max_scale              = 1.8,
        min_scale              = 0.3,
        max_transform_magnitude= 0.0,

        # Training counts — not used in inference
        num_epochs             = 500,
        G_epochs               = 1,
        D_epocs                = 1,
        batch_size             = 1,
        num_workers            = 0,

        # Loss
        use_L1                          = True,
        reconstruct_loss_proportion     = 0.1,
        reconstruct_loss_stop_epoch     = 2000,
        G_extra_inverse_train           = 1,
        G_extra_inverse_train_start_epoch = 200,
        G_extra_inverse_train_ratio     = 1.0,

        # Monitoring — ScalerGANTrainer allocates
        # torch.FloatTensor(conf.print_epoch_freq) for loss buffers
        print_epoch_freq       = 1,
        save_snapshot_freq     = 1,
        reconsturct_plot_freq  = 5,
        G_pred_freq_plot       = 5,

        # Distributed — off for inference
        distributed            = False,
        find_unused_parameters = False,
        local_rank             = 0,

        # Misc
        verbose    = False,
        debug      = False,
        wandb      = False,

        # Checkpoint
        checkpoint_path = args.generator_ckpt,
        resume          = None,
        fine_tune       = False,

        # Output dirs — not used during precompute
        output_dir    = "/tmp/scalergan_precompute",
        artifacts_dir = "/tmp/scalergan_precompute/artifacts",
        name          = "precompute",
    )


def _load_mel_config(path: str) -> AttrDict:
    with open(path) as fh:
        return AttrDict(json.loads(fh.read()))


def _resolve_wav_path(entry: str, wav_dir: str) -> str:
    entry = entry.strip().split("|")[0]   # handle LJSpeech pipe format
    if os.path.isabs(entry) and os.path.isfile(entry):
        return entry
    stem = os.path.splitext(os.path.basename(entry))[0]
    return os.path.join(wav_dir, stem + ".wav")


# ════════════════════════════════════════════════════════════════════════════
# Per-file pipeline
# ════════════════════════════════════════════════════════════════════════════

def process_one_file(
    wav_path   : str,
    rates      : list,
    trainer    : ScalerGANTrainer,
    mel_params : AttrDict,
    must_divide: int,
    cache_dir  : str,
    device     : torch.device,
    skip_existing: bool,
) -> dict:
    """
    Run WSOLA + ScalerGAN for one file across all rates.
    Returns {rate: cache_path} for successfully processed rates.
    """
    stem    = os.path.splitext(os.path.basename(wav_path))[0]
    results = {}

    # ── 1. Load GT wav ────────────────────────────────────────────────────────
    try:
        native_sr, wav_np = wav_read(wav_path)
        wav_np = wav_np / MAX_WAV_VALUE
        wav_np = librosa_normalize(wav_np) * 0.95   # matches norm_audio_like_hifi_gan

        target_sr = mel_params["sampling_rate"]
        audio_tensor = torch.FloatTensor(wav_np).unsqueeze(0)  # (1, T_native)

        if native_sr != target_sr:
            import torchaudio
            audio_tensor = torchaudio.transforms.Resample(
                orig_freq=native_sr, new_freq=target_sr
            )(audio_tensor)                          # (1, T_target)

    except Exception as exc:
        print(f"  [SKIP] Cannot load {wav_path}: {exc}")
        return results

    # 1-D numpy for WSOLA
    audio_np = audio_tensor.squeeze(0).numpy()      # (T,) float32

    # ── 2. GT mel — we need T_orig so the generator output_size is correct ────
    gt_mel_4d = create_mel_from_audio(
        audio_tensor, mel_params, must_divide
    ).to(device)                                    # (1, 1, F, T_orig)
    _, _, F, T_orig = gt_mel_4d.shape

    for r in rates:
        cache_path = os.path.join(cache_dir, f"{stem}_r{r}.npy")

        if skip_existing and os.path.isfile(cache_path):
            results[r] = cache_path
            continue

        try:
            corrected = _run_scalergan(
                audio_np    = audio_np,
                r           = r,
                T_orig      = T_orig,
                F           = F,
                mel_params  = mel_params,
                must_divide = must_divide,
                trainer     = trainer,
                device      = device,
            )   # (F, T') float32 numpy

            np.save(cache_path, corrected)
            results[r] = cache_path

        except Exception as exc:
            import traceback
            print(f"  [ERROR] {stem} r={r}: {exc}")
            traceback.print_exc()

    return results


def _run_scalergan(
    audio_np   : np.ndarray,
    r          : float,
    T_orig     : int,
    F          : int,
    mel_params : AttrDict,
    must_divide: int,
    trainer    : ScalerGANTrainer,
    device     : torch.device,
) -> np.ndarray:
    """
    WSOLA stretch at rate r, then ScalerGAN corrects back at scale 1/r.

    Returns (F, T') float32 numpy array — raw log-mel ready for HiFi-GAN.
    """
    # ── Step 1: WSOLA stretch ─────────────────────────────────────────────────
    # alpha = r:  r > 1 → speed-up (shorter output), r < 1 → slow-down (longer)
    stretched_np = tsm_lib.wsola(audio_np, r)          # (T_out,) numpy

    # ── Step 2: mel of stretched wav ──────────────────────────────────────────
    stretched_t  = torch.FloatTensor(
        stretched_np.astype(np.float32)
    ).unsqueeze(0)                                     # (1, T_out)

    stretched_mel = create_mel_from_audio(
        stretched_t, mel_params, must_divide
    ).to(device)                                       # (1, 1, F, T_wsola)

    # ── Step 3: ScalerGAN corrects stretch → original rate ────────────────────
    # output_size=(F, T_orig): ask G to map back to original duration.
    # must_divide rounding means actual output may differ by ≤ must_divide frames.
    T_out_target = max(
        must_divide,
        (T_orig // must_divide) * must_divide,
    )

    with torch.no_grad():
        corrected_4d = trainer.G(
            stretched_mel,
            output_size   = (F, T_out_target),
            random_affine = None,
        )   # (1, 1, F, T_out_target)

    # Safety clamp for generator rounding
    if corrected_4d.shape[-1] != T_out_target or corrected_4d.shape[-2] != F:
        corrected_4d = F.interpolate(
            corrected_4d,
            size          = (F, T_out_target),
            mode          = "bilinear",
            align_corners = False,
        )

    # Squeeze to (F, T') and return as float32 numpy
    out = corrected_4d.squeeze(0).squeeze(0).cpu().numpy()  # (F, T')
    return out.astype(np.float32)


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Precompute WSOLA+ScalerGAN mels for HiFi-GAN TSM training."
    )
    p.add_argument("--wav_dir",        required=True,
                   help="Directory containing LJSpeech .wav files.")
    p.add_argument("--filelist",       required=True,
                   help="Text file listing wav stems or full paths.")
    p.add_argument("--cache_dir",      required=True,
                   help="Output directory for cached .npy mel files.")
    p.add_argument("--generator_ckpt", required=True,
                   help="Path to ScalerGAN generator checkpoint (.pth.tar).")
    p.add_argument("--mel_config",     required=True,
                   help="Path to mel_config.json.")
    p.add_argument("--rates", nargs="+", type=float, default=[0.8, 1.2],
                   help="TSM rates. Default: 0.8 1.2")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--skip_existing", action="store_true",
                   help="Skip files whose .npy cache already exists.")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device(args.device)

    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs("/tmp/scalergan_precompute/artifacts", exist_ok=True)

    # ── Load mel config ───────────────────────────────────────────────────────
    mel_params = _load_mel_config(args.mel_config)
    print(f"Mel config: {dict(mel_params)}")

    # ── Build conf and load ScalerGAN ─────────────────────────────────────────
    conf = _build_conf(args, mel_params)
    print(f"\nLoading ScalerGAN from {args.generator_ckpt} ...")
    trainer = ScalerGANTrainer(conf, inference=True)
    trainer.G.eval()
    print("ScalerGAN ready.\n")

    # ── Read filelist ─────────────────────────────────────────────────────────
    with open(args.filelist) as fh:
        entries = [l.strip().split("|")[0] for l in fh if l.strip()]
    wav_paths = [_resolve_wav_path(e, args.wav_dir) for e in entries]

    print(f"Files to process : {len(wav_paths)}")
    print(f"Rates            : {args.rates}")
    print(f"Cache dir        : {args.cache_dir}\n")

    total   = len(wav_paths) * len(args.rates)
    success = 0
    failed  = 0

    for wav_path in tqdm(wav_paths, desc="Files", unit="file"):
        if not os.path.isfile(wav_path):
            print(f"  [MISSING] {wav_path}")
            failed += len(args.rates)
            continue

        results = process_one_file(
            wav_path      = wav_path,
            rates         = args.rates,
            trainer       = trainer,
            mel_params    = mel_params,
            must_divide   = conf.must_divide,
            cache_dir     = args.cache_dir,
            device        = device,
            skip_existing = args.skip_existing,
        )

        for r in args.rates:
            if r in results:
                success += 1
            else:
                failed += 1

    print(f"\n{'='*60}")
    print(f"Precompute complete.")
    print(f"  Total pairs : {total}")
    print(f"  Saved       : {success}")
    print(f"  Failed      : {failed}")
    print(f"  Cache dir   : {args.cache_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()