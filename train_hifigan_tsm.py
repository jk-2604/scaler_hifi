"""
train_tsm.py
------------
HiFi-GAN training script for the WSOLA → DiffATSM → HiFi-GAN pipeline.

The generator and discriminators are the *original, unmodified* HiFi-GAN
models.  The only difference from the original train.py is the dataset:
instead of computing mels on-the-fly from GT audio, this script loads
precomputed DiffATSM-corrected mels from disk (the cache produced by
precompute_tsm_mels.py).

The training pair is:
    Input  to G : DiffATSM-corrected mel  (approximates original duration)
    Target for D: GT waveform
    Mel loss ref: mel computed from the GT waveform segment

Usage
-----
python train_tsm.py \\
    --wav_dir          /path/to/LJSpeech-1.1/wavs \\
    --train_filelist   /path/to/LJSpeech-1.1/training.txt \\
    --val_filelist     /path/to/LJSpeech-1.1/validation.txt \\
    --cache_dir        /path/to/cache \\
    --rates 0.8 1.2 \\
    --config           hifi_gan/config_v1.json \\
    --checkpoint_path  cp_hifigan_tsm \\
    --training_epochs  3100 \\
    --checkpoint_interval 5000 \\
    --summary_interval    100 \\
    --validation_interval 1000 \\
    --stdout_interval     5

All HiFi-GAN model files (models.py, env.py, utils.py) are imported from
the existing hifi_gan/ directory in the DiffATSM repo.
"""

import argparse
import itertools
import json
import os
import sys
import time
import warnings
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

warnings.filterwarnings("ignore", category=FutureWarning)

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# ── Locate hifi_gan on sys.path ───────────────────────────────────────────
import git
_repo_root = git.Repo(".", search_parent_directories=True).working_tree_dir
# Try repo_root/hifi_gan first, then common fallback locations
_hifi_candidates = [
    os.path.join(_repo_root, "hifi_gan"),
    "/data/Jayin/hifi_gan",
    "/data/Jayin/scaler_gan/hifi_gan",
    "/data2/Jayin/hifi_new/hifi_gan",
]
_hifi_dir = next((p for p in _hifi_candidates if os.path.isdir(p)), None)
if _hifi_dir is None:
    raise RuntimeError("Cannot find hifi_gan directory. Add its path to _hifi_candidates.")
for _p in [_repo_root, _hifi_dir]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
print(f"Using hifi_gan from: {_hifi_dir}")

# ── HiFi-GAN imports (from existing hifi_gan/ directory) ─────────────────
from env    import AttrDict
from models import (
    Generator,
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
    feature_loss,
    generator_loss,
    discriminator_loss,
)
from utils import scan_checkpoint, load_checkpoint, save_checkpoint

# ── TSM dataset ───────────────────────────────────────────────────────────
from meldataset_tsm import build_datasets, _mel_spectrogram

torch.backends.cudnn.benchmark = True

MAX_WAV_VALUE = 32768.0


# ════════════════════════════════════════════════════════════════════════════
# Training
# ════════════════════════════════════════════════════════════════════════════

def train(a, h):
    torch.manual_seed(h.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(h.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # ── Models ────────────────────────────────────────────────────────────────
    generator = Generator(h).to(device)
    mpd       = MultiPeriodDiscriminator().to(device)
    msd       = MultiScaleDiscriminator().to(device)

    print(f"\nGenerator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    os.makedirs(a.checkpoint_path, exist_ok=True)

    # ── Resume from checkpoint ────────────────────────────────────────────────
    steps      = 0
    last_epoch = -1

    cp_g  = scan_checkpoint(a.checkpoint_path, "g_")
    cp_do = scan_checkpoint(a.checkpoint_path, "do_")

    if cp_g is not None:
        state_dict_g = load_checkpoint(cp_g, device)
        generator.load_state_dict(state_dict_g["generator"])
        print(f"Resumed generator from {cp_g}")

    if cp_do is not None:
        state_dict_do = load_checkpoint(cp_do, device)
        mpd.load_state_dict(state_dict_do["mpd"])
        msd.load_state_dict(state_dict_do["msd"])
        steps      = state_dict_do["steps"] + 1
        last_epoch = state_dict_do["epoch"]
        print(f"Resumed discriminators from {cp_do} (step {steps})")

    # ── Optimisers ────────────────────────────────────────────────────────────
    optim_g = torch.optim.AdamW(
        generator.parameters(),
        h.learning_rate,
        betas=[h.adam_b1, h.adam_b2],
    )
    optim_d = torch.optim.AdamW(
        itertools.chain(mpd.parameters(), msd.parameters()),
        h.learning_rate,
        betas=[h.adam_b1, h.adam_b2],
    )

    if cp_do is not None:
        optim_g.load_state_dict(state_dict_do["optim_g"])
        optim_d.load_state_dict(state_dict_do["optim_d"])

    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(
        optim_g, gamma=h.lr_decay, last_epoch=last_epoch
    )
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(
        optim_d, gamma=h.lr_decay, last_epoch=last_epoch
    )

    # ── Datasets ──────────────────────────────────────────────────────────────
    print("\nBuilding datasets...")
    trainset, valset = build_datasets(
        train_filelist = a.train_filelist,
        val_filelist   = a.val_filelist,
        wav_dir        = a.wav_dir,
        cache_dir      = a.cache_dir,
        rates          = a.rates,
        h              = h,
    )
    print(f"  Train: {len(trainset)} items")
    print(f"  Val  : {len(valset)} items")

    train_loader = DataLoader(
        trainset,
        num_workers = h.num_workers,
        shuffle     = True,
        batch_size  = h.batch_size,
        pin_memory  = True,
        drop_last   = True,
    )
    val_loader = DataLoader(
        valset,
        num_workers = 1,
        shuffle     = False,
        batch_size  = 1,
        pin_memory  = True,
        drop_last   = True,
    )

    # ── Tensorboard ───────────────────────────────────────────────────────────
    sw = SummaryWriter(os.path.join(a.checkpoint_path, "logs"))

    # ── Weights & Biases ──────────────────────────────────────────────────────
    wandb.init(
        project = a.wandb_project,
        name    = os.path.basename(a.checkpoint_path),
        config  = {
            "sampling_rate"   : h.sampling_rate,
            "num_mels"        : h.num_mels,
            "segment_size"    : h.segment_size,
            "batch_size"      : h.batch_size,
            "learning_rate"   : h.learning_rate,
            "training_epochs" : a.training_epochs,
            "rates"           : a.rates,
            "cache_dir"       : a.cache_dir,
        },
        dir     = a.checkpoint_path,
        resume  = "allow",
    )
    print(f"wandb run: {wandb.run.url}")

    # ── Training loop ─────────────────────────────────────────────────────────
    generator.train()
    mpd.train()
    msd.train()

    print(f"\nStarting training from epoch {last_epoch + 1}, step {steps}\n")

    for epoch in range(max(0, last_epoch), a.training_epochs):
        epoch_start = time.time()
        # tqdm bar: shows step, epoch, and live loss values
        pbar = tqdm(
            train_loader,
            desc=f"Ep {epoch+1:04d}/{a.training_epochs} | step {steps}",
            unit="batch",
            dynamic_ncols=True,
        )

        for batch in pbar:
            batch_start = time.time()

            # Unpack batch
            mel, audio, _, mel_loss = batch

            mel      = mel.to(device, non_blocking=True)               # (B, n_mels, frames)
            audio    = audio.to(device, non_blocking=True).unsqueeze(1) # (B, 1, T)
            mel_loss = mel_loss.to(device, non_blocking=True)           # (B, n_mels, frames)

            # ── Generator forward ─────────────────────────────────────────────
            y_g_hat = generator(mel)   # (B, 1, T)

            # Mel of generated audio — used in generator loss
            y_g_hat_mel = _mel_spectrogram(
                y_g_hat.squeeze(1),
                h.n_fft,
                h.num_mels,
                h.sampling_rate,
                h.hop_size,
                h.win_size,
                h.fmin,
                getattr(h, "fmax_loss", h.fmax),
            )

            # ── Discriminator update ──────────────────────────────────────────
            optim_d.zero_grad()

            y_df_hat_r, y_df_hat_g, _, _ = mpd(audio, y_g_hat.detach())
            loss_disc_f, _, _             = discriminator_loss(y_df_hat_r, y_df_hat_g)

            y_ds_hat_r, y_ds_hat_g, _, _ = msd(audio, y_g_hat.detach())
            loss_disc_s, _, _             = discriminator_loss(y_ds_hat_r, y_ds_hat_g)

            loss_disc_all = loss_disc_f + loss_disc_s
            loss_disc_all.backward()
            optim_d.step()

            # ── Generator update ──────────────────────────────────────────────
            optim_g.zero_grad()

            # Mel-spectrogram loss (against GT mel computed from GT wav segment)
            loss_mel = F.l1_loss(mel_loss, y_g_hat_mel) * 45

            y_df_hat_r, y_df_hat_g, fmap_f_r, fmap_f_g = mpd(audio, y_g_hat)
            y_ds_hat_r, y_ds_hat_g, fmap_s_r, fmap_s_g = msd(audio, y_g_hat)

            loss_fm_f   = feature_loss(fmap_f_r, fmap_f_g)
            loss_fm_s   = feature_loss(fmap_s_r, fmap_s_g)
            loss_gen_f, _ = generator_loss(y_df_hat_g)
            loss_gen_s, _ = generator_loss(y_ds_hat_g)

            loss_gen_all = loss_gen_f + loss_gen_s + loss_fm_f + loss_fm_s + loss_mel
            loss_gen_all.backward()
            optim_g.step()

            # ── Logging ───────────────────────────────────────────────────────
            # Always update tqdm postfix with latest losses
            pbar.set_postfix(
                G=f"{loss_gen_all.item():.3f}",
                mel=f"{loss_mel.item():.3f}",
                D=f"{loss_disc_all.item():.3f}",
                s=f"{time.time() - batch_start:.2f}",
            )
            pbar.set_description(
                f"Ep {epoch+1:04d}/{a.training_epochs} | step {steps}"
            )

            if steps % a.summary_interval == 0:
                sw.add_scalar("Train/Generator_Loss_Total", loss_gen_all.item(), steps)
                sw.add_scalar("Train/Mel_Spec_Loss",        loss_mel.item(),     steps)
                sw.add_scalar("Train/Discriminator_Loss",   loss_disc_all.item(), steps)
                sw.add_scalar("Train/Feature_Matching_Loss",
                              (loss_fm_f + loss_fm_s).item(), steps)
                # Mirror to wandb
                wandb.log({
                    "train/G_loss_total"   : loss_gen_all.item(),
                    "train/mel_loss"       : loss_mel.item(),
                    "train/D_loss"         : loss_disc_all.item(),
                    "train/fm_loss"        : (loss_fm_f + loss_fm_s).item(),
                    "train/G_adv_loss"     : (loss_gen_f + loss_gen_s).item(),
                    "step"                 : steps,
                }, step=steps)

            # ── wandb mel visualisation every viz_interval steps ──────────────
            if steps % a.viz_interval == 0:
                _log_wandb_viz(
                    mel        = mel[0],           # input  (n_mels, T)
                    y_g_hat    = y_g_hat[0],       # generated wav (1, T)
                    audio      = audio[0],         # GT wav (1, T)
                    mel_loss   = mel_loss[0],      # GT mel (n_mels, T)
                    y_g_hat_mel= y_g_hat_mel[0],   # generated mel (n_mels, T)
                    steps      = steps,
                    sr         = h.sampling_rate,
                )

            # ── Checkpoint ────────────────────────────────────────────────────
            if steps % a.checkpoint_interval == 0 and steps != 0:
                _save_checkpoints(
                    a, generator, mpd, msd, optim_g, optim_d, steps, epoch
                )

            # ── Validation ────────────────────────────────────────────────────
            if steps % a.validation_interval == 0:
                _run_validation(
                    generator, val_loader, sw, steps, h, device
                )
                generator.train()
                mpd.train()
                msd.train()

            steps += 1

        scheduler_g.step()
        scheduler_d.step()

        print(
            f"  → Epoch {epoch + 1} done in "
            f"{time.time() - epoch_start:.1f}s\n"
        )

    # Final checkpoint
    _save_checkpoints(a, generator, mpd, msd, optim_g, optim_d, steps, a.training_epochs)
    print("Training complete.")



# ════════════════════════════════════════════════════════════════════════════
# wandb visualisation helper
# ════════════════════════════════════════════════════════════════════════════

def _mel_to_image(mel_tensor: torch.Tensor) -> np.ndarray:
    """
    Convert a (n_mels, T) mel tensor to an RGB numpy image (H, W, 3)
    suitable for wandb.Image.
    """
    mel_np = mel_tensor.detach().cpu().float().numpy()
    fig, ax = plt.subplots(figsize=(6, 2), dpi=100)
    ax.imshow(mel_np, origin="lower", aspect="auto", cmap="magma",
              interpolation="nearest")
    ax.set_xlabel("Frames")
    ax.set_ylabel("Mel bins")
    ax.margins(0)
    fig.tight_layout(pad=0.3)
    fig.canvas.draw()
    w, h_px = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    img = buf.reshape(h_px, w, 4)[:, :, :3]   # RGBA → RGB
    plt.close(fig)
    return img


def _log_wandb_viz(
    mel        : torch.Tensor,   # (n_mels, T)   — ScalerGAN/DiffATSM corrected input
    y_g_hat    : torch.Tensor,   # (1, T_wav)    — HiFi-GAN generated waveform
    audio      : torch.Tensor,   # (1, T_wav)    — GT waveform
    mel_loss   : torch.Tensor,   # (n_mels, T)   — GT mel
    y_g_hat_mel: torch.Tensor,   # (n_mels, T)   — generated mel
    steps      : int,
    sr         : int,
):
    """
    Log three panels of mel images + generated and GT audio to wandb.

    Panel 1 — Input mel  : ScalerGAN/DiffATSM-corrected mel fed into HiFi-GAN
    Panel 2 — Gen mel    : mel computed from HiFi-GAN output wav
    Panel 3 — GT mel     : mel computed from GT wav (target)
    Audio   — generated and GT wavs (listen in wandb)
    """
    log_dict = {}

    # ── Mel spectrogram images ────────────────────────────────────────────────
    try:
        img_input = _mel_to_image(mel)
        img_gen   = _mel_to_image(y_g_hat_mel)
        img_gt    = _mel_to_image(mel_loss)

        log_dict["viz/mel_input_scalergan"] = wandb.Image(
            img_input, caption=f"Input mel (ScalerGAN corrected) — step {steps}"
        )
        log_dict["viz/mel_generated_hifigan"] = wandb.Image(
            img_gen, caption=f"Generated mel (HiFi-GAN output) — step {steps}"
        )
        log_dict["viz/mel_gt"] = wandb.Image(
            img_gt, caption=f"GT mel (target) — step {steps}"
        )
    except Exception as e:
        print(f"  [wandb] mel image logging failed: {e}")

    # ── Audio samples ─────────────────────────────────────────────────────────
    try:
        # Generated wav — (1, T) → (T,) float32, clamp to [-1, 1]
        gen_wav = y_g_hat.squeeze(0).detach().cpu().float().numpy()
        gen_wav = np.clip(gen_wav, -1.0, 1.0)
        log_dict["audio/generated"] = wandb.Audio(
            gen_wav, sample_rate=sr,
            caption=f"HiFi-GAN generated — step {steps}"
        )

        # GT wav
        gt_wav = audio.squeeze(0).detach().cpu().float().numpy()
        gt_wav = np.clip(gt_wav, -1.0, 1.0)
        log_dict["audio/gt"] = wandb.Audio(
            gt_wav, sample_rate=sr,
            caption=f"Ground truth — step {steps}"
        )
    except Exception as e:
        print(f"  [wandb] audio logging failed: {e}")

    wandb.log(log_dict, step=steps)
    # Force upload so images appear in dashboard immediately
    try:
        wandb.run._backend.interface.publish_files({})
    except Exception:
        pass   # flush best-effort only

# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════

def _save_checkpoints(a, generator, mpd, msd, optim_g, optim_d, steps, epoch):
    g_path  = os.path.join(a.checkpoint_path, f"g_{steps:08d}")
    do_path = os.path.join(a.checkpoint_path, f"do_{steps:08d}")

    save_checkpoint(g_path, {"generator": generator.state_dict()})
    save_checkpoint(do_path, {
        "mpd":    mpd.state_dict(),
        "msd":    msd.state_dict(),
        "optim_g": optim_g.state_dict(),
        "optim_d": optim_d.state_dict(),
        "steps":  steps,
        "epoch":  epoch,
    })


def _run_validation(generator, val_loader, sw, steps, h, device):
    generator.eval()
    val_err_total = 0.0

    with torch.no_grad():
        for j, batch in enumerate(val_loader):
            mel, audio, _, mel_loss = batch
            mel      = mel.to(device)
            mel_loss = mel_loss.to(device)

            y_g_hat = generator(mel)

            y_g_hat_mel = _mel_spectrogram(
                y_g_hat.squeeze(1),
                h.n_fft,
                h.num_mels,
                h.sampling_rate,
                h.hop_size,
                h.win_size,
                h.fmin,
                getattr(h, "fmax_loss", h.fmax),
            )
            val_err_total += F.l1_loss(mel_loss, y_g_hat_mel).item()

            # Log a few audio samples
            if j < 4:
                sw.add_audio(
                    f"Val/generated_{j}",
                    y_g_hat[0],
                    steps,
                    h.sampling_rate,
                )
                if steps == 0:
                    sw.add_audio(
                        f"Val/gt_{j}",
                        audio[0].unsqueeze(0).to(device),
                        steps,
                        h.sampling_rate,
                    )

    if val_err_total == 0.0:
        print("  [Validation] skipped — no validation items in dataset.")
        return
    val_err = val_err_total / max(j + 1, 1)
    sw.add_scalar("Val/Mel_Spec_Loss", val_err, steps)
    wandb.log({"val/mel_loss": val_err, "step": steps}, step=steps)
    print(f"  [Validation] mel loss: {val_err:.4f}")


# ════════════════════════════════════════════════════════════════════════════
# Entry point
# ════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Train HiFi-GAN on WSOLA+DiffATSM-corrected mels."
    )
    # Data
    p.add_argument("--wav_dir",        required=True,
                   help="Directory containing LJSpeech .wav files.")
    p.add_argument("--train_filelist", required=True,
                   help="Text file listing training wav stems or paths.")
    p.add_argument("--val_filelist",   required=True,
                   help="Text file listing validation wav stems or paths.")
    p.add_argument("--cache_dir",      required=True,
                   help="Directory with precomputed .npy mels from precompute_tsm_mels.py.")
    p.add_argument("--rates", nargs="+", type=float, default=[0.8, 1.2],
                   help="TSM rates that were precomputed. Must match precompute step.")

    # Config & checkpoints
    p.add_argument("--config",           required=True,
                   help="Path to HiFi-GAN config JSON (e.g. hifi_gan/config_v1.json).")
    p.add_argument("--checkpoint_path",  default="cp_hifigan_tsm",
                   help="Directory to save/load checkpoints.")

    # Training schedule
    p.add_argument("--training_epochs",      type=int, default=3100)
    p.add_argument("--stdout_interval",      type=int, default=5)
    p.add_argument("--checkpoint_interval",  type=int, default=5000)
    p.add_argument("--summary_interval",     type=int, default=100)
    p.add_argument("--validation_interval",  type=int, default=1000)
    p.add_argument("--viz_interval",          type=int, default=50,
                   help="Steps between wandb mel/audio visualisations.")
    p.add_argument("--wandb_project",         type=str, default="hifigan-tsm",
                   help="Weights & Biases project name.")

    return p.parse_args()


def main():
    a = parse_args()

    # Load HiFi-GAN config
    with open(a.config) as fh:
        h = AttrDict(json.loads(fh.read()))

    # Copy config into checkpoint dir for reproducibility
    os.makedirs(a.checkpoint_path, exist_ok=True)
    import shutil
    shutil.copyfile(a.config, os.path.join(a.checkpoint_path, "config.json"))

    torch.manual_seed(h.seed)

    print(f"Config loaded: {a.config}")
    print(f"  sampling_rate : {h.sampling_rate}")
    print(f"  num_mels      : {h.num_mels}")
    print(f"  segment_size  : {h.segment_size}")
    print(f"  batch_size    : {h.batch_size}")
    print(f"  num_workers   : {h.num_workers}")

    train(a, h)


if __name__ == "__main__":
    main()