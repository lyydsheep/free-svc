#!/usr/bin/env python3
"""
scripts/train.py — RVC v2 training pipeline for SVC.

Usage (run from the project root, with .venv activated):
    python scripts/train.py --user-id <id> [options]

Pipeline:
    1. Preprocess  — resample + slice audio into Applio's logs/<model> dir
    2. Extract     — HuBERT embeddings + RMVPE F0 extraction
    3. Train       — fine-tune RVC v2 on pretrained base model
    4. Index       — build FAISS index from extracted features

Output:
    vendor/Applio/logs/<user_id>/<user_id>.pth   (latest checkpoint)
    vendor/Applio/logs/<user_id>/<user_id>.index (FAISS index)
    models/<user_id>/model.pth
    models/<user_id>/model.index
"""

import argparse
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ── project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
APPLIO_DIR = PROJECT_ROOT / "vendor" / "Applio"
PYTHON = sys.executable

# ── defaults ──────────────────────────────────────────────────────────────────
DEFAULT_SAMPLE_RATE = 40000
DEFAULT_EPOCHS = 200
DEFAULT_BATCH_SIZE = 8          # conservative default for GPU with 24 GB VRAM
DEFAULT_SAVE_EVERY = 25
DEFAULT_F0_METHOD = "rmvpe"
DEFAULT_EMBEDDER = "contentvec"
DEFAULT_GPU = "0"               # GPU index; use "-" for CPU-only
DEFAULT_CPU_CORES = max(1, os.cpu_count() // 2)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── helpers ───────────────────────────────────────────────────────────────────

def run(cmd: list[str], step: str) -> None:
    """Run a subprocess command, raising on failure."""
    log.info("── %s ──", step)
    log.info("$ %s", " ".join(str(c) for c in cmd))
    result = subprocess.run(cmd, cwd=str(APPLIO_DIR))
    if result.returncode != 0:
        log.error("Step '%s' failed with exit code %d", step, result.returncode)
        sys.exit(result.returncode)
    log.info("✅ %s complete", step)


def copy_model_outputs(user_id: str, models_dir: Path) -> None:
    """Copy the trained .pth and .index files to models/<user_id>/."""
    applio_logs = APPLIO_DIR / "logs" / user_id
    out_dir = models_dir / user_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Applio saves the latest checkpoint as <model_name>.pth
    pth_src = applio_logs / f"{user_id}.pth"
    index_src = applio_logs / f"{user_id}.index"

    copied = []
    for src, dst_name in [(pth_src, "model.pth"), (index_src, "model.index")]:
        if src.exists():
            dst = out_dir / dst_name
            shutil.copy2(src, dst)
            copied.append(dst_name)
            log.info("  Copied %s → %s", src.name, dst)
        else:
            log.warning("  Expected output not found: %s", src)

    if copied:
        log.info("✅ Model outputs saved to %s", out_dir)
    else:
        log.error("No model outputs were found. Training may have failed.")
        sys.exit(1)


# ── pipeline steps ────────────────────────────────────────────────────────────

def step_preprocess(
    user_id: str,
    slices_dir: Path,
    sample_rate: int,
    cpu_cores: int,
) -> None:
    """
    Call Applio's preprocess script to resample and organise audio into
    vendor/Applio/logs/<user_id>/sliced_audios/ and sliced_audios_16k/.

    We pass cut_preprocess="Skip" because our preprocess.py has already
    done the slicing; Applio only needs to resample to 16 kHz for feature
    extraction.
    """
    script = APPLIO_DIR / "rvc" / "train" / "preprocess" / "preprocess.py"
    exp_dir = APPLIO_DIR / "logs" / user_id

    run(
        [
            PYTHON, str(script),
            str(exp_dir),          # experiment directory
            str(slices_dir),       # input audio root
            str(sample_rate),      # target sample rate (40000)
            str(cpu_cores),        # number of CPU workers
            "Skip",                # cut_preprocess: already sliced
            "False",               # process_effects
            "False",               # noise_reduction
            "0.0",                 # reduction_strength
            "3.0",                 # chunk_len (unused when Skip)
            "0.3",                 # overlap_len (unused when Skip)
            "none",                # normalization_mode
        ],
        step="Preprocess",
    )


def step_extract(
    user_id: str,
    f0_method: str,
    cpu_cores: int,
    gpu: str,
    sample_rate: int,
    embedder_model: str,
) -> None:
    """Extract HuBERT embeddings and RMVPE F0 features."""
    script = APPLIO_DIR / "rvc" / "train" / "extract" / "extract.py"
    exp_dir = APPLIO_DIR / "logs" / user_id

    run(
        [
            PYTHON, str(script),
            str(exp_dir),
            f0_method,
            str(cpu_cores),
            gpu,
            str(sample_rate),
            embedder_model,
            "None",   # embedder_model_custom
            "2",      # include_mutes
        ],
        step="Feature & F0 Extraction",
    )


def step_train(
    user_id: str,
    total_epochs: int,
    save_every: int,
    batch_size: int,
    gpu: str,
    sample_rate: int,
) -> None:
    """Fine-tune RVC v2 on the pretrained base model."""
    from rvc.lib.tools.pretrained_selector import pretrained_selector  # noqa: PLC0415

    pg, pd = pretrained_selector("HiFi-GAN", sample_rate)
    if not pg or not pd:
        log.warning(
            "Pretrained base model not found at expected path. "
            "Training will start from scratch (slower convergence)."
        )

    script = APPLIO_DIR / "rvc" / "train" / "train.py"

    run(
        [
            PYTHON, str(script),
            user_id,           # model_name
            str(save_every),   # save_every_epoch
            str(total_epochs), # total_epoch
            str(pg),           # pretrained G path
            str(pd),           # pretrained D path
            gpu,               # gpu index
            str(batch_size),   # batch_size
            str(sample_rate),  # sample_rate
            "True",            # save_only_latest
            "True",            # save_every_weights
            "False",           # cache_data_in_gpu
            "False",           # overtraining_detector
            "50",              # overtraining_threshold
            "False",           # cleanup
            "HiFi-GAN",        # vocoder
            "False",           # checkpointing
        ],
        step="Training",
    )


def step_index(user_id: str) -> None:
    """Build FAISS index from extracted features."""
    script = APPLIO_DIR / "rvc" / "train" / "process" / "extract_index.py"
    exp_dir = APPLIO_DIR / "logs" / user_id

    run(
        [PYTHON, str(script), str(exp_dir), "Auto"],
        step="FAISS Index",
    )


# ── main ──────────────────────────────────────────────────────────────────────

def train(
    user_id: str,
    data_dir: Path,
    models_dir: Path,
    total_epochs: int,
    batch_size: int,
    save_every: int,
    f0_method: str,
    embedder_model: str,
    gpu: str,
    cpu_cores: int,
    sample_rate: int,
    skip_preprocess: bool,
    skip_extract: bool,
    skip_train: bool,
    skip_index: bool,
) -> None:
    slices_dir = data_dir / "users" / user_id / "slices"

    if not slices_dir.is_dir():
        log.error(
            "Slices directory not found: %s\n"
            "Run scripts/preprocess.py first.",
            slices_dir,
        )
        sys.exit(1)

    n_slices = len(list(slices_dir.glob("*.wav")))
    log.info("User: %s | Slices: %d | Epochs: %d | GPU: %s",
             user_id, n_slices, total_epochs, gpu)

    # Add Applio to sys.path so its internal imports work
    sys.path.insert(0, str(APPLIO_DIR))

    if not skip_preprocess:
        step_preprocess(user_id, slices_dir, sample_rate, cpu_cores)
    else:
        log.info("⏭  Skipping preprocess step")

    if not skip_extract:
        step_extract(user_id, f0_method, cpu_cores, gpu, sample_rate, embedder_model)
    else:
        log.info("⏭  Skipping extract step")

    if not skip_train:
        step_train(user_id, total_epochs, save_every, batch_size, gpu, sample_rate)
    else:
        log.info("⏭  Skipping train step")

    if not skip_index:
        step_index(user_id)
    else:
        log.info("⏭  Skipping index step")

    copy_model_outputs(user_id, models_dir)

    log.info("─" * 60)
    log.info("🎉 Training pipeline complete for user '%s'", user_id)
    log.info("   Model : %s", models_dir / user_id / "model.pth")
    log.info("   Index : %s", models_dir / user_id / "model.index")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RVC v2 training pipeline — fine-tune a voice model for SVC."
    )
    parser.add_argument(
        "--user-id", required=True,
        help="User identifier (must match the one used in preprocess.py)",
    )
    parser.add_argument(
        "--data-dir", default="data", type=Path,
        help="Base data directory (default: data/)",
    )
    parser.add_argument(
        "--models-dir", default="models", type=Path,
        help="Output directory for trained models (default: models/)",
    )
    parser.add_argument(
        "--epochs", default=DEFAULT_EPOCHS, type=int,
        help=f"Total training epochs (default: {DEFAULT_EPOCHS})",
    )
    parser.add_argument(
        "--batch-size", default=DEFAULT_BATCH_SIZE, type=int,
        help=f"Batch size (default: {DEFAULT_BATCH_SIZE}; reduce if OOM)",
    )
    parser.add_argument(
        "--save-every", default=DEFAULT_SAVE_EVERY, type=int,
        help=f"Save checkpoint every N epochs (default: {DEFAULT_SAVE_EVERY})",
    )
    parser.add_argument(
        "--f0-method", default=DEFAULT_F0_METHOD,
        choices=["rmvpe", "crepe", "crepe-tiny", "fcpe"],
        help=f"F0 extraction method (default: {DEFAULT_F0_METHOD})",
    )
    parser.add_argument(
        "--embedder", default=DEFAULT_EMBEDDER,
        choices=["contentvec", "spin", "spin-v2"],
        help=f"Embedder model (default: {DEFAULT_EMBEDDER})",
    )
    parser.add_argument(
        "--gpu", default=DEFAULT_GPU,
        help='GPU index for training, e.g. "0" or "0-1"; use "-" for CPU (default: 0)',
    )
    parser.add_argument(
        "--cpu-cores", default=DEFAULT_CPU_CORES, type=int,
        help=f"CPU cores for preprocessing/extraction (default: {DEFAULT_CPU_CORES})",
    )
    parser.add_argument(
        "--sample-rate", default=DEFAULT_SAMPLE_RATE, type=int,
        choices=[32000, 40000, 48000],
        help=f"Sample rate matching the pretrained model (default: {DEFAULT_SAMPLE_RATE})",
    )
    # Skip flags for resuming a partially completed run
    parser.add_argument("--skip-preprocess", action="store_true",
                        help="Skip the preprocess step (already done)")
    parser.add_argument("--skip-extract", action="store_true",
                        help="Skip the feature/F0 extraction step")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip the training step")
    parser.add_argument("--skip-index", action="store_true",
                        help="Skip the FAISS index building step")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        user_id=args.user_id,
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        total_epochs=args.epochs,
        batch_size=args.batch_size,
        save_every=args.save_every,
        f0_method=args.f0_method,
        embedder_model=args.embedder,
        gpu=args.gpu,
        cpu_cores=args.cpu_cores,
        sample_rate=args.sample_rate,
        skip_preprocess=args.skip_preprocess,
        skip_extract=args.skip_extract,
        skip_train=args.skip_train,
        skip_index=args.skip_index,
    )
