"""
svc.train — RVC v2 training pipeline for SVC.

Typical usage
-------------
    from svc.train import train
    from pathlib import Path

    train(
        user_id="alice",
        data_dir=Path("data"),
        models_dir=Path("models"),
    )
"""

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

log = logging.getLogger(__name__)

# ── project paths ─────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_APPLIO_DIR = _PROJECT_ROOT / "vendor" / "Applio"

# ── defaults ──────────────────────────────────────────────────────────────────
DEFAULT_SAMPLE_RATE: int = 40_000
DEFAULT_EPOCHS: int = 200
DEFAULT_BATCH_SIZE: int = 8
DEFAULT_SAVE_EVERY: int = 25
DEFAULT_F0_METHOD: str = "rmvpe"
DEFAULT_EMBEDDER: str = "contentvec"
DEFAULT_GPU: str = "0"
DEFAULT_CPU_CORES: int = max(1, os.cpu_count() // 2)


# ── helpers ───────────────────────────────────────────────────────────────────

def _run(cmd: list[str], step: str, cwd: Path) -> None:
    """Run a subprocess command; exit on failure."""
    log.info("── %s ──", step)
    log.info("$ %s", " ".join(str(c) for c in cmd))
    result = subprocess.run(cmd, cwd=str(cwd))
    if result.returncode != 0:
        log.error("Step '%s' failed with exit code %d", step, result.returncode)
        sys.exit(result.returncode)
    log.info("✅ %s complete", step)


def _copy_model_outputs(user_id: str, models_dir: Path, applio_dir: Path) -> None:
    """Copy trained .pth and .index files to models/<user_id>/."""
    applio_logs = applio_dir / "logs" / user_id
    out_dir = models_dir / user_id
    out_dir.mkdir(parents=True, exist_ok=True)

    copied = []
    for src_name, dst_name in [(f"{user_id}.pth", "model.pth"),
                                (f"{user_id}.index", "model.index")]:
        src = applio_logs / src_name
        if src.exists():
            dst = out_dir / dst_name
            shutil.copy2(src, dst)
            copied.append(dst_name)
            log.info("  Copied %s → %s", src.name, dst)
        else:
            log.warning("  Expected output not found: %s", src)

    if not copied:
        log.error("No model outputs were found. Training may have failed.")
        sys.exit(1)

    log.info("✅ Model outputs saved to %s", out_dir)


# ── pipeline steps ────────────────────────────────────────────────────────────

def _step_preprocess(
    user_id: str,
    slices_dir: Path,
    sample_rate: int,
    cpu_cores: int,
    applio_dir: Path,
    python: str,
) -> None:
    script = applio_dir / "rvc" / "train" / "preprocess" / "preprocess.py"
    exp_dir = applio_dir / "logs" / user_id
    _run(
        [
            python, str(script),
            str(exp_dir), str(slices_dir), str(sample_rate), str(cpu_cores),
            "Skip", "False", "False", "0.0", "3.0", "0.3", "none",
        ],
        step="Preprocess",
        cwd=applio_dir,
    )


def _step_extract(
    user_id: str,
    f0_method: str,
    cpu_cores: int,
    gpu: str,
    sample_rate: int,
    embedder_model: str,
    applio_dir: Path,
    python: str,
) -> None:
    script = applio_dir / "rvc" / "train" / "extract" / "extract.py"
    exp_dir = applio_dir / "logs" / user_id
    _run(
        [
            python, str(script),
            str(exp_dir), f0_method, str(cpu_cores), gpu,
            str(sample_rate), embedder_model, "None", "2",
        ],
        step="Feature & F0 Extraction",
        cwd=applio_dir,
    )


def _step_train(
    user_id: str,
    total_epochs: int,
    save_every: int,
    batch_size: int,
    gpu: str,
    sample_rate: int,
    applio_dir: Path,
    python: str,
) -> None:
    sys.path.insert(0, str(applio_dir))
    from rvc.lib.tools.pretrained_selector import pretrained_selector  # noqa: PLC0415
    pg, pd = pretrained_selector("HiFi-GAN", sample_rate)
    if not pg or not pd:
        log.warning(
            "Pretrained base model not found. Training will start from scratch."
        )

    script = applio_dir / "rvc" / "train" / "train.py"
    _run(
        [
            python, str(script),
            user_id, str(save_every), str(total_epochs),
            str(pg), str(pd), gpu, str(batch_size), str(sample_rate),
            "True", "True", "False", "False", "50", "False", "HiFi-GAN", "False",
        ],
        step="Training",
        cwd=applio_dir,
    )


def _step_index(user_id: str, applio_dir: Path, python: str) -> None:
    script = applio_dir / "rvc" / "train" / "process" / "extract_index.py"
    exp_dir = applio_dir / "logs" / user_id
    _run(
        [python, str(script), str(exp_dir), "Auto"],
        step="FAISS Index",
        cwd=applio_dir,
    )


# ── public API ────────────────────────────────────────────────────────────────

def train(
    user_id: str,
    data_dir: Path = Path("data"),
    models_dir: Path = Path("models"),
    total_epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    save_every: int = DEFAULT_SAVE_EVERY,
    f0_method: str = DEFAULT_F0_METHOD,
    embedder_model: str = DEFAULT_EMBEDDER,
    gpu: str = DEFAULT_GPU,
    cpu_cores: int = DEFAULT_CPU_CORES,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    skip_preprocess: bool = False,
    skip_extract: bool = False,
    skip_train: bool = False,
    skip_index: bool = False,
    applio_dir: Path = _APPLIO_DIR,
    python: str = sys.executable,
) -> tuple[Path, Path]:
    """
    Run the full RVC v2 training pipeline for a user.

    Args:
        user_id:         User identifier (must match the one used in preprocess).
        data_dir:        Base data directory; slices are read from
                         ``<data_dir>/users/<user_id>/slices/``.
        models_dir:      Output directory; model files are written to
                         ``<models_dir>/<user_id>/``.
        total_epochs:    Total training epochs (default: 200).
        batch_size:      Training batch size (default: 8).
        save_every:      Save checkpoint every N epochs (default: 25).
        f0_method:       F0 extraction method (default: ``"rmvpe"``).
        embedder_model:  Embedder model (default: ``"contentvec"``).
        gpu:             GPU index string, e.g. ``"0"`` or ``"0-1"``.
        cpu_cores:       CPU cores for preprocessing/extraction.
        sample_rate:     Sample rate matching the pretrained model (default: 40000).
        skip_preprocess: Skip the preprocess step (already done).
        skip_extract:    Skip the feature/F0 extraction step.
        skip_train:      Skip the training step.
        skip_index:      Skip the FAISS index building step.
        applio_dir:      Path to the Applio vendor directory.
        python:          Python executable to use for subprocesses.

    Returns:
        Tuple of ``(model_pth_path, model_index_path)``.

    Raises:
        SystemExit: If slices directory is missing or any pipeline step fails.
    """
    slices_dir = data_dir / "users" / user_id / "slices"

    if not slices_dir.is_dir():
        log.error(
            "Slices directory not found: %s\n"
            "Run svc.preprocess() first.",
            slices_dir,
        )
        sys.exit(1)

    n_slices = len(list(slices_dir.glob("*.wav")))
    log.info("User: %s | Slices: %d | Epochs: %d | GPU: %s",
             user_id, n_slices, total_epochs, gpu)

    if not skip_preprocess:
        _step_preprocess(user_id, slices_dir, sample_rate, cpu_cores, applio_dir, python)
    else:
        log.info("⏭  Skipping preprocess step")

    if not skip_extract:
        _step_extract(user_id, f0_method, cpu_cores, gpu, sample_rate,
                      embedder_model, applio_dir, python)
    else:
        log.info("⏭  Skipping extract step")

    if not skip_train:
        _step_train(user_id, total_epochs, save_every, batch_size, gpu,
                    sample_rate, applio_dir, python)
    else:
        log.info("⏭  Skipping train step")

    if not skip_index:
        _step_index(user_id, applio_dir, python)
    else:
        log.info("⏭  Skipping index step")

    _copy_model_outputs(user_id, models_dir, applio_dir)

    model_pth = models_dir / user_id / "model.pth"
    model_index = models_dir / user_id / "model.index"

    log.info("🎉 Training pipeline complete for user '%s'", user_id)
    log.info("   Model : %s", model_pth)
    log.info("   Index : %s", model_index)

    return model_pth, model_index
