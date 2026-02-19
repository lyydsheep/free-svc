#!/usr/bin/env python3
"""
scripts/separate.py — Song vocal/instrumental separation for SVC.

Usage:
    python scripts/separate.py --song <path> [--out-dir <dir>]

Input:  a song file (mp3 / wav / flac / m4a / ogg)
Output: <out-dir>/
            vocal.wav   — lead vocals (mono, 44100 Hz)
            inst.wav    — drums + bass + other (stereo, 44100 Hz)

Uses Demucs v4 with the `htdemucs_ft` model (fine-tuned 4-stem variant,
best quality for vocal isolation).
"""

import argparse
import logging
import shutil
import subprocess
import sys
from pathlib import Path

# ── project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable

# ── defaults ──────────────────────────────────────────────────────────────────
DEFAULT_MODEL = "htdemucs_ft"   # fine-tuned 4-stem model; best vocal quality
DEFAULT_OUT_DIR = "data/separated"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── helpers ───────────────────────────────────────────────────────────────────

def run_demucs(song_path: Path, raw_out_dir: Path, model: str, device: str) -> None:
    """
    Invoke Demucs via subprocess.

    Demucs writes stems to:
        <raw_out_dir>/<model>/<song_stem>/vocals.wav
        <raw_out_dir>/<model>/<song_stem>/drums.wav
        <raw_out_dir>/<model>/<song_stem>/bass.wav
        <raw_out_dir>/<model>/<song_stem>/other.wav
    """
    cmd = [
        PYTHON, "-m", "demucs",
        "--name", model,
        "--out", str(raw_out_dir),
        "--device", device,
        str(song_path),
    ]
    log.info("── Demucs separation ──")
    log.info("$ %s", " ".join(str(c) for c in cmd))

    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        log.error("Demucs failed with exit code %d", result.returncode)
        sys.exit(result.returncode)

    log.info("✅ Demucs separation complete")


def merge_instrumental(stems_dir: Path, inst_out: Path) -> None:
    """
    Merge drums + bass + other into a single inst.wav using ffmpeg.

    ffmpeg amix filter averages the streams; we use volume=2 to compensate
    for the level drop when mixing 3 tracks.
    """
    drums = stems_dir / "drums.wav"
    bass = stems_dir / "bass.wav"
    other = stems_dir / "other.wav"

    missing = [p for p in (drums, bass, other) if not p.exists()]
    if missing:
        log.error("Missing stem file(s): %s", [str(p) for p in missing])
        sys.exit(1)

    cmd = [
        "ffmpeg", "-y",
        "-i", str(drums),
        "-i", str(bass),
        "-i", str(other),
        "-filter_complex",
        "[0:a][1:a][2:a]amix=inputs=3:normalize=0,volume=2[out]",
        "-map", "[out]",
        "-ar", "44100",
        str(inst_out),
    ]
    log.info("── Merging instrumental stems ──")
    log.info("$ %s", " ".join(str(c) for c in cmd))

    result = subprocess.run(cmd)
    if result.returncode != 0:
        log.error("ffmpeg merge failed with exit code %d", result.returncode)
        sys.exit(result.returncode)

    log.info("✅ Instrumental merged → %s", inst_out)


def collect_outputs(
    raw_out_dir: Path,
    model: str,
    song_path: Path,
    out_dir: Path,
) -> tuple[Path, Path]:
    """
    Locate Demucs output stems and copy/rename them to out_dir.

    Returns (vocal_path, inst_path).
    """
    song_stem = song_path.stem
    stems_dir = raw_out_dir / model / song_stem

    if not stems_dir.is_dir():
        log.error(
            "Expected Demucs output directory not found: %s\n"
            "Check that the model name and song filename are correct.",
            stems_dir,
        )
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy vocals
    vocal_src = stems_dir / "vocals.wav"
    if not vocal_src.exists():
        log.error("vocals.wav not found in %s", stems_dir)
        sys.exit(1)

    vocal_dst = out_dir / "vocal.wav"
    shutil.copy2(vocal_src, vocal_dst)
    log.info("  vocal.wav  → %s", vocal_dst)

    # Merge and copy instrumental
    inst_dst = out_dir / "inst.wav"
    merge_instrumental(stems_dir, inst_dst)

    return vocal_dst, inst_dst


# ── main pipeline ─────────────────────────────────────────────────────────────

def separate(song_path: Path, out_dir: Path, model: str, device: str) -> None:
    if not song_path.exists():
        log.error("Song file not found: %s", song_path)
        sys.exit(1)

    log.info("Song     : %s", song_path)
    log.info("Model    : %s", model)
    log.info("Device   : %s", device)
    log.info("Output   : %s", out_dir)

    # Demucs writes raw stems to a temp subdirectory
    raw_out_dir = out_dir / "_demucs_raw"

    run_demucs(song_path, raw_out_dir, model, device)

    vocal_path, inst_path = collect_outputs(raw_out_dir, model, song_path, out_dir)

    # Print summary
    log.info("─" * 50)
    log.info("✅ Separation complete")
    log.info("   vocal.wav : %s  (%.1f MB)", vocal_path,
             vocal_path.stat().st_size / 1024 / 1024)
    log.info("   inst.wav  : %s  (%.1f MB)", inst_path,
             inst_path.stat().st_size / 1024 / 1024)
    log.info("")
    log.info("Next step → scripts/infer.py --vocal %s --user-id <id>", vocal_path)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Separate vocals and instrumental from a song using Demucs v4."
    )
    parser.add_argument(
        "--song", required=True, type=Path,
        help="Path to the input song file (mp3 / wav / flac / m4a / ogg)",
    )
    parser.add_argument(
        "--out-dir", default=DEFAULT_OUT_DIR, type=Path,
        help=f"Output directory for separated stems (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        choices=["htdemucs", "htdemucs_ft", "htdemucs_6s", "mdx_extra"],
        help=f"Demucs model to use (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--device", default="mps",
        choices=["mps", "cuda", "cpu"],
        help='Compute device: "mps" for Apple Silicon, "cuda" for NVIDIA, "cpu" as fallback (default: mps)',
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    separate(
        song_path=args.song,
        out_dir=args.out_dir,
        model=args.model,
        device=args.device,
    )
