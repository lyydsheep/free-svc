"""
svc.separate — Song vocal/instrumental separation using Demucs v4.

Typical usage
-------------
    from svc.separate import separate
    from pathlib import Path

    vocal, inst = separate(
        song_path=Path("songs/my_song.mp3"),
        out_dir=Path("data/separated/my_song"),
    )
"""

import logging
import shutil
import subprocess
import sys
from pathlib import Path

log = logging.getLogger(__name__)

# ── defaults ──────────────────────────────────────────────────────────────────
DEFAULT_MODEL: str = "htdemucs_ft"
DEFAULT_DEVICE: str = "mps"


# ── helpers ───────────────────────────────────────────────────────────────────

def _run_demucs(
    song_path: Path,
    raw_out_dir: Path,
    model: str,
    device: str,
    python: str,
) -> None:
    """Invoke Demucs via subprocess and write raw stems to raw_out_dir."""
    cmd = [
        python, "-m", "demucs",
        "--name", model,
        "--out", str(raw_out_dir),
        "--device", device,
        str(song_path),
    ]
    log.info("── Demucs separation ──")
    log.info("$ %s", " ".join(str(c) for c in cmd))

    result = subprocess.run(cmd)
    if result.returncode != 0:
        log.error("Demucs failed with exit code %d", result.returncode)
        sys.exit(result.returncode)

    log.info("✅ Demucs separation complete")


def _merge_instrumental(stems_dir: Path, inst_out: Path) -> None:
    """Merge drums + bass + other into a single inst.wav using ffmpeg amix."""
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
    result = subprocess.run(cmd)
    if result.returncode != 0:
        log.error("ffmpeg merge failed with exit code %d", result.returncode)
        sys.exit(result.returncode)

    log.info("✅ Instrumental merged → %s", inst_out)


def _collect_outputs(
    raw_out_dir: Path,
    model: str,
    song_path: Path,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Locate Demucs output stems and copy/rename them to out_dir."""
    stems_dir = raw_out_dir / model / song_path.stem

    if not stems_dir.is_dir():
        log.error(
            "Expected Demucs output directory not found: %s\n"
            "Check that the model name and song filename are correct.",
            stems_dir,
        )
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)

    vocal_src = stems_dir / "vocals.wav"
    if not vocal_src.exists():
        log.error("vocals.wav not found in %s", stems_dir)
        sys.exit(1)

    vocal_dst = out_dir / "vocal.wav"
    shutil.copy2(vocal_src, vocal_dst)
    log.info("  vocal.wav  → %s", vocal_dst)

    inst_dst = out_dir / "inst.wav"
    _merge_instrumental(stems_dir, inst_dst)

    return vocal_dst, inst_dst


# ── public API ────────────────────────────────────────────────────────────────

def separate(
    song_path: Path,
    out_dir: Path,
    model: str = DEFAULT_MODEL,
    device: str = DEFAULT_DEVICE,
    python: str = sys.executable,
) -> tuple[Path, Path]:
    """
    Separate vocals and instrumental from a song using Demucs v4.

    Args:
        song_path: Path to the input song file (mp3/wav/flac/m4a/ogg).
        out_dir:   Output directory; ``vocal.wav`` and ``inst.wav`` are written here.
        model:     Demucs model name (default: ``htdemucs_ft``).
        device:    Compute device — ``"mps"``, ``"cuda"``, or ``"cpu"``.
        python:    Python executable to use for the Demucs subprocess.

    Returns:
        Tuple of ``(vocal_path, inst_path)``.

    Raises:
        SystemExit: If the song file is not found or Demucs fails.
    """
    if not song_path.exists():
        log.error("Song file not found: %s", song_path)
        sys.exit(1)

    log.info("Song     : %s", song_path)
    log.info("Model    : %s", model)
    log.info("Device   : %s", device)
    log.info("Output   : %s", out_dir)

    raw_out_dir = out_dir / "_demucs_raw"
    _run_demucs(song_path, raw_out_dir, model, device, python)
    vocal_path, inst_path = _collect_outputs(raw_out_dir, model, song_path, out_dir)

    log.info("✅ Separation complete")
    log.info("   vocal.wav : %s  (%.1f MB)", vocal_path,
             vocal_path.stat().st_size / 1024 / 1024)
    log.info("   inst.wav  : %s  (%.1f MB)", inst_path,
             inst_path.stat().st_size / 1024 / 1024)

    return vocal_path, inst_path
