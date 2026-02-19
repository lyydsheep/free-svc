#!/usr/bin/env python3
"""
scripts/mix.py — Mix converted vocals with instrumental to produce the final cover.

Usage:
    python scripts/mix.py \\
        --vocal  data/separated/<song>/user_vocal.wav \\
        --inst   data/separated/<song>/inst.wav \\
        --out    data/output/<song>_cover.mp3 \\
        [--vocal-gain 0.0] [--inst-gain 0.0] [--bitrate 320k]

Input:
    user_vocal.wav  — voice-converted vocals (output of infer.py)
    inst.wav        — instrumental track (output of separate.py)

Output:
    <out>.mp3       — final stereo cover at 320 kbps

Pipeline:
    1. Load both tracks with pydub
    2. RMS-based volume normalization (align vocal & inst loudness)
    3. Duration alignment check (warn if gap > 500 ms, trim/pad to match)
    4. Merge to stereo (vocal panned center, inst stereo)
    5. Export as MP3 at 320 kbps
"""

import argparse
import logging
import math
import sys
from pathlib import Path

from pydub import AudioSegment

# ── defaults ──────────────────────────────────────────────────────────────────
DEFAULT_BITRATE = "320k"
DEFAULT_VOCAL_GAIN = 0.0    # dB adjustment on top of RMS normalization
DEFAULT_INST_GAIN = 0.0     # dB adjustment on top of RMS normalization
TARGET_RMS_DBFS = -20.0     # target loudness for both tracks before mixing
MAX_DURATION_GAP_MS = 500   # warn if tracks differ by more than this (ms)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── audio helpers ─────────────────────────────────────────────────────────────

def load_audio(path: Path) -> AudioSegment:
    """Load an audio file into a pydub AudioSegment."""
    log.info("  loading  : %s", path)
    seg = AudioSegment.from_file(str(path))
    log.info("    duration : %.2f s  |  channels : %d  |  sample_rate : %d Hz",
             len(seg) / 1000, seg.channels, seg.frame_rate)
    return seg


def rms_dbfs(seg: AudioSegment) -> float:
    """Return the RMS level of an AudioSegment in dBFS."""
    return seg.dBFS


def normalize_to_target(seg: AudioSegment, target_dbfs: float) -> AudioSegment:
    """
    Apply gain so that the segment's RMS level equals target_dbfs.

    If the segment is silent (dBFS = -inf), return it unchanged.
    """
    current = rms_dbfs(seg)
    if current == float("-inf"):
        log.warning("    track is silent — skipping normalization")
        return seg
    gain_db = target_dbfs - current
    log.info("    RMS %.1f dBFS  →  applying %+.1f dB gain", current, gain_db)
    return seg.apply_gain(gain_db)


def ensure_stereo(seg: AudioSegment) -> AudioSegment:
    """Convert mono to stereo by duplicating the channel."""
    if seg.channels == 1:
        return seg.set_channels(2)
    return seg


def align_duration(vocal: AudioSegment, inst: AudioSegment) -> tuple[AudioSegment, AudioSegment]:
    """
    Align the two tracks to the same duration.

    Strategy:
    - If the gap is within MAX_DURATION_GAP_MS, silently pad the shorter one.
    - If the gap is larger, log a warning and still pad (do not truncate).
    """
    v_ms = len(vocal)
    i_ms = len(inst)
    gap_ms = abs(v_ms - i_ms)

    if gap_ms == 0:
        return vocal, inst

    if gap_ms > MAX_DURATION_GAP_MS:
        log.warning(
            "Duration mismatch: vocal=%.2fs  inst=%.2fs  (gap=%.2fs > %.2fs threshold). "
            "Padding shorter track with silence.",
            v_ms / 1000, i_ms / 1000, gap_ms / 1000, MAX_DURATION_GAP_MS / 1000,
        )
    else:
        log.info(
            "  duration alignment: vocal=%.2fs  inst=%.2fs  (gap=%dms — padding)",
            v_ms / 1000, i_ms / 1000, gap_ms,
        )

    target_ms = max(v_ms, i_ms)
    silence = AudioSegment.silent(duration=target_ms, frame_rate=vocal.frame_rate)

    if v_ms < target_ms:
        vocal = vocal + AudioSegment.silent(
            duration=target_ms - v_ms, frame_rate=vocal.frame_rate
        )
    if i_ms < target_ms:
        inst = inst + AudioSegment.silent(
            duration=target_ms - i_ms, frame_rate=inst.frame_rate
        )

    return vocal, inst


# ── core mix ──────────────────────────────────────────────────────────────────

def mix(
    vocal_path: Path,
    inst_path: Path,
    out_path: Path,
    vocal_gain_db: float = DEFAULT_VOCAL_GAIN,
    inst_gain_db: float = DEFAULT_INST_GAIN,
    target_rms_dbfs: float = TARGET_RMS_DBFS,
    bitrate: str = DEFAULT_BITRATE,
) -> None:
    """
    Mix voice-converted vocals with instrumental and export as MP3.

    Args:
        vocal_path:     Path to the converted vocal WAV (output of infer.py).
        inst_path:      Path to the instrumental WAV (output of separate.py).
        out_path:       Destination path for the final MP3.
        vocal_gain_db:  Additional dB gain applied to vocal after normalization.
        inst_gain_db:   Additional dB gain applied to instrumental after normalization.
        target_rms_dbfs: Target RMS loudness (dBFS) for both tracks before mixing.
        bitrate:        MP3 export bitrate (e.g. "320k").
    """
    # ── validate inputs ───────────────────────────────────────────────────────
    for label, p in [("vocal", vocal_path), ("inst", inst_path)]:
        if not p.exists():
            log.error("%s file not found: %s", label, p)
            sys.exit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    log.info("── Mix Pipeline ──────────────────────────────────────────────")
    log.info("  vocal      : %s", vocal_path)
    log.info("  inst       : %s", inst_path)
    log.info("  output     : %s", out_path)
    log.info("  target RMS : %.1f dBFS", target_rms_dbfs)
    log.info("  vocal gain : %+.1f dB", vocal_gain_db)
    log.info("  inst gain  : %+.1f dB", inst_gain_db)
    log.info("  bitrate    : %s", bitrate)
    log.info("─" * 60)

    # ── step 1: load ──────────────────────────────────────────────────────────
    log.info("[1/5] Loading audio tracks …")
    vocal = load_audio(vocal_path)
    inst = load_audio(inst_path)

    # ── step 2: RMS normalization ─────────────────────────────────────────────
    log.info("[2/5] RMS normalization (target: %.1f dBFS) …", target_rms_dbfs)
    log.info("  vocal:")
    vocal = normalize_to_target(vocal, target_rms_dbfs)
    log.info("  inst:")
    inst = normalize_to_target(inst, target_rms_dbfs)

    # Apply manual gain adjustments
    if vocal_gain_db != 0.0:
        log.info("  applying vocal gain: %+.1f dB", vocal_gain_db)
        vocal = vocal.apply_gain(vocal_gain_db)
    if inst_gain_db != 0.0:
        log.info("  applying inst gain: %+.1f dB", inst_gain_db)
        inst = inst.apply_gain(inst_gain_db)

    # ── step 3: duration alignment ────────────────────────────────────────────
    log.info("[3/5] Duration alignment …")
    vocal, inst = align_duration(vocal, inst)

    # ── step 4: stereo conversion + overlay ───────────────────────────────────
    log.info("[4/5] Merging to stereo …")
    vocal = ensure_stereo(vocal)
    inst = ensure_stereo(inst)

    # Overlay: vocal on top of inst (both already normalized)
    mixed = inst.overlay(vocal)
    log.info("  mixed duration: %.2f s", len(mixed) / 1000)

    # ── step 5: export ────────────────────────────────────────────────────────
    log.info("[5/5] Exporting MP3 (%s) …", bitrate)
    mixed.export(str(out_path), format="mp3", bitrate=bitrate)

    if not out_path.exists():
        log.error("Export finished but output file not found: %s", out_path)
        sys.exit(1)

    size_mb = out_path.stat().st_size / 1024 / 1024
    log.info("─" * 60)
    log.info("✅ Mix complete")
    log.info("   output   : %s  (%.1f MB)", out_path, size_mb)
    log.info("   duration : %.2f s", len(mixed) / 1000)
    log.info("")
    log.info("🎵 Your cover is ready — enjoy!")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Mix voice-converted vocals with instrumental to produce the final cover MP3.\n"
            "Applies RMS normalization, duration alignment, and stereo merge."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--vocal", required=True, type=Path,
        help="Path to the converted vocal WAV (output of infer.py)",
    )
    parser.add_argument(
        "--inst", required=True, type=Path,
        help="Path to the instrumental WAV (output of separate.py)",
    )
    parser.add_argument(
        "--out", required=True, type=Path,
        help="Output path for the final MP3 (e.g. data/output/my_cover.mp3)",
    )
    parser.add_argument(
        "--vocal-gain", default=DEFAULT_VOCAL_GAIN, type=float,
        metavar="DB",
        help=f"Additional dB gain on vocal after RMS normalization (default: {DEFAULT_VOCAL_GAIN:+.1f}). "
             "Use positive values to boost vocals, negative to reduce.",
    )
    parser.add_argument(
        "--inst-gain", default=DEFAULT_INST_GAIN, type=float,
        metavar="DB",
        help=f"Additional dB gain on instrumental after RMS normalization (default: {DEFAULT_INST_GAIN:+.1f}). "
             "Use positive values to boost instrumental, negative to reduce.",
    )
    parser.add_argument(
        "--target-rms", default=TARGET_RMS_DBFS, type=float,
        metavar="DBFS",
        help=f"Target RMS loudness in dBFS for both tracks before mixing "
             f"(default: {TARGET_RMS_DBFS}). Lower = quieter.",
    )
    parser.add_argument(
        "--bitrate", default=DEFAULT_BITRATE,
        choices=["128k", "192k", "256k", "320k"],
        help=f"MP3 export bitrate (default: {DEFAULT_BITRATE})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    mix(
        vocal_path=args.vocal,
        inst_path=args.inst,
        out_path=args.out,
        vocal_gain_db=args.vocal_gain,
        inst_gain_db=args.inst_gain,
        target_rms_dbfs=args.target_rms,
        bitrate=args.bitrate,
    )
