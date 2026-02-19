#!/usr/bin/env python3
"""
scripts/preprocess.py — User audio preprocessing for SVC training.

Usage:
    python scripts/preprocess.py --user-id <id> --audio-dir <dir>

Input:  directory containing raw recordings (mp3 / wav / m4a)
Output: data/users/<user_id>/slices/  — mono 40000 Hz WAV segments
"""

import argparse
import logging
import sys
from pathlib import Path

from pydub import AudioSegment
from pydub.silence import detect_nonsilent

# ── constants ────────────────────────────────────────────────────────────────
TARGET_SR = 40_000          # Hz required by RVC v2 40k model
MIN_SEGMENT_MS = 2_000      # discard segments shorter than 2 s
MAX_SEGMENT_MS = 10_000     # target upper bound per segment
PREFERRED_SEGMENT_MS = 7_000  # preferred split length
SILENCE_THRESH_DB = -40     # dBFS threshold for silence detection
MIN_SILENCE_MS = 300        # minimum silence duration to split on
RECOMMENDED_MIN_SEGMENTS = 30

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SUPPORTED_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}


# ── helpers ───────────────────────────────────────────────────────────────────

def load_audio(path: Path) -> AudioSegment:
    """Load any supported audio file and convert to mono 40 kHz."""
    audio = AudioSegment.from_file(str(path))
    audio = audio.set_channels(1).set_frame_rate(TARGET_SR)
    return audio


def strip_silence(audio: AudioSegment) -> AudioSegment:
    """Remove leading and trailing silence."""
    ranges = detect_nonsilent(
        audio,
        min_silence_len=MIN_SILENCE_MS,
        silence_thresh=SILENCE_THRESH_DB,
    )
    if not ranges:
        return audio  # all silence — return as-is, will be discarded later
    start_ms, end_ms = ranges[0][0], ranges[-1][1]
    return audio[start_ms:end_ms]


def split_into_segments(audio: AudioSegment) -> list[AudioSegment]:
    """
    Split audio into segments of PREFERRED_SEGMENT_MS length.
    Tries to split on silence boundaries; falls back to hard cuts.
    """
    segments: list[AudioSegment] = []
    total_ms = len(audio)
    cursor = 0

    while cursor < total_ms:
        chunk_end = min(cursor + PREFERRED_SEGMENT_MS, total_ms)
        chunk = audio[cursor:chunk_end]

        # If this is the last tiny tail, try to merge with previous segment
        if len(chunk) < MIN_SEGMENT_MS:
            if segments:
                segments[-1] = segments[-1] + chunk
            # else discard — too short to be useful
            break

        segments.append(chunk)
        cursor = chunk_end

    return segments


def export_segment(segment: AudioSegment, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    segment.export(str(out_path), format="wav")


# ── main pipeline ─────────────────────────────────────────────────────────────

def preprocess(user_id: str, audio_dir: Path, output_base: Path) -> None:
    out_dir = output_base / "users" / user_id / "slices"
    out_dir.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(
        p for p in audio_dir.iterdir()
        if p.suffix.lower() in SUPPORTED_EXTS
    )

    if not audio_files:
        log.error("No supported audio files found in %s", audio_dir)
        sys.exit(1)

    log.info("Found %d audio file(s) in %s", len(audio_files), audio_dir)

    segment_idx = 0
    total_duration_ms = 0

    for audio_path in audio_files:
        log.info("Processing: %s", audio_path.name)
        try:
            audio = load_audio(audio_path)
        except Exception as exc:
            log.warning("  Skipping %s — failed to load: %s", audio_path.name, exc)
            continue

        audio = strip_silence(audio)
        if len(audio) < MIN_SEGMENT_MS:
            log.warning("  Skipping %s — too short after silence removal (%d ms)",
                        audio_path.name, len(audio))
            continue

        segments = split_into_segments(audio)

        kept = 0
        for seg in segments:
            if len(seg) < MIN_SEGMENT_MS:
                continue  # discard segments shorter than 2 s
            if len(seg) > MAX_SEGMENT_MS:
                # Hard-trim oversized tail segments
                seg = seg[:MAX_SEGMENT_MS]

            out_path = out_dir / f"{segment_idx:04d}.wav"
            export_segment(seg, out_path)
            total_duration_ms += len(seg)
            segment_idx += 1
            kept += 1

        log.info("  → %d segment(s) saved", kept)

    # ── summary ──────────────────────────────────────────────────────────────
    total_sec = total_duration_ms / 1000
    total_min = total_sec / 60
    log.info("─" * 50)
    log.info("Output directory : %s", out_dir)
    log.info("Total segments   : %d", segment_idx)
    log.info("Total duration   : %.1f s (%.1f min)", total_sec, total_min)

    if segment_idx < RECOMMENDED_MIN_SEGMENTS:
        log.warning(
            "⚠  Only %d segments produced (recommended ≥ %d). "
            "Consider adding more recordings for better voice quality.",
            segment_idx, RECOMMENDED_MIN_SEGMENTS,
        )
    elif total_min < 5:
        log.warning(
            "⚠  Total duration %.1f min is below the recommended 5 min. "
            "More data will improve training quality.",
            total_min,
        )
    else:
        log.info("✅ Preprocessing complete — ready for training.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess raw user recordings for RVC v2 SVC training."
    )
    parser.add_argument(
        "--user-id", required=True,
        help="Unique identifier for the user (e.g. 'alice' or 'user_001')",
    )
    parser.add_argument(
        "--audio-dir", required=True, type=Path,
        help="Directory containing raw audio files (mp3/wav/m4a)",
    )
    parser.add_argument(
        "--data-dir", default="data", type=Path,
        help="Base data directory (default: data/)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if not args.audio_dir.is_dir():
        log.error("--audio-dir '%s' does not exist or is not a directory.", args.audio_dir)
        sys.exit(1)

    preprocess(
        user_id=args.user_id,
        audio_dir=args.audio_dir,
        output_base=args.data_dir,
    )
