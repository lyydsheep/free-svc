"""
svc.preprocess — User audio preprocessing for RVC v2 SVC training.

Converts raw recordings (mp3/wav/m4a/flac/ogg) into mono 40 kHz WAV
segments suitable for Applio's training pipeline.

Typical usage
-------------
    from svc.preprocess import preprocess
    from pathlib import Path

    preprocess(
        user_id="alice",
        audio_dir=Path("raw_recordings/alice"),
        data_dir=Path("data"),
    )
"""

import logging
import sys
from pathlib import Path

from pydub import AudioSegment
from pydub.silence import detect_nonsilent

# ── constants ─────────────────────────────────────────────────────────────────
TARGET_SR: int = 40_000           # Hz required by RVC v2 40k model
MIN_SEGMENT_MS: int = 2_000       # discard segments shorter than 2 s
MAX_SEGMENT_MS: int = 10_000      # hard upper bound per segment
PREFERRED_SEGMENT_MS: int = 7_000 # preferred split length
SILENCE_THRESH_DB: int = -40      # dBFS threshold for silence detection
MIN_SILENCE_MS: int = 300         # minimum silence duration to split on
RECOMMENDED_MIN_SEGMENTS: int = 30

SUPPORTED_EXTS: frozenset[str] = frozenset({".mp3", ".wav", ".m4a", ".flac", ".ogg"})

log = logging.getLogger(__name__)


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_audio(path: Path) -> AudioSegment:
    """Load any supported audio file and convert to mono 40 kHz."""
    audio = AudioSegment.from_file(str(path))
    return audio.set_channels(1).set_frame_rate(TARGET_SR)


def _strip_silence(audio: AudioSegment) -> AudioSegment:
    """Remove leading and trailing silence."""
    ranges = detect_nonsilent(
        audio,
        min_silence_len=MIN_SILENCE_MS,
        silence_thresh=SILENCE_THRESH_DB,
    )
    if not ranges:
        return audio  # all silence — return as-is, will be discarded later
    return audio[ranges[0][0]:ranges[-1][1]]


def _split_into_segments(audio: AudioSegment) -> list[AudioSegment]:
    """
    Split audio into segments of PREFERRED_SEGMENT_MS length.
    Short tail segments are merged into the previous one.
    """
    segments: list[AudioSegment] = []
    total_ms = len(audio)
    cursor = 0

    while cursor < total_ms:
        chunk_end = min(cursor + PREFERRED_SEGMENT_MS, total_ms)
        chunk = audio[cursor:chunk_end]

        if len(chunk) < MIN_SEGMENT_MS:
            if segments:
                segments[-1] = segments[-1] + chunk
            break

        segments.append(chunk)
        cursor = chunk_end

    return segments


# ── public API ────────────────────────────────────────────────────────────────

def preprocess(
    user_id: str,
    audio_dir: Path,
    data_dir: Path = Path("data"),
) -> Path:
    """
    Preprocess raw user recordings into training-ready WAV slices.

    Args:
        user_id:   Unique identifier for the user (e.g. "alice").
        audio_dir: Directory containing raw audio files (mp3/wav/m4a/flac/ogg).
        data_dir:  Base data directory; slices are written to
                   ``<data_dir>/users/<user_id>/slices/``.

    Returns:
        Path to the output slices directory.

    Raises:
        SystemExit: If no supported audio files are found.
    """
    out_dir = data_dir / "users" / user_id / "slices"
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
            audio = _load_audio(audio_path)
        except Exception as exc:
            log.warning("  Skipping %s — failed to load: %s", audio_path.name, exc)
            continue

        audio = _strip_silence(audio)
        if len(audio) < MIN_SEGMENT_MS:
            log.warning(
                "  Skipping %s — too short after silence removal (%d ms)",
                audio_path.name, len(audio),
            )
            continue

        kept = 0
        for seg in _split_into_segments(audio):
            if len(seg) < MIN_SEGMENT_MS:
                continue
            if len(seg) > MAX_SEGMENT_MS:
                seg = seg[:MAX_SEGMENT_MS]

            out_path = out_dir / f"{segment_idx:04d}.wav"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            seg.export(str(out_path), format="wav")
            total_duration_ms += len(seg)
            segment_idx += 1
            kept += 1

        log.info("  → %d segment(s) saved", kept)

    total_sec = total_duration_ms / 1000
    total_min = total_sec / 60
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
            "⚠  Total duration %.1f min is below the recommended 5 min.",
            total_min,
        )
    else:
        log.info("✅ Preprocessing complete — ready for training.")

    return out_dir
