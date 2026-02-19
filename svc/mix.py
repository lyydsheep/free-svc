"""
svc.mix — Mix voice-converted vocals with instrumental to produce the final cover.

Typical usage
-------------
    from svc.mix import mix
    from pathlib import Path

    out = mix(
        vocal_path=Path("data/separated/my_song/user_vocal.wav"),
        inst_path=Path("data/separated/my_song/inst.wav"),
        out_path=Path("data/output/my_cover.mp3"),
    )
"""

import logging
import sys
from pathlib import Path

from pydub import AudioSegment

log = logging.getLogger(__name__)

# ── defaults ──────────────────────────────────────────────────────────────────
DEFAULT_BITRATE: str = "320k"
DEFAULT_VOCAL_GAIN: float = 0.0
DEFAULT_INST_GAIN: float = 0.0
TARGET_RMS_DBFS: float = -20.0
MAX_DURATION_GAP_MS: int = 500


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_audio(path: Path) -> AudioSegment:
    """Load an audio file into a pydub AudioSegment."""
    log.info("  loading  : %s", path)
    seg = AudioSegment.from_file(str(path))
    log.info("    duration : %.2f s  |  channels : %d  |  sample_rate : %d Hz",
             len(seg) / 1000, seg.channels, seg.frame_rate)
    return seg


def _normalize_to_target(seg: AudioSegment, target_dbfs: float) -> AudioSegment:
    """Apply gain so that the segment's RMS level equals target_dbfs."""
    current = seg.dBFS
    if current == float("-inf"):
        log.warning("    track is silent — skipping normalization")
        return seg
    gain_db = target_dbfs - current
    log.info("    RMS %.1f dBFS  →  applying %+.1f dB gain", current, gain_db)
    return seg.apply_gain(gain_db)


def _ensure_stereo(seg: AudioSegment) -> AudioSegment:
    """Convert mono to stereo by duplicating the channel."""
    return seg.set_channels(2) if seg.channels == 1 else seg


def _align_duration(
    vocal: AudioSegment,
    inst: AudioSegment,
) -> tuple[AudioSegment, AudioSegment]:
    """Pad the shorter track with silence to match the longer one."""
    v_ms, i_ms = len(vocal), len(inst)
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

    if v_ms < i_ms:
        vocal = vocal + AudioSegment.silent(
            duration=i_ms - v_ms, frame_rate=vocal.frame_rate
        )
    else:
        inst = inst + AudioSegment.silent(
            duration=v_ms - i_ms, frame_rate=inst.frame_rate
        )

    return vocal, inst


# ── public API ────────────────────────────────────────────────────────────────

def mix(
    vocal_path: Path,
    inst_path: Path,
    out_path: Path,
    vocal_gain_db: float = DEFAULT_VOCAL_GAIN,
    inst_gain_db: float = DEFAULT_INST_GAIN,
    target_rms_dbfs: float = TARGET_RMS_DBFS,
    bitrate: str = DEFAULT_BITRATE,
) -> Path:
    """
    Mix voice-converted vocals with instrumental and export as MP3.

    Args:
        vocal_path:      Path to the converted vocal WAV (output of infer).
        inst_path:       Path to the instrumental WAV (output of separate).
        out_path:        Destination path for the final MP3.
        vocal_gain_db:   Additional dB gain on vocal after RMS normalization.
        inst_gain_db:    Additional dB gain on instrumental after normalization.
        target_rms_dbfs: Target RMS loudness (dBFS) for both tracks before mixing.
        bitrate:         MP3 export bitrate (e.g. ``"320k"``).

    Returns:
        Path to the output MP3 file.

    Raises:
        SystemExit: If any input file is missing or export fails.
    """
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

    log.info("[1/5] Loading audio tracks …")
    vocal = _load_audio(vocal_path)
    inst = _load_audio(inst_path)

    log.info("[2/5] RMS normalization (target: %.1f dBFS) …", target_rms_dbfs)
    log.info("  vocal:")
    vocal = _normalize_to_target(vocal, target_rms_dbfs)
    log.info("  inst:")
    inst = _normalize_to_target(inst, target_rms_dbfs)

    if vocal_gain_db != 0.0:
        log.info("  applying vocal gain: %+.1f dB", vocal_gain_db)
        vocal = vocal.apply_gain(vocal_gain_db)
    if inst_gain_db != 0.0:
        log.info("  applying inst gain: %+.1f dB", inst_gain_db)
        inst = inst.apply_gain(inst_gain_db)

    log.info("[3/5] Duration alignment …")
    vocal, inst = _align_duration(vocal, inst)

    log.info("[4/5] Merging to stereo …")
    vocal = _ensure_stereo(vocal)
    inst = _ensure_stereo(inst)
    mixed = inst.overlay(vocal)
    log.info("  mixed duration: %.2f s", len(mixed) / 1000)

    log.info("[5/5] Exporting MP3 (%s) …", bitrate)
    mixed.export(str(out_path), format="mp3", bitrate=bitrate)

    if not out_path.exists():
        log.error("Export finished but output file not found: %s", out_path)
        sys.exit(1)

    size_mb = out_path.stat().st_size / 1024 / 1024
    log.info("✅ Mix complete")
    log.info("   output   : %s  (%.1f MB)", out_path, size_mb)
    log.info("   duration : %.2f s", len(mixed) / 1000)
    log.info("🎵 Your cover is ready — enjoy!")

    return out_path
