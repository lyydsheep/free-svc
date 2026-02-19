"""
svc.infer — RVC v2 voice conversion inference.

Typical usage
-------------
    from svc.infer import infer
    from pathlib import Path

    infer(
        vocal_path=Path("data/separated/my_song/vocal.wav"),
        model_path=Path("models/alice/model.pth"),
        index_path=Path("models/alice/model.index"),
        out_path=Path("data/separated/my_song/user_vocal.wav"),
    )
"""

import logging
import sys
from pathlib import Path

log = logging.getLogger(__name__)

# ── project / vendor paths ────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_APPLIO_ROOT = _PROJECT_ROOT / "vendor" / "Applio"

# ── defaults ──────────────────────────────────────────────────────────────────
DEFAULT_F0_METHOD: str = "rmvpe"
DEFAULT_INDEX_RATE: float = 0.75
DEFAULT_PITCH: int = 0
DEFAULT_VOLUME_ENVELOPE: float = 1.0
DEFAULT_PROTECT: float = 0.5
DEFAULT_HOP_LENGTH: int = 128


# ── public API ────────────────────────────────────────────────────────────────

def infer(
    vocal_path: Path,
    model_path: Path,
    index_path: Path,
    out_path: Path,
    pitch: int = DEFAULT_PITCH,
    f0_method: str = DEFAULT_F0_METHOD,
    index_rate: float = DEFAULT_INDEX_RATE,
    volume_envelope: float = DEFAULT_VOLUME_ENVELOPE,
    protect: float = DEFAULT_PROTECT,
    hop_length: int = DEFAULT_HOP_LENGTH,
    split_audio: bool = False,
    applio_root: Path = _APPLIO_ROOT,
) -> Path:
    """
    Run RVC v2 voice conversion on a vocal track.

    Args:
        vocal_path:      Path to the input vocal WAV (output of separate).
        model_path:      Path to the .pth model weights.
        index_path:      Path to the .index FAISS file.
        out_path:        Destination path for the converted vocal WAV.
        pitch:           Pitch shift in semitones (0 = no shift).
        f0_method:       F0 extraction method (default: ``"rmvpe"``).
        index_rate:      FAISS index retrieval rate 0.0–1.0 (default: 0.75).
        volume_envelope: RMS mix rate between original and converted audio.
        protect:         Protect voiceless consonants 0.0–0.5 (default: 0.5).
        hop_length:      Hop length for audio processing (default: 128).
        split_audio:     Split long audio into chunks before inference
                         (reduces memory usage for tracks > 3 minutes).
        applio_root:     Path to the Applio vendor directory.

    Returns:
        Path to the output converted vocal WAV.

    Raises:
        SystemExit: If any input file is missing or conversion fails.
    """
    # ── validate inputs ───────────────────────────────────────────────────────
    for label, p in [("vocal", vocal_path), ("model", model_path), ("index", index_path)]:
        if not p.exists():
            log.error("%s file not found: %s", label, p)
            sys.exit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    log.info("── RVC v2 Inference ──────────────────────────────────────────")
    log.info("  vocal      : %s", vocal_path)
    log.info("  model      : %s", model_path)
    log.info("  index      : %s", index_path)
    log.info("  output     : %s", out_path)
    log.info("  f0_method  : %s", f0_method)
    log.info("  pitch      : %+d semitones", pitch)
    log.info("  index_rate : %.2f", index_rate)
    log.info("  protect    : %.2f", protect)
    log.info("  split_audio: %s", split_audio)
    log.info("─" * 60)

    # ── ensure Applio is on sys.path ──────────────────────────────────────────
    applio_str = str(applio_root)
    if applio_str not in sys.path:
        sys.path.insert(0, applio_str)

    # ── import Applio's VoiceConverter ────────────────────────────────────────
    try:
        from rvc.infer.infer import VoiceConverter  # noqa: PLC0415
    except ImportError as e:
        log.error(
            "Failed to import Applio's VoiceConverter.\n"
            "Make sure vendor/Applio is present and dependencies are installed.\n"
            "Error: %s",
            e,
        )
        sys.exit(1)

    # ── run conversion ────────────────────────────────────────────────────────
    vc = VoiceConverter()
    vc.convert_audio(
        audio_input_path=str(vocal_path),
        audio_output_path=str(out_path),
        model_path=str(model_path),
        index_path=str(index_path),
        pitch=pitch,
        f0_method=f0_method,
        index_rate=index_rate,
        volume_envelope=volume_envelope,
        protect=protect,
        hop_length=hop_length,
        split_audio=split_audio,
        f0_autotune=False,
        embedder_model="contentvec",
        clean_audio=False,
        export_format="WAV",
        post_process=False,
        resample_sr=0,
        sid=0,
    )

    # ── verify output ─────────────────────────────────────────────────────────
    if not out_path.exists():
        log.error("Conversion finished but output file not found: %s", out_path)
        sys.exit(1)

    size_mb = out_path.stat().st_size / 1024 / 1024
    log.info("✅ Inference complete")
    log.info("   output : %s  (%.1f MB)", out_path, size_mb)

    return out_path
