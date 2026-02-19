#!/usr/bin/env python3
"""
scripts/infer.py — RVC v2 voice conversion inference for SVC.

Usage:
    python scripts/infer.py \\
        --vocal  data/separated/<song>/vocal.wav \\
        --model  models/<user_id>/model.pth \\
        --index  models/<user_id>/model.index \\
        --out    data/separated/<song>/user_vocal.wav \\
        [--key 0] [--f0-method rmvpe] [--index-rate 0.75]

Input:
    vocal.wav   — separated lead vocals (output of separate.py)
    model.pth   — trained RVC v2 model weights
    model.index — FAISS index file (built during training)

Output:
    user_vocal.wav — vocals converted to the target user's voice

Calls Applio's VoiceConverter.convert_audio() under the hood.
"""

import argparse
import logging
import sys
from pathlib import Path

# ── project / vendor paths ────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
APPLIO_ROOT = PROJECT_ROOT / "vendor" / "Applio"

# Applio must be on sys.path so its internal imports resolve correctly
if str(APPLIO_ROOT) not in sys.path:
    sys.path.insert(0, str(APPLIO_ROOT))

# ── defaults ──────────────────────────────────────────────────────────────────
DEFAULT_F0_METHOD = "rmvpe"
DEFAULT_INDEX_RATE = 0.75
DEFAULT_PITCH = 0           # semitones; 0 = no pitch shift
DEFAULT_VOLUME_ENVELOPE = 1.0
DEFAULT_PROTECT = 0.5
DEFAULT_HOP_LENGTH = 128

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── core inference ────────────────────────────────────────────────────────────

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
) -> None:
    """
    Run RVC v2 voice conversion on a vocal track.

    Args:
        vocal_path:      Path to the input vocal WAV (output of separate.py).
        model_path:      Path to the .pth model weights.
        index_path:      Path to the .index FAISS file.
        out_path:        Destination path for the converted vocal WAV.
        pitch:           Pitch shift in semitones (0 = no shift).
        f0_method:       F0 extraction method ("rmvpe" recommended).
        index_rate:      FAISS index retrieval rate (0.0–1.0).
        volume_envelope: RMS mix rate between original and converted audio.
        protect:         Protect voiceless consonants (0.0–0.5).
        hop_length:      Hop length for audio processing.
        split_audio:     Split long audio into chunks before inference
                         (reduces memory usage, may affect quality slightly).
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

    # ── import Applio's VoiceConverter ────────────────────────────────────────
    try:
        from rvc.infer.infer import VoiceConverter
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
    log.info("─" * 60)
    log.info("✅ Inference complete")
    log.info("   output : %s  (%.1f MB)", out_path, size_mb)
    log.info("")
    log.info("Next step → scripts/mix.py --vocal %s --inst <inst.wav>", out_path)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RVC v2 voice conversion: convert vocal.wav to a target user's voice."
    )
    parser.add_argument(
        "--vocal", required=True, type=Path,
        help="Path to the input vocal WAV (output of separate.py)",
    )
    parser.add_argument(
        "--model", required=True, type=Path,
        help="Path to the trained RVC v2 model weights (.pth)",
    )
    parser.add_argument(
        "--index", required=True, type=Path,
        help="Path to the FAISS index file (.index)",
    )
    parser.add_argument(
        "--out", required=True, type=Path,
        help="Output path for the converted vocal WAV (e.g. data/separated/<song>/user_vocal.wav)",
    )
    parser.add_argument(
        "--key", default=DEFAULT_PITCH, type=int,
        metavar="SEMITONES",
        help=f"Pitch shift in semitones (default: {DEFAULT_PITCH}, 0 = no shift; "
             "use +12/-12 for one octave up/down)",
    )
    parser.add_argument(
        "--f0-method", default=DEFAULT_F0_METHOD,
        choices=["rmvpe", "crepe", "crepe-tiny", "fcpe", "harvest", "dio"],
        help=f"F0 extraction method (default: {DEFAULT_F0_METHOD})",
    )
    parser.add_argument(
        "--index-rate", default=DEFAULT_INDEX_RATE, type=float,
        metavar="RATE",
        help=f"FAISS index retrieval rate 0.0–1.0 (default: {DEFAULT_INDEX_RATE}; "
             "higher = more similar to training data timbre)",
    )
    parser.add_argument(
        "--volume-envelope", default=DEFAULT_VOLUME_ENVELOPE, type=float,
        metavar="RATE",
        help=f"RMS mix rate 0.0–1.0 (default: {DEFAULT_VOLUME_ENVELOPE}; "
             "1.0 = use converted audio's own volume envelope)",
    )
    parser.add_argument(
        "--protect", default=DEFAULT_PROTECT, type=float,
        metavar="RATE",
        help=f"Protect voiceless consonants 0.0–0.5 (default: {DEFAULT_PROTECT}; "
             "0.5 = maximum protection)",
    )
    parser.add_argument(
        "--split-audio", action="store_true",
        help="Split long audio into chunks before inference (saves memory, "
             "recommended for tracks > 3 minutes)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    infer(
        vocal_path=args.vocal,
        model_path=args.model,
        index_path=args.index,
        out_path=args.out,
        pitch=args.key,
        f0_method=args.f0_method,
        index_rate=args.index_rate,
        volume_envelope=args.volume_envelope,
        protect=args.protect,
        split_audio=args.split_audio,
    )
