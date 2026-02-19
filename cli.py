#!/usr/bin/env python3
"""
cli.py — Command-line interface for the free-svc singing voice conversion pipeline.

Sub-commands
------------
    svc train   — Preprocess audio and train a user voice model
    svc cover   — Separate, convert, and mix a song into a cover

Quick start
-----------
    # 1. Train a voice model from raw recordings
    python cli.py train --user-id alice --audio-dir raw/alice

    # 2. Generate a cover using the trained model
    python cli.py cover --user-id alice --song songs/my_song.mp3

    # 3. Advanced: adjust pitch and output path
    python cli.py cover --user-id alice --song songs/my_song.mp3 \\
        --key -3 --out data/output/my_cover.mp3
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# ── logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── project root ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent

# ── defaults (mirrors svc module defaults) ────────────────────────────────────
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_SEPARATED_DIR = PROJECT_ROOT / "data" / "separated"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "output"

# train defaults
DEFAULT_EPOCHS = 200
DEFAULT_BATCH_SIZE = 8
DEFAULT_SAVE_EVERY = 25
DEFAULT_F0_METHOD_TRAIN = "rmvpe"
DEFAULT_EMBEDDER = "contentvec"
DEFAULT_GPU = "0"
DEFAULT_CPU_CORES = max(1, os.cpu_count() // 2)
DEFAULT_SAMPLE_RATE = 40_000

# cover defaults
DEFAULT_PITCH = 0
DEFAULT_F0_METHOD_INFER = "rmvpe"
DEFAULT_INDEX_RATE = 0.75
DEFAULT_PROTECT = 0.5
DEFAULT_DEMUCS_MODEL = "htdemucs_ft"
DEFAULT_DEVICE = "mps"
DEFAULT_VOCAL_GAIN = 0.0
DEFAULT_INST_GAIN = 0.0
DEFAULT_BITRATE = "320k"


# ── sub-command: train ────────────────────────────────────────────────────────

def cmd_train(args: argparse.Namespace) -> None:
    """
    Full training pipeline:
        preprocess (raw audio → slices) → extract → train → index
    """
    from svc.preprocess import preprocess  # noqa: PLC0415
    from svc.train import train            # noqa: PLC0415

    log.info("═" * 60)
    log.info("  SVC TRAIN  |  user: %s", args.user_id)
    log.info("═" * 60)

    # Step 1: preprocess raw recordings into slices
    if not args.skip_preprocess:
        log.info("── Step 1/2: Preprocessing raw audio ──")
        preprocess(
            user_id=args.user_id,
            audio_dir=args.audio_dir,
            data_dir=args.data_dir,
        )
    else:
        log.info("⏭  Skipping preprocessing (--skip-preprocess)")

    # Step 2: train RVC v2 model
    log.info("── Step 2/2: Training RVC v2 model ──")
    model_pth, model_index = train(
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
        skip_preprocess=True,   # already done above
        skip_extract=args.skip_extract,
        skip_train=args.skip_train,
        skip_index=args.skip_index,
    )

    log.info("═" * 60)
    log.info("✅ Training complete!")
    log.info("   Model : %s", model_pth)
    log.info("   Index : %s", model_index)
    log.info("")
    log.info("Next step → python cli.py cover --user-id %s --song <path>", args.user_id)


# ── sub-command: cover ────────────────────────────────────────────────────────

def cmd_cover(args: argparse.Namespace) -> None:
    """
    Full cover pipeline:
        separate (song → vocal + inst) → infer (vocal → user_vocal) → mix → mp3
    """
    from svc.separate import separate  # noqa: PLC0415
    from svc.infer import infer        # noqa: PLC0415
    from svc.mix import mix            # noqa: PLC0415

    log.info("═" * 60)
    log.info("  SVC COVER  |  user: %s  |  song: %s", args.user_id, args.song.name)
    log.info("═" * 60)

    # Resolve model paths
    model_pth = args.models_dir / args.user_id / "model.pth"
    model_index = args.models_dir / args.user_id / "model.index"

    for label, p in [("model.pth", model_pth), ("model.index", model_index)]:
        if not p.exists():
            log.error(
                "%s not found: %s\n"
                "Run 'python cli.py train --user-id %s' first.",
                label, p, args.user_id,
            )
            sys.exit(1)

    # Determine output directory for separated stems
    song_stem = args.song.stem
    sep_dir = args.separated_dir / song_stem

    # Determine final output path
    if args.out:
        out_path = args.out
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        key_suffix = f"_key{args.key:+d}" if args.key != 0 else ""
        out_path = args.output_dir / f"{song_stem}_{args.user_id}{key_suffix}.mp3"

    # Step 1: separate vocals and instrumental
    log.info("── Step 1/3: Separating vocals and instrumental ──")
    vocal_path, inst_path = separate(
        song_path=args.song,
        out_dir=sep_dir,
        model=args.demucs_model,
        device=args.device,
    )

    # Step 2: RVC v2 voice conversion
    log.info("── Step 2/3: RVC v2 voice conversion ──")
    user_vocal_path = sep_dir / "user_vocal.wav"
    infer(
        vocal_path=vocal_path,
        model_path=model_pth,
        index_path=model_index,
        out_path=user_vocal_path,
        pitch=args.key,
        f0_method=args.f0_method,
        index_rate=args.index_rate,
        protect=args.protect,
        split_audio=args.split_audio,
    )

    # Step 3: mix and export
    log.info("── Step 3/3: Mixing and exporting ──")
    mix(
        vocal_path=user_vocal_path,
        inst_path=inst_path,
        out_path=out_path,
        vocal_gain_db=args.vocal_gain,
        inst_gain_db=args.inst_gain,
        bitrate=args.bitrate,
    )

    log.info("═" * 60)
    log.info("✅ Cover complete!")
    log.info("   Output : %s", out_path)
    log.info("🎵 Enjoy your cover!")


# ── argument parser ───────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="svc",
        description="free-svc: Singing Voice Conversion CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python cli.py train --user-id alice --audio-dir raw/alice\n"
            "  python cli.py cover --user-id alice --song songs/my_song.mp3\n"
            "  python cli.py cover --user-id alice --song songs/my_song.mp3 --key -3\n"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    subparsers.required = True

    # ── train ─────────────────────────────────────────────────────────────────
    train_p = subparsers.add_parser(
        "train",
        help="Preprocess audio and train a user voice model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    train_p.add_argument(
        "--user-id", required=True,
        help="Unique identifier for the user (e.g. 'alice')",
    )
    train_p.add_argument(
        "--audio-dir", required=True, type=Path,
        help="Directory containing raw audio files (mp3/wav/m4a/flac/ogg)",
    )
    train_p.add_argument(
        "--data-dir", default=DEFAULT_DATA_DIR, type=Path,
        help=f"Base data directory (default: {DEFAULT_DATA_DIR})",
    )
    train_p.add_argument(
        "--models-dir", default=DEFAULT_MODELS_DIR, type=Path,
        help=f"Output directory for trained models (default: {DEFAULT_MODELS_DIR})",
    )
    train_p.add_argument(
        "--epochs", default=DEFAULT_EPOCHS, type=int,
        help=f"Total training epochs (default: {DEFAULT_EPOCHS})",
    )
    train_p.add_argument(
        "--batch-size", default=DEFAULT_BATCH_SIZE, type=int,
        help=f"Batch size (default: {DEFAULT_BATCH_SIZE}; reduce if OOM)",
    )
    train_p.add_argument(
        "--save-every", default=DEFAULT_SAVE_EVERY, type=int,
        help=f"Save checkpoint every N epochs (default: {DEFAULT_SAVE_EVERY})",
    )
    train_p.add_argument(
        "--f0-method", default=DEFAULT_F0_METHOD_TRAIN,
        choices=["rmvpe", "crepe", "crepe-tiny", "fcpe"],
        help=f"F0 extraction method (default: {DEFAULT_F0_METHOD_TRAIN})",
    )
    train_p.add_argument(
        "--embedder", default=DEFAULT_EMBEDDER,
        choices=["contentvec", "spin", "spin-v2"],
        help=f"Embedder model (default: {DEFAULT_EMBEDDER})",
    )
    train_p.add_argument(
        "--gpu", default=DEFAULT_GPU,
        help=f'GPU index, e.g. "0" or "0-1"; use "-" for CPU (default: {DEFAULT_GPU})',
    )
    train_p.add_argument(
        "--cpu-cores", default=DEFAULT_CPU_CORES, type=int,
        help=f"CPU cores for preprocessing/extraction (default: {DEFAULT_CPU_CORES})",
    )
    train_p.add_argument(
        "--sample-rate", default=DEFAULT_SAMPLE_RATE, type=int,
        choices=[32000, 40000, 48000],
        help=f"Sample rate matching the pretrained model (default: {DEFAULT_SAMPLE_RATE})",
    )
    # Skip flags for resuming a partially completed run
    train_p.add_argument("--skip-preprocess", action="store_true",
                         help="Skip audio preprocessing (slices already exist)")
    train_p.add_argument("--skip-extract", action="store_true",
                         help="Skip feature/F0 extraction")
    train_p.add_argument("--skip-train", action="store_true",
                         help="Skip model training")
    train_p.add_argument("--skip-index", action="store_true",
                         help="Skip FAISS index building")
    train_p.set_defaults(func=cmd_train)

    # ── cover ─────────────────────────────────────────────────────────────────
    cover_p = subparsers.add_parser(
        "cover",
        help="Separate, convert, and mix a song into a cover",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cover_p.add_argument(
        "--user-id", required=True,
        help="User identifier (must have a trained model in models/<user-id>/)",
    )
    cover_p.add_argument(
        "--song", required=True, type=Path,
        help="Path to the input song file (mp3/wav/flac/m4a/ogg)",
    )
    cover_p.add_argument(
        "--models-dir", default=DEFAULT_MODELS_DIR, type=Path,
        help=f"Directory containing trained models (default: {DEFAULT_MODELS_DIR})",
    )
    cover_p.add_argument(
        "--separated-dir", default=DEFAULT_SEPARATED_DIR, type=Path,
        help=f"Directory for separated stems (default: {DEFAULT_SEPARATED_DIR})",
    )
    cover_p.add_argument(
        "--output-dir", default=DEFAULT_OUTPUT_DIR, type=Path,
        help=f"Directory for final output MP3 (default: {DEFAULT_OUTPUT_DIR})",
    )
    cover_p.add_argument(
        "--out", default=None, type=Path,
        help="Explicit output path for the final MP3 (overrides --output-dir)",
    )
    cover_p.add_argument(
        "--key", default=DEFAULT_PITCH, type=int,
        metavar="SEMITONES",
        help=f"Pitch shift in semitones (default: {DEFAULT_PITCH}; "
             "use +12/-12 for one octave up/down)",
    )
    cover_p.add_argument(
        "--f0-method", default=DEFAULT_F0_METHOD_INFER,
        choices=["rmvpe", "crepe", "crepe-tiny", "fcpe", "harvest", "dio"],
        help=f"F0 extraction method for inference (default: {DEFAULT_F0_METHOD_INFER})",
    )
    cover_p.add_argument(
        "--index-rate", default=DEFAULT_INDEX_RATE, type=float,
        metavar="RATE",
        help=f"FAISS index retrieval rate 0.0–1.0 (default: {DEFAULT_INDEX_RATE})",
    )
    cover_p.add_argument(
        "--protect", default=DEFAULT_PROTECT, type=float,
        metavar="RATE",
        help=f"Protect voiceless consonants 0.0–0.5 (default: {DEFAULT_PROTECT})",
    )
    cover_p.add_argument(
        "--split-audio", action="store_true",
        help="Split long audio into chunks before inference (saves memory)",
    )
    cover_p.add_argument(
        "--demucs-model", default=DEFAULT_DEMUCS_MODEL,
        choices=["htdemucs", "htdemucs_ft", "htdemucs_6s", "mdx_extra"],
        help=f"Demucs model for separation (default: {DEFAULT_DEMUCS_MODEL})",
    )
    cover_p.add_argument(
        "--device", default=DEFAULT_DEVICE,
        choices=["mps", "cuda", "cpu"],
        help=f'Compute device for Demucs (default: {DEFAULT_DEVICE})',
    )
    cover_p.add_argument(
        "--vocal-gain", default=DEFAULT_VOCAL_GAIN, type=float,
        metavar="DB",
        help=f"Additional dB gain on vocal after normalization (default: {DEFAULT_VOCAL_GAIN:+.1f})",
    )
    cover_p.add_argument(
        "--inst-gain", default=DEFAULT_INST_GAIN, type=float,
        metavar="DB",
        help=f"Additional dB gain on instrumental after normalization (default: {DEFAULT_INST_GAIN:+.1f})",
    )
    cover_p.add_argument(
        "--bitrate", default=DEFAULT_BITRATE,
        choices=["128k", "192k", "256k", "320k"],
        help=f"MP3 export bitrate (default: {DEFAULT_BITRATE})",
    )
    cover_p.set_defaults(func=cmd_cover)

    return parser


# ── entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
