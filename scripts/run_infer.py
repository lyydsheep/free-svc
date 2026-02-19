"""
Run voice conversion on 贝加尔湖畔 vocal track.
Usage: PYTORCH_ENABLE_MPS_FALLBACK=1 python scripts/run_infer.py
"""
import sys, os

APPLIO_DIR = '/Users/faiz/workspace/projects/demo/free-svc/vendor/Applio'
os.chdir(APPLIO_DIR)
sys.path.insert(0, APPLIO_DIR)

BASE_DIR = '/Users/faiz/workspace/projects/demo/free-svc'

VOCAL_INPUT  = f'{BASE_DIR}/data/separated/贝加尔湖畔/vocal.wav'
VOCAL_OUTPUT = f'{BASE_DIR}/data/output/贝加尔湖畔_converted.wav'
MODEL_PATH   = f'{BASE_DIR}/models/user/user_300e_4800s.pth'
INDEX_PATH   = ''   # leave empty if no .index file

os.makedirs(os.path.dirname(VOCAL_OUTPUT), exist_ok=True)

from rvc.infer.infer import VoiceConverter

print('=== Voice Conversion Start ===', flush=True)
print(f'  Input : {VOCAL_INPUT}', flush=True)
print(f'  Output: {VOCAL_OUTPUT}', flush=True)
print(f'  Model : {MODEL_PATH}', flush=True)

vc = VoiceConverter()
vc.convert_audio(
    audio_input_path=VOCAL_INPUT,
    audio_output_path=VOCAL_OUTPUT,
    model_path=MODEL_PATH,
    index_path=INDEX_PATH,
    pitch=0,
    f0_method='rmvpe',
    index_rate=0.0,
    volume_envelope=1.0,
    protect=0.5,
    hop_length=128,
    split_audio=True,       # split long audio to avoid OOM
    f0_autotune=False,
    embedder_model='contentvec',
    clean_audio=False,
    export_format='WAV',
    sid=0,
)

print('=== Done! ===', flush=True)
print(f'Output saved to: {VOCAL_OUTPUT}', flush=True)
