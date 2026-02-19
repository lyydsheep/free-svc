import sys, os, faulthandler
faulthandler.enable()

APPLIO_DIR = '/Users/faiz/workspace/projects/demo/free-svc/vendor/Applio'
os.chdir(APPLIO_DIR)
sys.path.insert(0, APPLIO_DIR)

import numpy as np
import torch
from rvc.lib.utils import load_audio_infer
from rvc.infer.infer import VoiceConverter

VOCAL_PATH = '/Users/faiz/workspace/projects/demo/free-svc/data/separated/贝加尔湖畔/vocal.wav'
MODEL_PATH = '/Users/faiz/workspace/projects/demo/free-svc/models/user/user_300e_4800s.pth'

print('Loading audio...', flush=True)
audio = load_audio_infer(VOCAL_PATH, 16000)
print(f'  audio shape: {audio.shape}', flush=True)

print('Loading VoiceConverter...', flush=True)
vc = VoiceConverter()
vc.get_vc(MODEL_PATH, 0)
vc.load_hubert('contentvec')
pipeline = vc.vc
device = vc.config.device
print(f'  device: {device}', flush=True)

audio_chunk = audio[:16000 * 5]
audio_pad = np.pad(audio_chunk, (pipeline.t_pad, pipeline.t_pad), mode='reflect')
p_len = audio_pad.shape[0] // pipeline.window

print('Step 1: get_f0...', flush=True)
pitch, pitchf = pipeline.get_f0(audio_pad, p_len, 'rmvpe', 0, False, 1.0, None, None)
print(f'  OK pitch={pitch.shape}', flush=True)

print('Step 2: HuBERT feats...', flush=True)
feats = torch.from_numpy(audio_pad).float()
feats = feats.mean(-1) if feats.dim() == 2 else feats
assert feats.dim() == 1
feats = feats.view(1, -1).to(device)
with torch.no_grad():
    feats_out = vc.hubert_model(feats)["last_hidden_state"]
print(f'  OK feats={feats_out.shape}', flush=True)

print('All steps OK!', flush=True)
