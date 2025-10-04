import os
from pathlib import Path
from ..utils import save_spectrogram
import numpy as np, librosa

def audio_basic_features(wav_path):
    y, sr = librosa.load(wav_path, sr=16000)
    energy = float(np.mean(np.abs(y)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    return {'energy': energy, 'zcr': zcr}

def detect_audio(audio_path, out_dir="outputs"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    # if input not WAV, convert to wav with ffmpeg
    base = os.path.basename(audio_path)
    wav_path = os.path.join(out_dir, base + ".wav")
    if not audio_path.lower().endswith('.wav'):
        os.system(f'ffmpeg -y -i "{audio_path}" -ar 16000 -ac 1 "{wav_path}" 2>/dev/null')
    else:
        wav_path = audio_path
    feats = audio_basic_features(wav_path)
    # heuristic: unnatural low energy or unnatural spectral shape -> suspicious
    score = 1.0 - min(1.0, feats['zcr']*50)  # arbitrary mapping
    spec_img = os.path.join(out_dir, base + "_spec.png")
    try:
        save_spectrogram(wav_path, spec_img)
    except Exception:
        spec_img = None
    return {'type':'audio', 'score':float(score), 'features':feats, 'spec_plot': spec_img}

