# import os
# from pathlib import Path
# from ..utils import save_plot_rppg, save_spectrogram
# from ..common import sha256_file
# import cv2, numpy as np
# from scipy.signal import butter, filtfilt, welch

# def sample_frames_center(video_path, out_dir, fps=4, max_frames=120, size=224):
#     Path(out_dir).mkdir(parents=True, exist_ok=True)
#     cap = cv2.VideoCapture(video_path)
#     total_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
#     step = max(1,int(total_fps//fps))
#     i=0; saved=0
#     while True:
#         ret, frame = cap.read()
#         if not ret: break
#         if i % step == 0:
#             h,w = frame.shape[:2]
#             side = min(h,w)
#             cy, cx = h//2, w//2
#             y1 = max(0, cy-side//2); x1 = max(0, cx-side//2)
#             crop = frame[y1:y1+side, x1:x1+side]
#             crop = cv2.resize(crop, (size,size))
#             cv2.imwrite(os.path.join(out_dir, f"frame_{saved:05d}.jpg"), crop)
#             saved+=1
#             if saved>=max_frames: break
#         i+=1
#     cap.release()
#     return saved

# def extract_mean_green(frames_dir):
#     files = sorted([f for f in os.listdir(frames_dir) if f.endswith('.jpg')])
#     vals=[]
#     for f in files:
#         im = cv2.imread(os.path.join(frames_dir,f))
#         if im is None: continue
#         vals.append(float(im[:,:,1].mean()))
#     return np.array(vals)

# def bandpass_filter(x, fs=4.0, low=0.7, high=3.5, order=3):
#     if len(x) < 4: return x
#     ny = 0.5*fs
#     lowc, highc = low/ny, high/ny
#     b,a = butter(order, [lowc, highc], btype='band')
#     return filtfilt(b,a,x)

# def rppg_authenticity(greens, fs=4.0):
#     if len(greens) < 8: return {'score':0.0,'peak_freq':None}
#     f,P = welch(greens, fs=fs, nperseg=min(256,len(greens)))
#     idx = np.argmax(P)
#     peak = float(f[idx])
#     score = 1.0 if 0.7 <= peak <= 3.5 else max(0.0, 1 - abs(peak-1.5)/3.0)
#     return {'score':score,'peak_freq':peak}

# def detect_video(video_path, out_dir="outputs"):
#     Path(out_dir).mkdir(parents=True, exist_ok=True)
#     # create temp frames dir
#     frames_dir = os.path.join(out_dir, "tmp_frames_"+os.path.basename(video_path))
#     os.makedirs(frames_dir, exist_ok=True)
#     sample_frames_center(video_path, frames_dir, fps=4, max_frames=120, size=224)
#     greens = extract_mean_green(frames_dir)
#     filtered = bandpass_filter(greens, fs=4.0, low=0.7, high=3.5)
#     rppg = rppg_authenticity(greens, fs=4.0)
#     # image heuristic: average sharpness of sampled frames
#     import cv2, numpy as np
#     laps=[]
#     for f in sorted(os.listdir(frames_dir))[:8]:
#         im = cv2.imread(os.path.join(frames_dir,f), cv2.IMREAD_GRAYSCALE)
#         if im is None: continue
#         laps.append(float(cv2.Laplacian(im, cv2.CV_64F).var()))
#     avg_lap = float(np.mean(laps)) if laps else 0.0
#     img_score = (avg_lap -50)/(200-50); img_score = max(0.0,min(1.0,img_score))
#     # audio spectrogram
#     wav_out = os.path.join(out_dir, os.path.basename(video_path)+'.wav')
#     # use ffmpeg to extract audio
#     os.system(f'ffmpeg -y -i "{video_path}" -ar 16000 -ac 1 -vn "{wav_out}" 2>/dev/null')
#     spec_img = os.path.join(out_dir, os.path.basename(video_path)+'_spec.png')
#     try:
#         save_spectrogram(wav_out, spec_img)
#     except Exception:
#         spec_img = None
#     # rppg plot
#     rppg_plot = os.path.join(out_dir, os.path.basename(video_path)+'_rppg.png')
#     try:
#         save_plot_rppg(greens, filtered, rppg_plot)
#     except Exception:
#         rppg_plot = None
#     # fused score heuristic
#     fused = 0.5*img_score + 0.4*rppg['score']
#     out = {
#         'type':'video',
#         'score':float(fused),
#         'img_score':float(img_score),
#         'rppg':rppg,
#         'rppg_plot': rppg_plot,
#         'spec_plot': spec_img,
#         'sample_frame': os.path.join(frames_dir, sorted(os.listdir(frames_dir))[0]) if os.listdir(frames_dir) else None
#     }
#     return out
import cv2, os, numpy as np
from pathlib import Path
from ..utils import save_plot

def detect_video(video_path, out_dir="outputs"):
    Path(out_dir).mkdir(exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    frames = []
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        if i%15==0:
            frames.append(frame.mean())
        i+=1
    cap.release()
    arr = np.array(frames)
    score = 1.0 if arr.std()>10 else 0.2
    plot_path = os.path.join(out_dir, os.path.basename(video_path)+"_graph.png")
    save_plot(arr, plot_path, "Video Signal Variation")
    return {"type":"video","score":float(score),"plot":plot_path,"explanation":"Frame intensity variation analysis"}
