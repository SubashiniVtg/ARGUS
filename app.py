from flask import Flask, request, render_template, jsonify, send_from_directory
from pathlib import Path
import uuid, os
import numpy as np
from werkzeug.utils import secure_filename

# ---- Import project modules ----
from src.chatbot import chat_receive_dynamic, get_chat_history
from src.audio_emotion import analyze_audio_emotion, transcribe_audio
from src.detectors.image_detector import detect_image
from src.registry import append_registry_entry
from src.behavioral import save_sample, save_profile
from src.cross_modal import lip_sync_score, cross_modal_consensus
from src.provenance import check_sidecar_signature, check_blockchain_stub
from src.voice_stress import voice_stress_score
from src.emotion_manipulation import flag_emotion_manipulation
from src.factcheck import check_claims

app = Flask(__name__, static_folder="static", template_folder="templates")

# ---- Directories ----
UPLOAD_DIR = Path("uploads"); UPLOAD_DIR.mkdir(exist_ok=True)
OUT_DIR = Path("outputs"); OUT_DIR.mkdir(exist_ok=True)
MODEL_DIR = Path("models")
if not MODEL_DIR.exists():
    raise FileNotFoundError(f"DNN model files not found in {MODEL_DIR}")


# -------------------------
# BEHAVIORAL ENDPOINTS
# -------------------------
@app.route('/behavior/profile', methods=['POST'])
def behavior_profile():
    payload = request.get_json(force=True)
    pid = payload.get('profile_id', 'guest')
    save_profile(pid, payload.get('user', 'guest'),
                 payload.get('typing_stats', {}),
                 payload.get('mouse_stats', {}))
    return jsonify({'saved': True})

@app.route('/behavior/sample', methods=['POST'])
def behavior_sample():
    payload = request.get_json(force=True)
    pid = payload.get('profile_id', 'guest')
    save_sample(pid,
                payload.get('typing_stats', {}),
                payload.get('mouse_stats', {}))
    return jsonify({'saved': True})

# -------------------------
# CROSS-MODAL ENDPOINTS
# -------------------------
@app.route('/cross/lipsync', methods=['POST'])
def cross_lipsync():
    payload = request.get_json(force=True)
    frames_dir = payload.get('frames_dir')
    wav_path = payload.get('wav_path')
    res = lip_sync_score(frames_dir, wav_path)
    return jsonify(res)

# -------------------------
# PROVENANCE ENDPOINTS
# -------------------------
@app.route('/provenance/check', methods=['POST'])
def provenance_check():
    payload = request.get_json(force=True)
    fpath = payload.get('file_path')
    res = check_sidecar_signature(fpath)
    res2 = check_blockchain_stub(fpath)
    return jsonify({'sidecar': res, 'on_chain': res2})

# -------------------------
# CHAT ENDPOINTS
# -------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat")
def chat_page():
    return render_template("chat.html")

@app.route("/chat/answer", methods=["POST"])
def chat_answer():
    data = request.json or {}
    session_id = data.get("session_id")
    text = data.get("text")
    result = chat_receive_dynamic(session_id=session_id, answer_text=text)
    return jsonify(result)

@app.route("/chat/answer_audio", methods=["POST"])
def chat_answer_audio():
    session_id = request.form.get("session_id")
    f = request.files.get("audio")
    if not f:
        return jsonify({"error": "No audio uploaded"}), 400

    filename = str(uuid.uuid4())[:8] + "_resp.wav"
    path = UPLOAD_DIR / filename
    f.save(path)

    transcript = None
    try:
        transcript = transcribe_audio(str(path))
    except Exception:
        transcript = None

    audio_em = analyze_audio_emotion(str(path))
    result = chat_receive_dynamic(
        session_id=session_id,
        answer_text=transcript or None,
        audio_path=str(path)
    )
    result["transcript"] = transcript
    result["audio_emotion"] = audio_em
    return jsonify(result)



@app.route("/analyze", methods=["POST"])
def analyze():
    files = list(request.files.getlist("file"))
    results = []

    for f in files:
        if not f:
            continue

        # Save uploaded file
        filename = str(uuid.uuid4())[:8] + "_" + secure_filename(f.filename)
        dest = UPLOAD_DIR / filename
        f.save(dest)

        # Run image detection (heatmap + face detection)
        r = detect_image(str(dest), str(OUT_DIR))

        # Ensure faces paths are correct for HTML
        # Already returned as list of dicts: [{"crop": "/outputs/..."}]
        # If none detected, ensure empty list
        if "faces" not in r or not r["faces"]:
            r["faces"] = []

        # Optional: Generate heatmap array for frontend
        try:
            from PIL import Image
            heatmap_img = r.get('heatmap_image')
            if heatmap_img:
                img = Image.open(os.path.join("outputs", os.path.basename(heatmap_img))).convert("L").resize((16, 16))
                heatmap_array = np.array(img) / 255.0
                r['heatmap_data'] = heatmap_array.tolist()
            else:
                r['heatmap_data'] = None
        except Exception:
            r['heatmap_data'] = None

        results.append(r)

    if results:
        # Render only the first image for simplicity
        return render_template("result.html", result=results[0])
    else:
        return "No valid image uploaded", 400

# -------------------------
# HISTORY ENDPOINT
# -------------------------
@app.route("/chat/history/<session_id>", methods=["GET"])
def chat_history(session_id):
    hist = get_chat_history(session_id)
    return jsonify(hist)

# -------------------------
# STATIC FILES (OUTPUTS)
# -------------------------
@app.route('/outputs/<path:filename>')
def outputs(filename):
    return send_from_directory('outputs', filename)

@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory('uploads', filename)

@app.route("/image-detection")
def image_detection():
    return render_template("image.html")

@app.route("/video-detection")
def video_detection():
    return render_template("video.html")

@app.route("/audio-detection")
def audio_detection():
    return render_template("audio.html")




if __name__ == "__main__":
    app.run(debug=True)


# from flask import Flask, request, render_template, jsonify, send_from_directory
# from pathlib import Path
# import uuid, os
# from src.chatbot import chat_receive_dynamic, get_chat_history
# from src.audio_emotion import analyze_audio_emotion, transcribe_audio
# from src.detectors.image_detector import detect_image
# from src.registry import append_registry_entry
# from src.behavioral import save_sample, save_profile, compare_to_profile
# from src.cross_modal import lip_sync_score, cross_modal_consensus
# from src.provenance import check_sidecar_signature, check_blockchain_stub
# from src.voice_stress import voice_stress_score
# from src.emotion_manipulation import flag_emotion_manipulation
# from src.factcheck import check_claims
# from werkzeug.utils import secure_filename

# app = Flask(__name__, static_folder="static", template_folder="templates")
# UPLOAD_DIR = Path("uploads"); UPLOAD_DIR.mkdir(exist_ok=True)
# OUT_DIR = Path("outputs"); OUT_DIR.mkdir(exist_ok=True)
# MODEL_DIR = Path("models"); MODEL_DIR.mkdir(exist_ok=True)
# UPLOAD_FOLDER = "uploads"
# os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# @app.route('/behavior/profile', methods=['POST'])
# def behavior_profile():
#     payload = request.get_json()
#     pid = payload.get('profile_id', 'guest')
#     save_profile(pid, payload.get('user','guest'), payload.get('typing_stats',{}), payload.get('mouse_stats',{}))
#     return jsonify({'saved': True})

# @app.route('/behavior/sample', methods=['POST'])
# def behavior_sample():
#     payload = request.get_json()
#     pid = payload.get('profile_id', 'guest')
#     save_sample(pid, payload.get('typing_stats',{}), payload.get('mouse_stats',{}))
#     return jsonify({'saved': True})

# @app.route('/cross/lipsync', methods=['POST'])
# def cross_lipsync():
#     # expects frames_dir and wav_path on server (or upload both). here we accept file basenames in uploads/
#     payload = request.get_json()
#     frames_dir = payload.get('frames_dir')  # absolute path on server
#     wav_path = payload.get('wav_path')
#     res = lip_sync_score(frames_dir, wav_path)
#     return jsonify(res)

# @app.route('/provenance/check', methods=['POST'])
# def provenance_check():
#     payload = request.get_json()
#     fpath = payload.get('file_path')
#     res = check_sidecar_signature(fpath)
#     res2 = check_blockchain_stub(fpath)
#     return jsonify({'sidecar': res, 'on_chain': res2})

# @app.route("/")
# def index():
#     return render_template("index.html")

# @app.route("/chat")
# def chat_page():
#     return render_template("chat.html")
# # text chat endpoint (dynamic)
# @app.route("/chat/answer", methods=["POST"])
# def chat_answer():
#     data = request.json or {}
#     session_id = data.get("session_id")
#     text = data.get("text")
#     # chat_receive_dynamic will optionally call OpenAI if key provided
#     result = chat_receive_dynamic(session_id=session_id, answer_text=text)
#     return jsonify(result)

# # audio endpoint: save, transcribe, analyze emotion, then pass to chat logic
# @app.route("/chat/answer_audio", methods=["POST"])
# def chat_answer_audio():
#     session_id = request.form.get("session_id")
#     f = request.files.get("audio")
#     if not f:
#         return jsonify({"error": "No audio uploaded"}), 400

#     filename = str(uuid.uuid4())[:8] + "_resp.wav"
#     path = UPLOAD_DIR / filename
#     f.save(path)

#     # transcribe (if possible) and emotion
#     transcript = None
#     try:
#         transcript = transcribe_audio(str(path))
#     except Exception as e:
#         transcript = None

#     audio_em = analyze_audio_emotion(str(path))
#     # pass transcript to chat logic as text (so GPT can respond based on speech)
#     result = chat_receive_dynamic(session_id=session_id, answer_text=transcript or None, audio_path=str(path))
#     # add transcript back into response so frontend can show it
#     result["transcript"] = transcript
#     result["audio_emotion"] = audio_em
#     return jsonify(result)

# # analyze uploaded files (images/videos/audios) - returns structured results to embed in chat
# @app.route("/analyze", methods=["POST"])
# def analyze():
#     files = list(request.files.getlist("file"))
#     results = []

#     for f in files:
#         if not f:
#             continue

#         # Save uploaded file
#         filename = str(uuid.uuid4())[:8] + "_" + f.filename
#         dest = UPLOAD_DIR / filename
#         f.save(dest)

#         # Detect image features
#         r = detect_image(str(dest), str(OUT_DIR))

#         # Generate numeric heatmap data for graph
#         try:
#             im = r['heatmap']  # Path to heatmap image
#             if im:
#                 from PIL import Image
#                 img = Image.open(im).convert("L").resize((16,16))  # small grid
#                 heatmap_array = np.array(img)/255.0  # normalize
#                 r['heatmap_data'] = heatmap_array.tolist()
#             else:
#                 r['heatmap_data'] = None
#         except Exception as e:
#             r['heatmap_data'] = None

#         results.append(r)

#     # Render result template for first image (or modify to show all)
#     if results:
#         return render_template("result.html", result=results[0])
#     else:
#         return "No valid image uploaded", 400

# # history
# @app.route("/chat/history/<session_id>", methods=["GET"])
# def chat_history(session_id):
#     hist = get_chat_history(session_id)
#     return jsonify(hist)

# # serve outputs (heatmaps etc.)
# @app.route('/outputs/<path:filename>')
# def outputs(filename):
#     return send_from_directory('outputs', filename)

# if __name__ == "__main__":
#     app.run(debug=True)



