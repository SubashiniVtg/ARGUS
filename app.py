from flask import Flask, request, render_template, jsonify, send_from_directory
from pathlib import Path
import uuid, os
import numpy as np
from werkzeug.utils import secure_filename
from src.fake_document_detection import detect_fake_document
from pdf2image import convert_from_path
from src.detectors.document_detector import convert_document_to_image
from docx import Document
from PIL import Image
# ---- Import project modules ----
from src.chatbot import chat_receive_dynamic, get_chat_history
from src.audio_emotion import analyze_audio_emotion, transcribe_audio
from src.detectors.image_detector import detect_image
from src.detectors.video_detector import detect_video
from src.detectors.audio_detector import detect_audio
from src.registry import append_registry_entry
from src.behavioral import save_sample, save_profile
from src.cross_modal import lip_sync_score, cross_modal_consensus
from src.provenance import check_sidecar_signature, check_blockchain_stub, comprehensive_provenance_check, generate_provenance_certificate
from src.voice_stress import voice_stress_score
from src.emotion_manipulation import flag_emotion_manipulation
from src.factcheck import check_claims
from src.voice_face_identity import check_voice_face_identity
from src.explainable_output import generate_explainable_output
from src.consistency_check import check_modality_consistency
from src.fake_document_detection import detect_fake_document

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

        filename = str(uuid.uuid4())[:8] + "_" + secure_filename(f.filename)
        dest = UPLOAD_DIR / filename
        f.save(dest)

        file_ext = f.filename.lower().split('.')[-1] if '.' in f.filename else ''
        file_type = (
            'image' if file_ext in ['jpg', 'jpeg', 'png', 'gif', 'bmp', 'tiff', 'webp'] else
            'audio' if file_ext in ['wav', 'mp3', 'm4a', 'flac', 'aac', 'ogg', 'wma'] else
            'video' if file_ext in ['mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv', 'webm', 'm4v'] else
            'document' if file_ext in ['pdf', 'doc', 'docx', 'txt', 'rtf'] else
            'unknown'
        )

        basic_analysis = {'type': file_type, 'faces': []}

        try:
            if file_type == 'image':
                basic_analysis = detect_image(str(dest), str(OUT_DIR))
                basic_analysis['thumbnail'] = f"/uploads/{filename}"       # ✅ show uploaded image
                basic_analysis['preview_image'] = f"/uploads/{filename}" 

            elif file_type == 'video':
                basic_analysis = detect_video(str(dest), str(OUT_DIR))

            elif file_type == 'audio':
                basic_analysis = detect_audio(str(dest), str(OUT_DIR))

            elif file_type == 'document':
                img_path = convert_document_to_image(dest)
                if img_path and os.path.exists(img_path):
                   doc_analysis = detect_fake_document(str(img_path))
                   basic_analysis.update(doc_analysis)
                   basic_analysis['preview_image'] = f"/outputs/{img_path.name}"  # ✅ document preview
                   basic_analysis['thumbnail'] = f"/outputs/{img_path.name}"       # ✅ to show same preview
                 
                #  if 'thumbnail' not in basic_analysis:
                #        basic_analysis['thumbnail'] = None
                # if 'preview_image' not in basic_analysis:
                #    basic_analysis['preview_image'] = None



                # Convert to image if PDF/DOCX
                img_path = None
                if file_ext == 'pdf':
                    images = convert_from_path(dest, dpi=200, first_page=1, last_page=1)
                    img_path = OUT_DIR / f"{filename}_page1.jpg"
                    images[0].save(img_path, "JPEG")
                elif file_ext == 'docx':
                    # Convert DOCX text to an image (simple text preview)
                    doc = Document(dest)
                    text = "\n".join([p.text for p in doc.paragraphs])
                    img = Image.new("RGB", (1000, 1200), color="white")
                    from PIL import ImageDraw
                    draw = ImageDraw.Draw(img)
                    draw.text((20, 20), text[:2000], fill="black")
                    img_path = OUT_DIR / f"{filename}_preview.jpg"
                    img.save(img_path)

                if img_path and os.path.exists(img_path):
                    doc_analysis = detect_fake_document(str(img_path))
                    basic_analysis.update(doc_analysis)
                    basic_analysis['preview_image'] = str(img_path)
                    print(f"Document analysis completed: {doc_analysis}")
                else:
                    basic_analysis['explanation'] = "Document could not be converted to image for analysis."

            else:
                basic_analysis['explanation'] = "Unsupported file type."

        except Exception as e:
            basic_analysis['error'] = f"Error analyzing {file_type}: {str(e)}"
            print(f"Error in {file_type} detection: {e}")

        # Enhanced results
        enhanced_results = {}
        try:
            if file_type == 'image':
                enhanced_results['provenance'] = comprehensive_provenance_check(str(dest))
                enhanced_results['explainable_output'] = generate_explainable_output(str(dest), 'image', basic_analysis, str(OUT_DIR))

            elif file_type == 'audio':
                enhanced_results['audio_emotion'] = analyze_audio_emotion(str(dest))
                enhanced_results['voice_stress'] = voice_stress_score(str(dest))
                enhanced_results['explainable_output'] = generate_explainable_output(str(dest), 'audio', basic_analysis, str(OUT_DIR))

            elif file_type == 'video':
                enhanced_results['lip_sync'] = lip_sync_score(str(dest), str(dest))
                enhanced_results['explainable_output'] = generate_explainable_output(str(dest), 'video', basic_analysis, str(OUT_DIR))

            elif file_type == 'document' and basic_analysis.get('preview_image'):
                enhanced_results['explainable_output'] = generate_explainable_output(
                    basic_analysis['preview_image'], 'document', basic_analysis, str(OUT_DIR)
                )

        except Exception as e:
            enhanced_results['error'] = str(e)
            print(f"Error in enhanced results: {e}")

        # Merge results
        final_result = {
            'file_path': str(dest),
            'file_type': file_type,
            'filename': filename,
            **basic_analysis,
            **enhanced_results
        }
        results.append(final_result)

    if results:
        return render_template("result.html", result=results[0])
    else:
        return "No valid file uploaded", 400
    
# @app.route("/analyze", methods=["POST"])
# def analyze():
#     files = list(request.files.getlist("file"))
#     results = []

#     for f in files:
#         if not f:
#             continue

#         # Save uploaded file
#         filename = str(uuid.uuid4())[:8] + "_" + secure_filename(f.filename)
#         dest = UPLOAD_DIR / filename
#         f.save(dest)

#         # Determine file type
#         file_ext = f.filename.lower().split('.')[-1] if '.' in f.filename else ''
#         file_type = 'image' if file_ext in ['jpg', 'jpeg', 'png', 'gif', 'bmp', 'tiff', 'webp'] else \
#                    'audio' if file_ext in ['wav', 'mp3', 'm4a', 'flac', 'aac', 'ogg', 'wma'] else \
#                    'video' if file_ext in ['mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv', 'webm', 'm4v'] else \
#                    'document' if file_ext in ['pdf', 'doc', 'docx', 'txt', 'rtf'] else 'unknown'

#         # Run basic detection based on file type
#         try:
#             if file_type == 'image':
#                 basic_analysis = detect_image(str(dest), str(OUT_DIR))
#                 print(f"Image analysis completed: {basic_analysis}")  # Debug output
#             elif file_type == 'video':
#                 basic_analysis = detect_video(str(dest), str(OUT_DIR))
#                 print(f"Video analysis completed: {basic_analysis}")  # Debug output
#             elif file_type == 'audio':
#                 basic_analysis = detect_audio(str(dest), str(OUT_DIR))
#                 print(f"Audio analysis completed: {basic_analysis}")  # Debug output
#             # elif file_type == 'document':
#             #     # For documents, we'll do basic analysis and fake document detection
#             #     basic_analysis = {
#             #         'type': 'document',
#             #         'ai_prob': 0.5,
#             #         'score': 0.5,
#             #         'explanation': 'Document uploaded for analysis'
#             #     }
#             elif file_type == 'document':
#                 doc_analysis = detect_fake_document(str(dest))
#                 basic_analysis.update(doc_analysis)

#                 try:
#                     doc_analysis = detect_fake_document(str(dest))
#                     basic_analysis.update(doc_analysis)
#                     print(f"Document analysis completed: {doc_analysis}")  # Debug output
#                 except Exception as e:
#                     print(f"Error in document analysis: {e}")
#                     basic_analysis['error'] = str(e)
#             else:
#                 basic_analysis = {'type': file_type, 'faces': []}
#         except Exception as e:
#             print(f"Error in {file_type} detection: {e}")  # Debug output
#             basic_analysis = {
#                 'type': file_type, 
#                 'faces': [], 
#                 'ai_prob': 0.5, 
#                 'score': 0.5, 
#                 'sharpness': 0, 
#                 'high_freq_energy': 0,
#                 'explanation': f"Error analyzing {file_type}: {str(e)}"
#             }

#         # Initialize enhanced results
#         enhanced_results = {}

#         if file_type == 'image':
#             enhanced_results['image_analysis'] = basic_analysis
#             # Fake document detection
#             try:
#                 enhanced_results['document_analysis'] = detect_fake_document(str(dest))
#             except Exception as e:
#                 enhanced_results['document_analysis'] = {'error': str(e)}
#             # Provenance check
#             try:
#                 enhanced_results['provenance'] = comprehensive_provenance_check(str(dest))
#             except Exception as e:
#                 enhanced_results['provenance'] = {'error': str(e)}
#             # Explainable output
#             try:
#                 enhanced_results['explainable_output'] = generate_explainable_output(str(dest), 'image', basic_analysis, str(OUT_DIR))
#             except Exception as e:
#                 enhanced_results['explainable_output'] = {'error': str(e)}
#         elif file_type == 'audio':
#             # Audio-specific analysis
#             try:
#                 enhanced_results['audio_emotion'] = analyze_audio_emotion(str(dest))
#             except Exception as e:
#                 enhanced_results['audio_emotion'] = {'error': str(e)}
#             try:
#                 enhanced_results['voice_stress'] = voice_stress_score(str(dest))
#             except Exception as e:
#                 enhanced_results['voice_stress'] = {'error': str(e)}
#             try:
#                 enhanced_results['explainable_output'] = generate_explainable_output(str(dest), 'audio', basic_analysis, str(OUT_DIR))
#             except Exception as e:
#                 enhanced_results['explainable_output'] = {'error': str(e)}
#         elif file_type == 'video':
#             # Video-specific analysis
#             try:
#                 enhanced_results['explainable_output'] = generate_explainable_output(str(dest), 'video', basic_analysis, str(OUT_DIR))
#             except Exception as e:
#                 enhanced_results['explainable_output'] = {'error': str(e)}
#             # Additional video analysis
#             try:
#                 enhanced_results['lip_sync'] = lip_sync_score(str(dest), str(dest))  # Basic lip sync check
#             except Exception as e:
#                 enhanced_results['lip_sync'] = {'error': str(e)}
#         elif file_type == 'document':
#             # Document-specific analysis
#             try:
#                 enhanced_results['document_analysis'] = detect_fake_document(str(dest))
#             except Exception as e:
#                 enhanced_results['document_analysis'] = {'error': str(e)}
#             try:
#                 enhanced_results['explainable_output'] = generate_explainable_output(str(dest), 'document', basic_analysis, str(OUT_DIR))
#             except Exception as e:
#                 enhanced_results['explainable_output'] = {'error': str(e)}
#         elif file_type == 'unknown':
#             # Document analysis for unknown file types
#             try:
#                 enhanced_results['document_analysis'] = detect_fake_document(str(dest))
#             except Exception as e:
#                 enhanced_results['document_analysis'] = {'error': str(e)}

#         # Cross-modal consistency
#         text_input = request.form.get('text', '')
#         if text_input:
#             try:
#                 enhanced_results['consistency_check'] = check_modality_consistency(text_input, str(dest), file_type)
#             except Exception as e:
#                 enhanced_results['consistency_check'] = {'error': str(e)}

#         # --- Prepare final result with safe defaults ---
#         final_result = {
#             'file_path': str(dest),
#             'file_type': file_type,
#             'filename': filename,
#             'basic_analysis': basic_analysis,
#             **enhanced_results,
#             # Safe top-level fields
#             'ai_prob': basic_analysis.get('ai_prob') or 0,
#             'score': basic_analysis.get('score') or 0,
#             'sharpness': basic_analysis.get('sharpness') or 0,
#             'high_freq_energy': basic_analysis.get('high_freq_energy') or 0,
#             'faces': basic_analysis.get('faces') or [],
#             'faces_boxed': basic_analysis.get('faces_boxed') or None,
#             'face_count': len(basic_analysis.get('faces') or []),
#             'heatmap_data': basic_analysis.get('heatmap_data') or None,
#             'heatmap_overlay': basic_analysis.get('heatmap_overlay') or None,
#             'thumbnail': basic_analysis.get('thumbnail') or (f"/uploads/{filename}" if file_type == 'image' else None),
#             'explanation': basic_analysis.get('explanation') or "No explanation available.",
#             # Additional fields for different file types
#             'duration': basic_analysis.get('duration') or 0,
#             'sample_rate': basic_analysis.get('sample_rate') or 0,
#             'frame_count': basic_analysis.get('frame_count') or 0,
#             'plot': basic_analysis.get('plot') or None,
#             'spec_plot': basic_analysis.get('spec_plot') or None,
#             'sample_frame': basic_analysis.get('sample_frame') or None
#         }

#         results.append(final_result)

#     if results:
#         # Render only the first file for simplicity
#         return render_template("result.html", result=results[0])
#     else:
#         return "No valid file uploaded", 400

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

# -------------------------
# ADVANCED FEATURES ENDPOINTS
# -------------------------

@app.route('/advanced/voice-face-identity', methods=['POST'])
def voice_face_identity_check():
    """Cross-check voice and face identity verification"""
    try:
        data = request.get_json()
        audio_path = data.get('audio_path')
        image_path = data.get('image_path')
        known_identities = data.get('known_identities', {})
        
        result = check_voice_face_identity(audio_path, image_path, known_identities)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/advanced/emotion-manipulation', methods=['POST'])
def emotion_manipulation_check():
    """Enhanced emotion manipulation detection"""
    try:
        data = request.get_json()
        text_emotion = data.get('text_emotion')
        audio_emotion = data.get('audio_emotion')
        video_emotion = data.get('video_emotion')
        audio_path = data.get('audio_path')
        image_path = data.get('image_path')
        
        result = flag_emotion_manipulation(
            text_emotion, audio_emotion, video_emotion,
            audio_path, image_path
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/advanced/provenance-check', methods=['POST'])
def comprehensive_provenance_check_endpoint():
    """Comprehensive provenance verification"""
    try:
        data = request.get_json()
        file_path = data.get('file_path')
        
        result = comprehensive_provenance_check(file_path)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/advanced/generate-certificate', methods=['POST'])
def generate_certificate():
    """Generate provenance certificate for a file"""
    try:
        data = request.get_json()
        file_path = data.get('file_path')
        issuer = data.get('issuer', 'ARGUS_System')
        
        certificate = generate_provenance_certificate(file_path, issuer)
        return jsonify(certificate)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/advanced/explainable-output', methods=['POST'])
def explainable_output_generation():
    """Generate explainable output with heatmaps and analysis"""
    try:
        data = request.get_json()
        file_path = data.get('file_path')
        file_type = data.get('file_type')  # 'image', 'audio', 'video'
        detection_results = data.get('detection_results', {})
        
        result = generate_explainable_output(file_path, file_type, detection_results, str(OUT_DIR))
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/advanced/consistency-check', methods=['POST'])
def consistency_check_endpoint():
    """Check consistency across modalities"""
    try:
        data = request.get_json()
        text = data.get('text')
        media_path = data.get('media_path')
        media_type = data.get('media_type')  # 'image', 'audio', 'video'
        
        result = check_modality_consistency(text, media_path, media_type)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/advanced/fake-document-detection', methods=['POST'])
def fake_document_detection():
    """Detect fake documents"""
    try:
        data = request.get_json()
        image_path = data.get('image_path')
        
        result = detect_fake_document(image_path)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 400




if __name__ == "__main__":
    app.run(debug=True)

