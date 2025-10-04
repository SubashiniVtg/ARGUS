# src/emotion_manipulation.py
# heuristics for emotion manipulation detection:
# compares video facial emotion vs audio emotion vs text emotion and flags inconsistencies.
def flag_emotion_manipulation(text_emotion, audio_emotion, video_emotion):
    # if emotions differ strongly (e.g., video=happy, audio=sad), flag
    if text_emotion is None and audio_emotion is None and video_emotion is None:
        return {'manipulated': False, 'reason':'no_signals'}
    # define opposites
    opposites = {('happy','sad'),('happy','angry'),('sad','happy'),('angry','happy')}
    pair = (video_emotion, audio_emotion)
    if (video_emotion and audio_emotion) and ((video_emotion, audio_emotion) in opposites):
        return {'manipulated': True, 'reason':'video_audio_mismatch'}
    # if text says calm but audio stressed
    if audio_emotion in ['angry','fear'] and text_emotion == 'neutral':
        return {'manipulated': True, 'reason':'audio_stress_vs_neutral_text'}
    return {'manipulated': False}
