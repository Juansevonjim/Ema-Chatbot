import os
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
import threading
import time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ========================
# ANALIZADOR DE EMOCIONES
# ========================
print("📦 Cargando analizador de emociones (transformers)... Esto puede tardar un poco...")
tokenizer = AutoTokenizer.from_pretrained("pysentimiento/robertuito-emotion-analysis")
emotion_model = AutoModelForSequenceClassification.from_pretrained("pysentimiento/robertuito-emotion-analysis")
emotion_model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
emotion_model.to(device)
print("✅ Analizador de emociones cargado con éxito\n")

emociones_es = {
    "joy": "alegría",
    "sadness": "tristeza",
    "anger": "enojo",
    "surprise": "sorpresa",
    "disgust": "asco",
    "fear": "miedo",
    "others": "otros"
}

def predict_emotion(texto):
    inputs = tokenizer(texto, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = emotion_model(**inputs)
        probs = F.softmax(outputs.logits, dim=1).cpu().numpy()[0]
        idx = int(np.argmax(probs))
        labels = ["joy","sadness","anger","surprise","disgust","fear","others"]
        return labels[idx], probs

# ========================
# EVITAR ERROR OPENMP EN WINDOWS
# ========================
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ========================
# CONFIGURACIÓN DEL MODELO WHISPER
# ========================
print("📦 Cargando modelo Whisper (large-v2)... Esto puede tardar un poco...")
model = WhisperModel("large-v2", device="cuda", compute_type="int8")
print("✅ Modelo Whisper cargado con éxito\n")

# ========================
# CONFIGURACIÓN DE AUDIO
# ========================
DEFAULT_SAMPLERATE = 16000
DEFAULT_BLOCK_DURATION = 3
DEFAULT_MIC_DEVICE_INDEX = None

# Evento global para pausar micrófono mientras TTS está sonando
mic_pause_event = threading.Event()

def _make_internal_callback(user_callback, samplerate, block_duration):
    def internal_callback(indata, frames, time_info, status):
        # Si el TTS está hablando, no capturamos audio
        if mic_pause_event.is_set():
            return  # Pausado, no procesar audio ni mostrar volumen

        if status:
            print(f"⚠️ Problema con el stream: {status}")

        volumen_medio = np.linalg.norm(indata) / len(indata)
        print(f"🔊 Volumen captado: {volumen_medio:.6f}")

        if volumen_medio < 0.001:
            print("⚠️ Parece que no se detecta voz (¿micrófono correcto?).")
            return

        # Tomamos solo el primer canal
        audio_array = indata[:, 0].astype(np.float32)

        try:
            # Transcripción
            segments, info = model.transcribe(audio_array, beam_size=5, language="es")
            for segment in segments:
                texto = segment.text.strip()
                if texto:
                    # Predicción de emoción
                    try:
                        emocion_en, probas = predict_emotion(texto)
                        emocion_es = emociones_es.get(emocion_en, emocion_en)
                    except Exception as e:
                        print(f"⚠️ Error analizando emoción: {e}")
                        emocion_es = None
                        probas = None

                    # Llamada al callback del usuario en un hilo separado
                    if user_callback:
                        try:
                            threading.Thread(
                                target=user_callback,
                                args=(texto, emocion_es, probas),
                                daemon=True
                            ).start()
                        except Exception as e:
                            print(f"⚠️ Error llamando callback del usuario: {e}")
        except Exception as e:
            print(f"❌ Error en transcripción: {e}")

    return internal_callback

def start_microphone(user_callback=None, mic_device_index=DEFAULT_MIC_DEVICE_INDEX,
                     samplerate=DEFAULT_SAMPLERATE, block_duration=DEFAULT_BLOCK_DURATION):
    stop_event = threading.Event()
    internal_callback = _make_internal_callback(user_callback, samplerate, block_duration)

    def audio_thread_fn():
        try:
            print("🎤 Dispositivos disponibles (puedes cambiar mic_device_index si lo deseas):")
            try:
                print(sd.query_devices())
            except Exception:
                pass

            if mic_device_index is None:
                print("\n⚠️ Usando el dispositivo de entrada predeterminado del sistema.\n")
            else:
                print(f"\n✅ Usando el dispositivo de entrada con índice {mic_device_index}\n")

            # InputStream con callback
            with sd.InputStream(
                device=mic_device_index,
                samplerate=samplerate,
                channels=1,
                dtype="float32",
                blocksize=int(samplerate * block_duration),
                callback=internal_callback
            ):
                print("✅ Captura iniciada en background. Habla por el micrófono (Ctrl+C para detener o set stop_event).")
                while not stop_event.is_set():
                    # Espera mientras el TTS habla
                    if mic_pause_event.is_set():
                        time.sleep(0.05)
                        continue
                    time.sleep(0.1)
        except Exception as e:
            print(f"❌ No se pudo abrir el micrófono. Error: {e}")
            print("👉 Revisa si el índice del dispositivo es correcto o si el micrófono está en uso.")

    thread = threading.Thread(target=audio_thread_fn, daemon=True)
    thread.start()
    return stop_event, mic_pause_event