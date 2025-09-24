import os
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
from pysentimiento import create_analyzer

# Analizador de emociones en español
analyzer = create_analyzer(
    task="emotion",
    lang="es",
    model_name="pysentimiento/robertuito-emotion-analysis",
    device=0
)
emociones_es = {
    "joy": "alegría",
    "sadness": "tristeza",
    "anger": "enojo",
    "surprise": "sorpresa",
    "disgust": "asco",
    "fear": "miedo",
    "others": "otros"
}
# Evitar error de OpenMP en Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ========================
# CONFIGURACIÓN DEL MODELO
# ========================
print("📦 Cargando modelo Whisper...")
model = WhisperModel("large-v2", device="cuda", compute_type="int8")
print("✅ Modelo cargado con éxito\n")

# ========================
# CONFIGURACIÓN DE AUDIO
# ========================
samplerate = 16000    # Whisper requiere 16kHz
block_duration = 3    # Segundos por bloque

# Listar dispositivos disponibles
print("🎤 Dispositivos de entrada/salida detectados:")
print(sd.query_devices())

# Selecciona aquí manualmente tu micrófono si sabes el índice
# (pon None si quieres que tome el predeterminado del sistema)
MIC_DEVICE_INDEX = None  

if MIC_DEVICE_INDEX is None:
    print("\n⚠️ Usando el dispositivo de entrada predeterminado del sistema.\n")
else:
    print(f"\n✅ Usando el dispositivo de entrada con índice {MIC_DEVICE_INDEX}\n")

# ========================
# CALLBACK DE AUDIO
# ========================
def callback(indata, frames, time, status):
    if status:
        print(f"⚠️ Problema con el stream: {status}")

    # Verificar si entra audio
    volumen_medio = np.linalg.norm(indata) / len(indata)
    print(f"🔊 Volumen captado: {volumen_medio:.6f}")

    if volumen_medio < 0.001:
        print("⚠️ Parece que no se detecta voz (¿micrófono correcto?).")
        return

    # Convertir a float32 mono 16kHz
    audio_array = indata[:, 0].astype(np.float32)

    # Transcribir en español
    try:
        segments, info = model.transcribe(audio_array, beam_size=5, language="es")
        for segment in segments:
            texto = segment.text.strip()
            print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {texto}")
            if texto:
                resultado = analyzer.predict(texto)
                emocion_en=resultado.output
                emocion_es= emociones_es.get(emocion_en, emocion_en)
                print(f"💡 Emoción principal: {emocion_es}")
                print(f"📊 Probabilidades: {resultado.probas}\n")
    except Exception as e:
        print(f"❌ Error en transcripción: {e}")

# ========================
# CAPTURA EN TIEMPO REAL
# ========================
print("🎙️ Iniciando captura de micrófono...")
try:
    with sd.InputStream(
        device=MIC_DEVICE_INDEX,
        samplerate=samplerate,
        channels=1,
        dtype="float32",
        blocksize=int(samplerate * block_duration),
        callback=callback
    ):
        print("✅ Captura iniciada. Habla por el micrófono (Ctrl+C para detener)...\n")
        while True:
            sd.sleep(500)
          # Escuchar 30 segundos
except KeyboardInterrupt:
    print("\n🛑 Captura detenida por el usuario (Ctrl+C).")
except Exception as e:
    print(f"❌ No se pudo abrir el micrófono. Error: {e}")
    print("👉 Revisa si el índice del dispositivo es correcto o si el micrófono está en uso.")