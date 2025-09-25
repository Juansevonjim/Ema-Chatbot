# voz.py (reemplaza tu archivo actual por este)
import os
import importlib
import contextlib
from pydub import AudioSegment
import sounddevice as sd
import numpy as np
from TTS.api import TTS
import torch
import warnings

# Lista de clases que TTS suele necesitar para deserializar checkpoints XTTS
_TTS_SAFE_CLASS_PATHS = [
    "TTS.tts.configs.xtts_config.XttsConfig",
    "TTS.tts.models.xtts.XttsAudioConfig",
    "TTS.tts.models.xtts.XttsArgs",
    "TTS.config.shared_configs.BaseDatasetConfig",
    # agrega aquí otras clases si te las pide el error (ver mensajes)
]

def _collect_safe_classes(paths):
    objs = []
    for path in paths:
        try:
            mod_name, cls_name = path.rsplit(".", 1)
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, cls_name)
            objs.append(cls)
        except Exception as e:
            # no hacer crash si alguna clase no está disponible; imprimimos para depuración
            print(f"WARNING: no se pudo importar {path}: {e}")
    return objs

@contextlib.contextmanager
def _temporary_force_weights_only_false():
    """
    Context manager temporal que parchea torch.load para llamar torch.load(..., weights_only=False).
    Esto permite cargar checkpoints que contienen clases globales (riesgo de ejecución arbitraria).
    Úsalo solo si confías en el origen del checkpoint.
    """
    orig_load = torch.load

    def _patched_load(f, *args, **kwargs):
        # forzamos weights_only=False para permitir la carga completa del checkpoint
        kwargs.setdefault("weights_only", False)
        return orig_load(f, *args, **kwargs)

    torch.load = _patched_load
    try:
        yield
    finally:
        torch.load = orig_load

def _try_add_safe_globals():
    """
    Intenta registrar clases en torch.serialization.add_safe_globals si está disponible.
    Devuelve True si se hizo algo (y sin lanzar), False si no se pudo usar.
    """
    if not hasattr(torch, "serialization"):
        return False
    safe_classes = _collect_safe_classes(_TTS_SAFE_CLASS_PATHS)
    if not safe_classes:
        return False
    try:
        # add_safe_globals puede no existir en instalaciones antiguas/poco comunes
        if hasattr(torch.serialization, "add_safe_globals"):
            torch.serialization.add_safe_globals(safe_classes)
            print("INFO: torch.serialization.add_safe_globals aplicado para TTS.")
            return True
        else:
            print("INFO: torch.serialization.add_safe_globals no está disponible en esta versión de torch.")
            return False
    except Exception as e:
        print("WARNING: add_safe_globals falló:", e)
        return False

class VoiceGenerator:
    """
    Clase para generar y reproducir audio usando XTTS v2 con voz de referencia.
    Esta versión intenta primero `add_safe_globals`; si falla, como fallback
    se usa un parche temporal que fuerza weights_only=False en torch.load.
    """
    def __init__(self, audios_folder="audios_referencia", max_seconds=15):
        self.audios_folder = audios_folder
        self.max_seconds = max_seconds
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tts = None
        self.reference_audio_path = "voz_referencia_combinada.wav"

        self._initialize_tts()
        self._prepare_reference_audio()

    def _initialize_tts(self):
        print(f"INFO: Inicializando TTS en dispositivo: {self.device}")

        # 1) intentamos registrar safe_globals (recomendado)
        safe_ok = _try_add_safe_globals()

        # 2) Intento principal: si torch.serialization.safe_globals existe, usamos ese contexto
        tried = False
        last_exception = None
        try:
            if hasattr(torch, "serialization") and hasattr(torch.serialization, "safe_globals"):
                safe_objs = _collect_safe_classes(_TTS_SAFE_CLASS_PATHS)
                try:
                    with torch.serialization.safe_globals(safe_objs):
                        print("DEBUG: intentando inicializar TTS con safe_globals...")
                        self.tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2", progress_bar=False)
                        # mover al device si la API del TTS lo soporta
                        try:
                            self.tts = self.tts.to(self.device)
                        except Exception:
                            pass
                        print("INFO: Modelo XTTS v2 cargado (safe_globals).")
                        return
                except Exception as e:
                    print("WARNING: safe_globals context falló:", e)
                    last_exception = e
                    tried = True

            # 3) Si llegamos aquí, intentamos normal (sin safe_globals), puede fallar
            try:
                print("DEBUG: intentando inicializar TTS sin safe_globals...")
                self.tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2", progress_bar=False)
                try:
                    self.tts = self.tts.to(self.device)
                except Exception:
                    pass
                print("INFO: Modelo XTTS v2 cargado (sin safe_globals).")
                return
            except Exception as e:
                print("WARNING: inicialización normal falló:", e)
                last_exception = e
                tried = True

            # 4) FALLBACK (peligroso): parche temporal torch.load con weights_only=False
            print("WARNING: Intentando fallback FORZAR weights_only=False (esto permite ejecutar código del checkpoint).")
            with _temporary_force_weights_only_false():
                try:
                    self.tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2", progress_bar=False)
                    try:
                        self.tts = self.tts.to(self.device)
                    except Exception:
                        pass
                    print("INFO: Modelo XTTS v2 cargado (fallback weights_only=False).")
                    return
                except Exception as e:
                    print("ERROR: Fallback weights_only=False falló:", e)
                    last_exception = e
                    tried = True

        except Exception as e_outer:
            last_exception = e_outer
            tried = True

        # Si todo falló, lanzar la excepción para que el llamador lo vea
        raise RuntimeError("No se pudo inicializar TTS. Último error: " + repr(last_exception))

    def _prepare_reference_audio(self):
        if not os.path.exists(self.audios_folder):
            raise ValueError(f"⚠️ Carpeta de audios no encontrada: {self.audios_folder}")
        archivos = [os.path.join(self.audios_folder, f) for f in os.listdir(self.audios_folder) if f.endswith(".wav")]
        if not archivos:
            raise ValueError(f"⚠️ No se encontraron archivos .wav en {self.audios_folder}")
        print(f"INFO: Procesando {len(archivos)} archivos de referencia...")
        segmentos = []
        for f in archivos:
            audio = AudioSegment.from_file(f)
            audio = audio.set_frame_rate(16000).set_channels(1)
            duracion_ms = min(len(audio), self.max_seconds * 1000)
            segmentos.append(audio[:duracion_ms])
        audio_combinado = segmentos[0]
        for seg in segmentos[1:]:
            audio_combinado += seg
        audio_combinado.export(self.reference_audio_path, format="wav")
        print(f"INFO: Archivo de referencia preparado: {self.reference_audio_path}")

    def speak(self, text, play_audio=True):
        if not text.strip():
            print("WARNING: Texto vacío, no se generará audio.")
            return None
        print(f"INFO: Generando audio para: '{text[:60]}{'...' if len(text)>60 else ''}'")
        try:
            audio = self.tts.tts(text=text, speaker_wav=self.reference_audio_path, language="es")
            audio = np.array(audio)
            audio = audio / (np.max(np.abs(audio)) + 1e-9)
            if play_audio:
                print("INFO: Reproduciendo audio...")
                sd.play(audio, samplerate=self.tts.synthesizer.output_sample_rate)
                sd.wait()
                print("INFO: Audio reproducido.")
            return audio
        except Exception as e:
            print("ERROR: Error generando audio:", e)
            return None

    def save_audio(self, text, output_path):
        try:
            audio = self.tts.tts(text=text, speaker_wav=self.reference_audio_path, language="es", speaker="es")
            audio = np.array(audio)
            audio = audio / (np.max(np.abs(audio)) + 1e-9)
            audio_segment = AudioSegment(audio.tobytes(), frame_rate=self.tts.synthesizer.output_sample_rate,
                                         sample_width=audio.dtype.itemsize, channels=1)
            audio_segment.export(output_path, format="wav")
            print(f"INFO: Audio guardado en: {output_path}")
        except Exception as e:
            print("ERROR: Error guardando audio:", e)


if __name__ == "__main__":
    texto = "Hola, esto es una prueba de la voz."
    vg = VoiceGenerator()
    vg.speak(texto)