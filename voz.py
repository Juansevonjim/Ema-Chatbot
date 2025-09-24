import os
from pydub import AudioSegment
import sounddevice as sd
import numpy as np
from TTS.api import TTS
import torch

class VoiceGenerator:
    """
    Clase para generar y reproducir audio usando XTTS v2 con voz de referencia.
    """
    
    def __init__(self, audios_folder="audios_referencia", max_seconds=15):
        """
        Inicializa el generador de voz.
        
        Args:
            audios_folder (str): Carpeta con archivos de audio de referencia
            max_seconds (int): Duración máxima por clip de referencia
        """
        self.audios_folder = audios_folder
        self.max_seconds = max_seconds
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tts = None
        self.reference_audio_path = "voz_referencia_combinada.wav"
        
        self._initialize_tts()
        self._prepare_reference_audio()
    
    def _initialize_tts(self):
        """Inicializa el modelo TTS (solo XTTS v2)."""
        print(f"INFO: Inicializando TTS en dispositivo: {self.device}")
        try:
            self.tts = TTS(
                model_name="tts_models/multilingual/multi-dataset/xtts_v2",
                progress_bar=False
            ).to(self.device)
            print("INFO: Modelo XTTS v2 cargado exitosamente.")
        except Exception as e:
            print(f"ERROR: No se pudo cargar XTTS v2: {e}")
            raise e
    
    def _prepare_reference_audio(self):
        """Prepara el audio de referencia combinando los archivos de la carpeta."""
        if not os.path.exists(self.audios_folder):
            raise ValueError(f"⚠️ Carpeta de audios no encontrada: {self.audios_folder}")
        
        archivos = [os.path.join(self.audios_folder, f) 
                   for f in os.listdir(self.audios_folder) if f.endswith(".wav")]
        
        if not archivos:
            raise ValueError(f"⚠️ No se encontraron archivos .wav en {self.audios_folder}")
        
        print(f"INFO: Procesando {len(archivos)} archivos de referencia...")
        
        segmentos = []
        for f in archivos:
            audio = AudioSegment.from_file(f)
            audio = audio.set_frame_rate(16000).set_channels(1)  # 16kHz y mono
            duracion_ms = min(len(audio), self.max_seconds * 1000)
            segmentos.append(audio[:duracion_ms])
        
        # Concatenar todos los clips
        audio_combinado = segmentos[0]
        for seg in segmentos[1:]:
            audio_combinado += seg
        
        # Exportar archivo de referencia
        audio_combinado.export(self.reference_audio_path, format="wav")
        print(f"INFO: Archivo de referencia preparado: {self.reference_audio_path}")
    
    def speak(self, text, play_audio=True):
        """
        Convierte texto a audio y opcionalmente lo reproduce.
        
        Args:
            text (str): Texto a convertir a audio
            play_audio (bool): Si reproducir el audio inmediatamente
            
        Returns:
            np.array: Array de audio generado
        """
        if not text.strip():
            print("WARNING: Texto vacío, no se generará audio.")
            return None
        
        print(f"INFO: Generando audio para: '{text[:50]}{'...' if len(text) > 50 else ''}'")
        
        try:
            # Solo XTTS v2
            audio = self.tts.tts(
                text=text,
                speaker_wav=self.reference_audio_path,
                language="es"
            )
            
            # Normalizar audio final
            audio = np.array(audio)
            audio = audio / np.max(np.abs(audio))  # normalizar a [-1, 1]
            
            if play_audio:
                print("INFO: Reproduciendo audio...")
                sd.play(audio, samplerate=self.tts.synthesizer.output_sample_rate)
                sd.wait()
                print("INFO: Audio reproducido.")
            
            return audio
            
        except Exception as e:
            print(f"ERROR: Error generando audio: {e}")
            return None
    
    def save_audio(self, text, output_path):
        """
        Genera audio y lo guarda en un archivo.
        
        Args:
            text (str): Texto a convertir
            output_path (str): Ruta donde guardar el archivo
        """
        try:
            # Solo XTTS v2
            audio = self.tts.tts(
                text=text,
                speaker_wav=self.reference_audio_path,
                language="es",
                speaker="es"
            )
            
            # Normalizar audio
            audio = np.array(audio)
            audio = audio / np.max(np.abs(audio))
            
            # Convertir a AudioSegment para guardar
            audio_segment = AudioSegment(
                audio.tobytes(),
                frame_rate=self.tts.synthesizer.output_sample_rate,
                sample_width=audio.dtype.itemsize,
                channels=1
            )
            audio_segment.export(output_path, format="wav")
            print(f"INFO: Audio guardado en: {output_path}")
            
        except Exception as e:
            print(f"ERROR: Error guardando audio: {e}")

def main():
    """Función principal para pruebas independientes."""
    texto = """
    Hola, soy gustavo petro presidente de colombia jejeje,
    me han clonado mi voz y esta es una prueba de sonido espero que funcione y se oiga bien,
    que tengas un buen dia.
    """
    
    voice_gen = VoiceGenerator()
    voice_gen.speak(texto)

if __name__ == "__main__":
    main()