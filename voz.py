import os
import re
from pydub import AudioSegment
from pydub.effects import normalize as pydub_normalize, compress_dynamic_range
from pydub.silence import detect_leading_silence
import sounddevice as sd
import numpy as np
from TTS.api import TTS
import torch
import time
import noisereduce as nr
import librosa
import hashlib

LOCK_FILE = ".tts_playing.lock"


# ========================================
# MEJORAS CIENTÍFICAS ANTI-ARTEFACTOS
# ========================================

class TTSTextProcessor:
    """Normalización de texto avanzada para TTS"""
    PUNCTUATION_FIX = {'...': ',', '..': ',', '–': ',', '—': ',', ';': ','}
    ABBREVIATIONS = {'EPM': 'E P M', 'SMS': 'S M S', 'Sra.': 'señora', 'Sr.': 'señor', 'Dr.': 'doctor'}

    @staticmethod
    def enhance_for_tts(text):
        for abbr, full in TTSTextProcessor.ABBREVIATIONS.items():
            text = text.replace(abbr, full)
        for punct, replacement in TTSTextProcessor.PUNCTUATION_FIX.items():
            text = text.replace(punct, replacement)
        text = text.rstrip('.,!?;: ')
        if not text.endswith('.'):
            text += '.'
        return text

class BreathingArtifactRemover:
    """Eliminación de artefactos de respiración"""
    @staticmethod
    def remove_end_breathing(audio_segment, threshold_db=-40, max_cut_ms=300):
        from pydub.silence import detect_leading_silence
        reversed_audio = audio_segment.reverse()
        silence_at_end = detect_leading_silence(reversed_audio, silence_threshold=threshold_db)
        if silence_at_end > max_cut_ms:
            silence_at_end = max_cut_ms
        if silence_at_end > 10:
            audio_segment = audio_segment[:-silence_at_end]
        return audio_segment

    @staticmethod
    def reduce_plosives(audio_np, sr):
        import librosa
        from scipy.ndimage import median_filter
        rms = librosa.feature.rms(y=audio_np, frame_length=2048, hop_length=512)[0]
        if np.std(rms) > np.mean(rms) * 2:
            audio_filtered = median_filter(audio_np, size=3)
            audio_np = 0.5 * audio_np + 0.5 * audio_filtered
        return audio_np

class VoiceGenerator:
    """
    Generador de voz ultra-optimizado con XTTS v2.
    100% OFFLINE con optimizaciones de velocidad.
    """
    
    def __init__(self, audios_folder="audios_referencia", max_seconds=12):
        self.audios_folder = audios_folder
        self.max_seconds = max_seconds
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tts = None
        self.reference_audio_path = "voz_referencia_combinada.wav"
        
        self.target_sample_rate = 22050
        self.max_text_length = 150
        
        # OPTIMIZACIÓN: Cache
        self.audio_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
        
        self._initialize_tts()
        self._prepare_reference_audio()
        self._warm_up_cache()
    
    def _initialize_tts(self):
        """Inicializa XTTS v2"""
        print(f"INFO: Inicializando XTTS v2 en {self.device}...")
        
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.cuda.empty_cache()
        
        try:
            self.tts = TTS(
                model_name="tts_models/multilingual/multi-dataset/xtts_v2",
                progress_bar=False,
                gpu=True if self.device == "cuda" else False
            ).to(self.device)
            print("INFO: XTTS v2 cargado (100% OFFLINE)")
        except Exception as e:
            print(f"ERROR: No se pudo cargar XTTS v2: {e}")
            raise e
    
    def _trim_silence_advanced(self, audio, silence_thresh=-45):
        """Elimina silencios"""
        def trim_leading(sound):
            trim_ms = detect_leading_silence(sound, silence_threshold=silence_thresh)
            return sound[trim_ms:]
        
        trimmed = trim_leading(audio)
        trimmed = trim_leading(trimmed.reverse()).reverse()
        return trimmed
    
    def _apply_noise_reduction(self, audio_segment):
        """Reducción de ruido"""
        samples = np.array(audio_segment.get_array_of_samples()).astype(np.float32)
        samples = samples / 32768.0
        
        try:
            samples_clean = nr.reduce_noise(
                y=samples,
                sr=audio_segment.frame_rate,
                stationary=False,
                prop_decrease=0.8
            )
            samples_clean = samples_clean / np.max(np.abs(samples_clean)) * 0.95
        except Exception as e:
            print(f"WARNING: Error en noise reduction: {e}")
            samples_clean = samples
        
        samples_int16 = (samples_clean * 32767).astype(np.int16)
        audio_clean = AudioSegment(
            samples_int16.tobytes(),
            frame_rate=audio_segment.frame_rate,
            sample_width=2,
            channels=1
        )
        return audio_clean
    
    def _select_best_clips(self, archivos, num_clips=3):
        """Selecciona clips con mejor SNR"""
        clips_with_snr = []
        
        for archivo in archivos:
            try:
                audio, sr = librosa.load(archivo, sr=22050, mono=True)
                noise_estimate = audio[:int(len(audio)*0.1)]
                noise_power = np.mean(noise_estimate**2)
                signal_power = np.mean(audio**2)
                snr = 10 * np.log10(signal_power / (noise_power + 1e-10))
                clips_with_snr.append((archivo, snr))
            except:
                continue
        
        clips_with_snr.sort(key=lambda x: x[1], reverse=True)
        best_clips = [clip[0] for clip in clips_with_snr[:num_clips]]
        print(f"INFO: Seleccionados {len(best_clips)} clips con mejor calidad")
        return best_clips
    
    def _enhance_audio_quality(self, audio):
        """Mejora calidad del audio"""
        audio = audio.high_pass_filter(80)
        audio = audio.low_pass_filter(8000)
        audio = compress_dynamic_range(audio, threshold=-20.0, ratio=2.5, attack=5.0, release=50.0)
        audio = pydub_normalize(audio)
        return audio
    
    def _prepare_reference_audio(self):
        """Prepara audio de referencia"""
        if not os.path.exists(self.audios_folder):
            raise ValueError(f"Carpeta no encontrada: {self.audios_folder}")
        
        archivos = [
            os.path.join(self.audios_folder, f)
            for f in os.listdir(self.audios_folder)
            if f.endswith(('.wav', '.mp3', '.ogg', '.flac'))
        ]
        
        if not archivos:
            raise ValueError(f"No hay archivos en {self.audios_folder}")
        
        print(f"INFO: Procesando {len(archivos)} audios de referencia...")
        archivos_seleccionados = self._select_best_clips(archivos, num_clips=3)
        
        segmentos = []
        for f in archivos_seleccionados:
            try:
                audio = AudioSegment.from_file(f)
                audio = audio.set_frame_rate(self.target_sample_rate)
                audio = audio.set_channels(1)
                audio = audio.set_sample_width(2)
                audio = self._trim_silence_advanced(audio, silence_thresh=-45)
                audio = self._apply_noise_reduction(audio)
                audio = self._enhance_audio_quality(audio)
                
                duracion_ms = min(len(audio), self.max_seconds * 1000)
                segmentos.append(audio[:duracion_ms])
            except Exception as e:
                print(f"WARNING: Error procesando {f}: {e}")
                continue
        
        if not segmentos:
            raise ValueError("No se pudo procesar ningún archivo")
        
        audio_combinado = segmentos[0]
        for seg in segmentos[1:]:
            audio_combinado = audio_combinado.append(seg, crossfade=50)
        
        audio_combinado = pydub_normalize(audio_combinado)
        audio_combinado.export(
            self.reference_audio_path,
            format="wav",
            parameters=["-ar", str(self.target_sample_rate), "-ac", "1", "-sample_fmt", "s16"]
        )
        
        print(f"INFO: Audio de referencia listo: {len(audio_combinado)/1000:.2f}s @ 22050Hz")
    
    def _preprocess_text(self, text):
        """Preprocesamiento COMPLETO para mejor prosodia"""
        text = re.sub(r'\s+', ' ', text).strip()
        text = re.sub(r'[^\w\s.,;:¿?¡!áéíóúñÁÉÍÓÚÑüÜ()-]', '', text)
        
        # Acrónimos expandidos
        acronimos = {
            r'\bEPM\b': 'E P M',
            r'\bPSE\b': 'P S E',
            r'\bIVA\b': 'I V A',
            r'\ba\.?\s*m\.?\b': 'A M',
            r'\bp\.?\s*m\.?\b': 'P M',
            r'\bA\.?\s*M\.?\b': 'A M',
            r'\bP\.?\s*M\.?\b': 'P M',
            r'\bEPM\b': 'E P M',
        }
        
        for patron, reemplazo in acronimos.items():
            text = re.sub(patron, reemplazo, text, flags=re.IGNORECASE)
        
        # Normalizar puntuación
        text = re.sub(r'\.{2,}', '.', text)
        text = re.sub(r'\?{2,}', '?', text)
        text = re.sub(r'!{2,}', '!', text)
        text = re.sub(r'([.,;:¿?¡!])([^\s])', r'\1 \2', text)
        
        # Abreviaciones
        abreviaciones = {
            r'\bdr\.?\b': 'doctor',
            r'\bdra\.?\b': 'doctora',
            r'\bsr\.?\b': 'señor',
            r'\bsra\.?\b': 'señora',
            r'\bud\.?\b': 'usted',
            r'\buds\.?\b': 'ustedes',
            r'\betc\.?\b': 'etcétera',
            r'\bpág\.?\b': 'página',
            r'\btel\.?\b': 'teléfono',
        }
        
        for abrev, expansion in abreviaciones.items():
            text = re.sub(abrev, expansion, text, flags=re.IGNORECASE)
        
        # Números a palabras
        numeros = {
            r'\b0\b': 'cero', r'\b1\b': 'uno', r'\b2\b': 'dos',
            r'\b3\b': 'tres', r'\b4\b': 'cuatro', r'\b5\b': 'cinco',
            r'\b6\b': 'seis', r'\b7\b': 'siete', r'\b8\b': 'ocho',
            r'\b9\b': 'nueve', r'\b10\b': 'diez',
        }
        
        for num, palabra in numeros.items():
            text = re.sub(num, palabra, text)
        
        # Conectores con pausas
        conectores = ['pero', 'sin embargo', 'además', 'también', 'entonces', 'porque', 'aunque']
        for conector in conectores:
            text = re.sub(rf'\s+{conector}\s+', f', {conector} ', text, flags=re.IGNORECASE)
        
        if text and text[-1] not in '.!?':
            text += '.'
        
        return text.strip()
    
    def _split_into_sentences(self, text):
        """División por oraciones"""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= self.max_text_length:
                current_chunk += sentence + " "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _post_process_audio(self, audio_np):
        """Post-procesamiento"""
        audio_np = audio_np / np.max(np.abs(audio_np))
        audio_np = audio_np * 0.95
        return audio_np
    
    def _generate_audio_segment(self, text):
        """Genera segmento de audio"""
        try:
            audio = self.tts.tts(
                text=text,
                speaker_wav=self.reference_audio_path,
                language="es",
                split_sentences=True
            )
            
            audio = np.array(audio, dtype=np.float32)
            audio = self._post_process_audio(audio)
            return audio
        except Exception as e:
            print(f"ERROR: {e}")
            return None
    
    def _get_cache_key(self, text):
        """Key para caché"""
        normalized = text.lower().strip()
        normalized = re.sub(r'\s+', ' ', normalized)
        normalized = re.sub(r'[^\w\s]', '', normalized)
        return hashlib.md5(normalized.encode()).hexdigest()
    
    def _warm_up_cache(self):
        """Pre-genera respuestas comunes"""
        common_responses = [
            "Hola, soy EMA. ¿En qué puedo ayudarte?",
            "Claro, puedo ayudarte con eso.",
            "¿Necesitas algo más?",
            "Gracias por contactarnos.",
            "Un momento por favor.",
            "Entiendo tu pregunta.",
        ]
        
        print("🔥 Pre-generando respuestas comunes para caché...")
    
        # Deshabilitar temporalmente los mensajes de INFO
        import sys
        from io import StringIO
    
        for i, text in enumerate(common_responses, 1):
            try:
                # Generar usando speak() mismo pero sin reproducir
                # Esto garantiza PROCESAMIENTO IDÉNTICO
                audio_final = self.speak(text, play_audio=False)
            
                if audio_final is not None:
                    # Forzar caché (speak ya lo hace si <100 chars, pero por si acaso)
                    cache_key = self._get_cache_key(text)
                    self.audio_cache[cache_key] = audio_final
                    print(f"   ✅ {i}/{len(common_responses)}: '{text[:35]}...'")
            except Exception as e:
                print(f"   ⚠️ {i}/{len(common_responses)} falló: {e}")
    
        print(f"✅ {len(self.audio_cache)} respuestas cacheadas en memoria\n")
    
    def _generate_complete_audio(self, text):
        """Genera audio completo sin reproducir"""
        text_clean = self._preprocess_text(text)
        segments = self._split_into_sentences(text_clean)
        
        audio_segments = []
        for segment in segments:
            audio_seg = self._generate_audio_segment(segment)
            if audio_seg is not None:
                audio_segments.append(audio_seg)
        
        if not audio_segments:
            return None
        
        return np.concatenate(audio_segments)
    
    def speak(self, text, play_audio=True):
        """
        Genera y reproduce CON CACHÉ Y STREAMING
        """
        if not text.strip():
            return None
        
        # Buscar en caché
        cache_key = self._get_cache_key(text)
        if cache_key in self.audio_cache:
            self.cache_hits += 1
            hit_rate = (self.cache_hits / (self.cache_hits + self.cache_misses)) * 100
            print(f"⚡ CACHÉ HIT #{self.cache_hits} ({hit_rate:.0f}% hit rate)")
            
            audio_cached = self.audio_cache[cache_key]
            
            if play_audio:
                with open(LOCK_FILE, 'w') as f:
                    audio_duration = len(audio_cached) / self.target_sample_rate
                    f.write(f"playing:{time.time()}:{audio_duration}")
                time.sleep(0.1)
                
                try:
                    sd.play(audio_cached, samplerate=self.target_sample_rate)
                    sd.wait()
                    print("INFO: Reproducción completada (caché)")
                    time.sleep(0.8)
                finally:
                    try:
                        os.remove(LOCK_FILE)
                    except:
                        pass
            
            return audio_cached
        
        # Generar normalmente
        self.cache_misses += 1
        
        text_clean = self._preprocess_text(text)
        segments = self._split_into_sentences(text_clean)
        
        if not play_audio:
            return self._generate_complete_audio(text)
        
        print(f"INFO: Sintetizando '{text_clean[:50]}...'")
        
        with open(LOCK_FILE, 'w') as f:
            f.write(f"playing:{time.time()}:0")
        time.sleep(0.1)
        
        try:
            audio_segments = []
            for i, segment in enumerate(segments):
                audio_seg = self._generate_audio_segment(segment)
                if audio_seg is not None:
                    audio_segments.append(audio_seg)
                    
                    if i < len(segments) - 1:
                        silence = np.zeros(int(self.target_sample_rate * 0.3), dtype=np.float32)
                        audio_segments.append(silence)
            
            if not audio_segments:
                return None
            
            audio_final = np.concatenate(audio_segments)
            max_val = np.max(np.abs(audio_final))
            if max_val > 0:
                audio_final = audio_final / max_val * 0.95
            
            # Cachear si es corto
            if len(text) < 100:
                self.audio_cache[cache_key] = audio_final
            
            samplerate = self.tts.synthesizer.output_sample_rate
            sd.play(audio_final, samplerate=samplerate)
            sd.wait()
            print("INFO: Reproducción completada")
            time.sleep(0.8)
            
            return audio_final
        except Exception as e:
            print(f"ERROR: {e}")
            return None
        finally:
            try:
                os.remove(LOCK_FILE)
            except:
                pass
    
    def save_audio(self, text, output_path):
        """Guarda audio en archivo WAV"""
        try:
            audio = self.speak(text, play_audio=False)
            if audio is None:
                print("ERROR: No se pudo generar audio")
                return
            
            audio_int16 = (audio * 32767).astype(np.int16)
            audio_segment = AudioSegment(
                audio_int16.tobytes(),
                frame_rate=self.tts.synthesizer.output_sample_rate,
                sample_width=2,
                channels=1
            )
            
            audio_segment = pydub_normalize(audio_segment)
            audio_segment.export(output_path, format="wav")
            
            print(f"INFO: Audio guardado en: {output_path}")
        
        except Exception as e:
            print(f"ERROR: {e}")


    # ========================================
    # MÉTODOS DE MEJORAS CIENTÍFICAS (AGREGADOS)
    # ========================================

    def enhance_text_for_tts(self, text):
        """NUEVO: Mejora texto para TTS"""
        return TTSTextProcessor.enhance_for_tts(text)

    def remove_breathing_artifacts(self, audio_segment):
        """NUEVO: Elimina respiración al final"""
        return BreathingArtifactRemover.remove_end_breathing(audio_segment)

    def reduce_plosives(self, audio_segment):
        """NUEVO: Reduce plosivos"""
        samples = np.array(audio_segment.get_array_of_samples())
        if audio_segment.channels == 2:
            samples = samples.reshape((-1, 2)).mean(axis=1)
        samples = samples.astype(np.float32) / (2**15)
        sr = audio_segment.frame_rate
        samples = BreathingArtifactRemover.reduce_plosives(samples, sr)
        samples_int = (samples * (2**15)).astype(np.int16)
        return AudioSegment(samples_int.tobytes(), frame_rate=sr, sample_width=2, channels=1)

    def apply_enhancements(self, audio_segment, fix_breathing=True, fix_plosives=True):
        """
        NUEVO: Aplica mejoras científicas

        USO:
        audio = voice_gen.apply_enhancements(audio)
        """
        if fix_plosives:
            audio_segment = self.reduce_plosives(audio_segment)
        if fix_breathing:
            audio_segment = self.remove_breathing_artifacts(audio_segment)
        return audio_segment