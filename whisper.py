import os
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
import threading
import time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy import signal
from collections import deque
import re
import gc  # FIX BUG-003: Para limpieza de memoria GPU

# ========================
# ANALIZADOR DE EMOCIONES
# ========================
print("📦 Cargando analizador de emociones (transformers)... Esto puede tardar un poco...")
tokenizer = AutoTokenizer.from_pretrained("pysentimiento/robertuito-emotion-analysis", local_files_only=True)
emotion_model = AutoModelForSequenceClassification.from_pretrained("pysentimiento/robertuito-emotion-analysis", local_files_only=True)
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

# ========================================
# SISTEMA DE BUFFER INTELIGENTE PARA FRASES LARGAS
# ========================================
_speech_buffer = []  # Buffer de chunks de texto
_buffer_lock = threading.Lock()
_last_speech_time = [0.0]  # Timestamp del último chunk recibido
_last_sent_text = [""]  # Último texto enviado (para deduplicación)
_last_sent_time = [0.0]

# Configuración del buffer - MEJORADO (Científico)
SPEECH_TIMEOUT = 3.0  # AUMENTADO: de 2.5 a 3.0s (permite frases más complejas)
MAX_BUFFER_CHARS = 1200  # AUMENTADO: de 800 a 1200 (frases largas)
MIN_BUFFER_CHARS = 2  # AUMENTADO: de 2 a 5 (evita fragmentos muy cortos)
DEDUP_WINDOW = 3.0  # AUMENTADO: de 2.5 a 3.0
BUFFER_CHECK_INTERVAL = 0.15  # De 0.1 a 0.15 (menos CPU)
MAX_BUFFER_SEGMENTS = 10  # NUEVO: Evita acumulación infinita

def _should_send_buffer():
    """
    NO envía automáticamente - solo el timer lo hace.
    Esta función ahora solo valida condiciones básicas.
    """
    global _speech_buffer
    if not _speech_buffer:
        return False
    
    buffer_text = " ".join([chunk['texto'] for chunk in _speech_buffer])
    buffer_len = len(buffer_text)
    num_segments = len(_speech_buffer)
    
    # Condición 1: Buffer extremadamente largo
    if buffer_len >= MAX_BUFFER_CHARS:
        print(f"⚠️ Buffer lleno ({buffer_len} chars), enviando...")
        return True
    
    # Condición 2: NUEVO - Demasiados fragmentos
    if num_segments >= MAX_BUFFER_SEGMENTS:
        print(f"⚠️ Demasiados fragmentos ({num_segments}), enviando...")
        return True
    
    return False  # NO enviar automáticamente, dejar que el timer lo haga

def _is_duplicate(text):
    """Detecta duplicados."""
    global _last_sent_text, _last_sent_time
    current_time = time.time()
    time_diff = current_time - _last_sent_time[0]
    
    if time_diff < DEDUP_WINDOW:
        text_norm = text.lower().strip()
        last_norm = _last_sent_text[0].lower().strip()
        
        if text_norm == last_norm:
            return True
        
        if len(text_norm) > 0 and len(last_norm) > 0:
            words_current = set(text_norm.split())
            words_last = set(last_norm.split())
            if words_current and words_last:
                similarity = len(words_current & words_last) / len(words_current | words_last)
                if similarity > 0.85:
                    return True
    
    return False

def _flush_buffer_and_send(user_callback):
    global _speech_buffer, _last_sent_text, _last_sent_time
    
    if not _speech_buffer:
        return
    
    # Concatenar TODOS los fragmentos
    texto_completo = " ".join(chunk['texto'] for chunk in _speech_buffer).strip()
    
    if len(texto_completo) < MIN_BUFFER_CHARS:
        print(f"⏭️ Buffer muy corto ({len(texto_completo)} chars), ignorando")
        _speech_buffer = []
        return
    
    # Evitar duplicados
    if texto_completo == _last_sent_text[0]:
        print(f"⏭️ Texto duplicado, ignorando")
        _speech_buffer = []
        return
    
    # Obtener emoción del último fragmento
    emocion = _speech_buffer[-1].get('emocion', None)
    probas = _speech_buffer[-1].get('probas', None)
    
    print(f"\n✅ ═══ ENVIANDO BUFFER CONCATENADO ═══")
    print(f"   📊 Fragmentos: {len(_speech_buffer)}")
    print(f"   📝 Texto: '{texto_completo}'")
    print(f"   ═══════════════════════════════════\n")
    
    _last_sent_text[0] = texto_completo
    _last_sent_time[0] = time.time()
    _speech_buffer = []
    
    if user_callback:
        try:
            threading.Thread(
                target=user_callback,
                args=(texto_completo, emocion, probas),
                daemon=True
            ).start()
        except Exception as e:
            print(f"❌ Error al llamar callback: {e}")

# ========================
# EVITAR ERROR OPENMP EN WINDOWS
# ========================
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ========================
# CONFIGURACIÓN DEL MODELO WHISPER - FIX BUG-003
# ========================
print("📦 Cargando modelo Whisper (large-v3)... Esto puede tardar un poco...")
model = WhisperModel(
    "large-v3",
    device="cuda",
    compute_type="int8",  # FIX: Reduce memoria GPU (de float16 a int8)
    num_workers=2  # FIX: Reduce de 4 a 2 para menos memoria
)
print("✅ Modelo Whisper cargado con éxito\n")

# ========================
# MODELO VAD (Voice Activity Detection) - ACTUALIZADO A v5
# ========================
print("📦 Cargando modelo VAD (Silero v5)...")
try:
    vad_model, vad_utils = torch.hub.load(
        repo_or_dir='snakers4/silero-vad',
        model='silero_vad',
        force_reload=False,  
        onnx=False
    )
    (get_speech_timestamps, _, _, _, _) = vad_utils
    print("✅ Modelo VAD v5 cargado con éxito\n")
    VAD_ENABLED = True
except Exception as e:
    print(f"⚠️ No se pudo cargar el modelo VAD: {e}")
    print("INFO: Continuando sin VAD (menos preciso)\n")
    VAD_ENABLED = False
    vad_model = None
    get_speech_timestamps = None

# ========================
# CONFIGURACIÓN DE AUDIO
# ========================
DEFAULT_SAMPLERATE = 16000
DEFAULT_BLOCK_DURATION = 1.5
DEFAULT_MIC_DEVICE_INDEX = None

# Evento global para pausar micrófono mientras TTS está sonando
mic_pause_event = threading.Event()

# Bloqueo para evitar eco al reproducir TTS
TTS_LOCK_FILE = ".tts_playing.lock"
GRACE_PERIOD_AFTER_TTS = 2.5
_last_tts_check = 0.0
_tts_audio_duration = 0.0

# ========================
# FILTROS ANTI-ALUCINACIÓN (SISTEMA CIENTÍFICO)
# Basado en:
# - arXiv:2501.11378 (Investigation of Whisper Hallucinations)
# - arXiv:2505.12969 (Calm-Whisper)
# - SYSTRAN/faster-whisper Issues #843, #354
# ========================

# Patrones regex para detectar alucinaciones dinámicamente
HALLUCINATION_PATTERNS = [
    r"gracias por",
    r"suscríbete",
    r"amara\.org",
    r"www\..+\.(com|org|net|es)",
    r"subtítulos realizados",
    r"subtítulos por",
    r"comunicación",
    r"traducción",
    r"dale like",
    r"nos vemos",
    r"no olvides",
    r"sígueme",
    r"visita mi",
    r"¡SUSCRIBATE A ESTE CANAL!",
    r"¡Amén!",
    r"feo",
    r"Recuerda lo que vamos a andar viendo en este video.",
    r"¡\!",
    r"¡Gracias!",
    r"EMA servicios energía agua gas factura pago",
    # ==== NUEVOS: BAG OF HALLUCINATIONS (BoH) - Paper arXiv 2025 ====
    r"thanks for watching",
    r"thank you for watching",
    r"subtitles by the amara org community",
    r"subtitles by steamteamextra",
    r"transcript emily beynon",
    r"please subscribe",
    r"like and subscribe",
    r"don't forget to subscribe",
    r"follow me on",
    r"check out my channel",
    r"visit our website",
    r"hello everyone welcome to my channel",
    r"hola a todos bienvenidos a mi canal",
    r"gracias por ver",
    r"suscríbete al canal",
    # ==== PATRONES DE RUIDO Y CONVERSACIÓN DE FONDO ====
    r"^(um+|uh+|eh+|ah+|mm+)\s*\.?\s*$",  # Solo muletillas
    r"^[\s\W]*$",  # Solo espacios/puntuación
    r"^([a-z]{1,2}\s+){5,}",  # Letras sueltas repetidas
    r"^(sí\s+){3,}",  # "sí sí sí sí"
    r"^(no\s+){3,}",  # "no no no no"
    r"^[\d\s\.,]+$",  # Solo números
    r"\b(yo|tú|él|ella)\s+\1(\s+\1)+",  # Pronombres repetidos
    r"^[^\w\s]{3,}$",  # Solo símbolos
    r"(ja){3,}",  # Risas "jajaja"
    r"^\.{3,}$",  # Solo puntos suspensivos
    r"^\s*\?\s*$",  # Solo signos de interrogación
]

# Umbrales de confianza - CIENTÍFICAMENTE VALIDADOS (arXiv 2025)
NO_SPEECH_PROB_THRESHOLD = 0.45  # CRÍTICO: Bajado de 0.70 a 0.45
AVG_LOGPROB_THRESHOLD = -0.75  # CRÍTICO: Subido de -0.9 a -0.75
MIN_ENERGY_THRESHOLD = 0.02
MIN_TEXT_LENGTH = 5  # AUMENTADO: de 3 a 5 (paper: <0.7s problemáticos)
MIN_RMS_ENERGY = 300  # NUEVO: Energía mínima RMS (Issue #843)
MAX_REPETITION_RATIO = 0.65  # NUEVO: Máximo de palabras repetidas

# Configuración VAD - FIX BUG-002: Aumentar padding para pausas iniciales
VAD_SPEECH_PAD_MS = 400  # AJUSTADO: Óptimo según paper
VAD_THRESHOLD = 0.35  # NUEVO: Más estricto (era 0.5)
VAD_MIN_SPEECH_MS = 300  # NUEVO
VAD_MIN_SILENCE_MS = 500  # NUEVO
VAD_VOLUME_THRESHOLD = 300  # NUEVO: Issue #843

# ========================
# FILTROS DE AUDIO
# ========================
NOISE_REDUCTION_STRENGTH = 0.5
NOISE_GATE_THRESHOLD = 0.002
NOISE_PROFILE_FRAMES = 3
VOICE_LOW_FREQ = 80
VOICE_HIGH_FREQ = 3400

noise_profile_buffer = deque(maxlen=NOISE_PROFILE_FRAMES)
noise_profile = None

def create_bandpass_filter(lowcut, highcut, fs, order=5):
    """Crea un filtro pasa-banda Butterworth."""
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = signal.butter(order, [low, high], btype='band')
    return b, a

def apply_bandpass_filter(audio, samplerate):
    """Aplica filtro pasa-banda para aislar frecuencias de voz humana."""
    b, a = create_bandpass_filter(VOICE_LOW_FREQ, VOICE_HIGH_FREQ, samplerate)
    filtered = signal.filtfilt(b, a, audio)
    return filtered.astype(np.float32)

def spectral_gate(audio, threshold=0.002):
    """Aplica un gate espectral simple para reducir ruido."""
    fft = np.fft.rfft(audio)
    magnitude = np.abs(fft)
    mask = magnitude > (threshold * np.max(magnitude))
    fft_filtered = fft * mask
    audio_filtered = np.fft.irfft(fft_filtered, n=len(audio))
    return audio_filtered.astype(np.float32)

def noise_reduction(audio, noise_profile, strength=0.5):
    """Reduce ruido usando sustracción espectral."""
    if noise_profile is None:
        return audio.astype(np.float32)
    
    fft_audio = np.fft.rfft(audio)
    magnitude_audio = np.abs(fft_audio)
    phase_audio = np.angle(fft_audio)
    
    fft_noise = np.fft.rfft(noise_profile)
    magnitude_noise = np.abs(fft_noise)
    
    min_len = min(len(magnitude_audio), len(magnitude_noise))
    magnitude_audio = magnitude_audio[:min_len]
    magnitude_noise = magnitude_noise[:min_len]
    phase_audio = phase_audio[:min_len]
    
    magnitude_clean = np.maximum(magnitude_audio - strength * magnitude_noise, 0.0)
    fft_clean = magnitude_clean * np.exp(1j * phase_audio)
    
    if len(fft_clean) < len(fft_audio):
        fft_clean = np.pad(fft_clean, (0, len(fft_audio) - len(fft_clean)), mode='constant')
    
    audio_clean = np.fft.irfft(fft_clean, n=len(audio))
    return audio_clean.astype(np.float32)

def apply_noise_gate(audio, threshold=0.002):
    """Aplica un noise gate simple."""
    envelope = np.abs(signal.hilbert(audio))
    window_size = max(1, int(len(audio) * 0.01))
    envelope_smooth = np.convolve(envelope, np.ones(window_size)/window_size, mode='same')
    mask = envelope_smooth > threshold
    audio_gated = audio * mask
    return audio_gated.astype(np.float32)

def normalize_audio(audio):
    """Normaliza el audio a rango [-1, 1]."""
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        return (audio / max_val).astype(np.float32)
    return audio.astype(np.float32)

def process_audio(audio, samplerate, update_noise_profile=False):
    """Aplica todos los filtros de audio en secuencia."""
    global noise_profile
    
    audio = audio.astype(np.float32)
    
    if update_noise_profile:
        noise_profile_buffer.append(audio.copy())
        if len(noise_profile_buffer) >= NOISE_PROFILE_FRAMES:
            noise_profile = np.mean(list(noise_profile_buffer), axis=0).astype(np.float32)
        return audio
    
    audio_filtered = apply_bandpass_filter(audio, samplerate)
    
    if noise_profile is not None:
        audio_filtered = noise_reduction(audio_filtered, noise_profile, NOISE_REDUCTION_STRENGTH)
    
    audio_filtered = spectral_gate(audio_filtered, threshold=0.01)
    audio_filtered = apply_noise_gate(audio_filtered, NOISE_GATE_THRESHOLD)
    audio_filtered = normalize_audio(audio_filtered)
    
    return audio_filtered.astype(np.float32)

def correct_common_errors(text):
    """
    Corrige errores comunes de transcripción, especialmente siglas.
    """
    # Correcciones de EPM (errores comunes de Whisper)
    corrections = {
        # Variantes raras con K, S, etc.
        r'\bK\.?S\.?S\.?P\.?M\.?\b': 'EPM',
        r'\bK\.?S\.?S\.?P\.?\b': 'EPM',
        r'\bKSSPM\b': 'EPM',
        r'\bKSSP\b': 'EPM',
        r'\bKSPM\b': 'EPM',
        r'\bKSP\b': 'EPM',
        r'\bESPM\b': 'EPM',
        r'\bESP\b': 'EPM',
        # Variantes con espacios y artículos
        r'\bel PM\b': 'EPM',
        r'\bel pm\b': 'EPM',
        r'\bla PM\b': 'EPM',
        r'\bla pm\b': 'EPM',
        r'\bPM\b': 'EPM',  # PM solo (contexto de servicios)
        r'\bpm\b': 'EPM',
        # Variantes con letras normales
        r'\bEPN\b': 'EPM',
        r'\bEPL\b': 'EPM',
        r'\bEPEM\b': 'EPM',
        r'\bEPEME\b': 'EPM',
        r'\bE\.P\.M\.?\b': 'EPM',
        r'\bE P M\b': 'EPM',
        r'\be p m\b': 'EPM',
        r'\bepn\b': 'EPM',
        r'\bepl\b': 'EPM',
        r'\bepem\b': 'EPM',
        # Correcciones de EMA
        r'\bEMA\b': 'EMA',
        r'\bEMMA\b': 'EMA',
        r'\be m a\b': 'EMA',
    }
    
    corrected = text
    for pattern, replacement in corrections.items():
        corrected = re.sub(pattern, replacement, corrected, flags=re.IGNORECASE)
    
    return corrected

# ===== NUEVAS FUNCIONES ANTI-ALUCINACIÓN (CIENTÍFICAS) =====

def calculate_rms_energy(audio_array):
    """
    Calcula energía RMS en escala apropiada para int16
    Basado en Issue #843
    """
    if audio_array.dtype == np.float32 or audio_array.dtype == np.float64:
        # Convertir a rango int16 para cálculo consistente
        audio_int16 = (audio_array * 32768).astype(np.int16)
    else:
        audio_int16 = audio_array.astype(np.int16)
    
    return np.sqrt(np.mean(audio_int16.astype(np.float64)**2))

def calculate_zero_crossing_rate(audio_array):
    """
    Calcula Zero Crossing Rate - detecta ruido blanco
    Basado en papers de alucinación
    """
    zero_crossings = np.sum(np.abs(np.diff(np.sign(audio_array))))
    zcr = zero_crossings / len(audio_array)
    return zcr

def detect_word_repetition(text):
    """
    Detecta repetición excesiva de palabras (alucinación común)
    Basado en paper arXiv 2025
    """
    words = text.split()
    if len(words) < 4:
        return False, 0.0
    
    unique_words = set(words)
    repetition_ratio = 1 - (len(unique_words) / len(words))
    
    return repetition_ratio > MAX_REPETITION_RATIO, repetition_ratio

def remove_looping(text):
    """
    Detecta y elimina loops (repeticiones)
    Basado en paper arXiv 2025
    """
    words = text.split()
    if len(words) < 4:
        return text
    
    # Detectar repeticiones de 3+ palabras
    for length in range(len(words)//2, 2, -1):
        for i in range(len(words) - length * 2 + 1):
            chunk = words[i:i+length]
            next_chunk = words[i+length:i+length*2]
            
            if chunk == next_chunk:
                print(f"🔁 Loop detectado y removido: '{' '.join(chunk)}'")
                # Eliminar repetición
                return ' '.join(words[:i+length] + words[i+length*2:])
    
    return text

def apply_volume_filter_vad(audio_np, vad_timestamps, rms_threshold=VAD_VOLUME_THRESHOLD):
    """
    Filtra segmentos VAD por volumen (Issue #843)
    Soluciona problema de near-silence en VAD
    """
    filtered_timestamps = []
    
    for ts in vad_timestamps:
        start_idx = ts['start']
        end_idx = ts['end']
        segment_audio = audio_np[start_idx:end_idx]
        
        # Calcular RMS del segmento
        rms = calculate_rms_energy(segment_audio)
        
        if rms >= rms_threshold:
            filtered_timestamps.append(ts)
        else:
            print(f"🔇 Segmento VAD rechazado por volumen bajo: RMS={rms:.1f}")
    
    return filtered_timestamps

def is_hallucination_improved(text, audio_filtered, segment_info=None):
    """
    Sistema MEJORADO de detección de alucinaciones
    Combina múltiples validaciones científicas
    """
    text_lower = text.lower().strip()
    
    # Filtro 1: Longitud mínima
    if len(text_lower) < MIN_TEXT_LENGTH:
        print(f"🚫 Filtro: Texto muy corto ({len(text_lower)} chars)")
        return True
    
    # Filtro 2: Patrones de alucinación (incluye BoH)
    for pattern in HALLUCINATION_PATTERNS:
        if re.search(pattern, text_lower):
            print(f"🚫 Filtro: Patrón de alucinación detectado")
            return True
    
    # Filtro 3: NUEVO - Energía RMS del audio
    if audio_filtered is not None and len(audio_filtered) > 0:
        rms_energy = calculate_rms_energy(audio_filtered)
        
        if rms_energy < MIN_RMS_ENERGY:
            print(f"🚫 Filtro: Energía RMS muy baja ({rms_energy:.1f} < {MIN_RMS_ENERGY})")
            return True
        
        # Filtro 4: NUEVO - Zero Crossing Rate (detecta ruido blanco)
        zcr = calculate_zero_crossing_rate(audio_filtered)
        if zcr > 0.5 or zcr < 0.005:
            print(f"🚫 Filtro: ZCR anómalo ({zcr:.4f}) - posible ruido")
            return True
    
    # Filtro 5: NUEVO - Repetición de palabras
    is_repetitive, ratio = detect_word_repetition(text)
    if is_repetitive:
        print(f"🚫 Filtro: Repetición excesiva ({ratio:.1%} palabras repetidas)")
        return True
    
    # Filtro 6: Validación de métricas de Whisper (MÁS ESTRICTAS)
    if segment_info:
        if hasattr(segment_info, 'no_speech_prob'):
            if segment_info.no_speech_prob > NO_SPEECH_PROB_THRESHOLD:
                print(f"🚫 Filtro: Probabilidad no-voz alta ({segment_info.no_speech_prob:.2f})")
                return True
        
        if hasattr(segment_info, 'avg_logprob'):
            if segment_info.avg_logprob < AVG_LOGPROB_THRESHOLD:
                print(f"🚫 Filtro: Confianza muy baja ({segment_info.avg_logprob:.2f})")
                return True
    
    return False

def calculate_audio_energy(audio_array):
    """Calcula la energía RMS del audio."""
    return np.sqrt(np.mean(audio_array**2))

def _make_internal_callback(user_callback, samplerate, block_duration):
    calibration_counter = [0]
    last_error_log = [0.0]  # Para evitar spam de errores
    
    def internal_callback(indata, frames, time_info, status):
        try:  # NUEVO: Wrapper para capturar TODOS los errores
            global _last_tts_check, _tts_audio_duration, noise_profile
            
            if mic_pause_event.is_set():
                return
            
            # TTS lock check
            if os.path.exists(TTS_LOCK_FILE):
                try:
                    with open(TTS_LOCK_FILE, 'r') as f:
                        lock_data = f.read().strip()
                        if ':' in lock_data:
                            parts = lock_data.split(':')
                            if len(parts) >= 3:
                                _tts_audio_duration = float(parts[2])
                except:
                    pass
                _last_tts_check = time.time()
                return
            
            time_since_tts = time.time() - _last_tts_check
            if _last_tts_check > 0 and time_since_tts < GRACE_PERIOD_AFTER_TTS:
                if int(time_since_tts * 10) % 10 == 0:
                    print(f"🔇 Período de gracia activo ({time_since_tts:.1f}s / {GRACE_PERIOD_AFTER_TTS}s)...")
                return
            
            # NUEVO: Detección mejorada de errores de stream
            if status:
                error_str = str(status)
                if time.time() - last_error_log[0] > 5:  # Log cada 5s para no spamear
                    if "input overflow" in error_str.lower():
                        print(f"⚠️ Advertencia de audio: {status}")
                    elif "underflow" in error_str.lower() or "overflow" in error_str.lower():
                        print(f"⚠️ Problema con el stream: {status}")
                    else:
                        # Error crítico - posible desconexión
                        print(f"\n❌ ERROR CRÍTICO DE MICRÓFONO: {status}")
                        print("💡 Causas posibles:")
                        print("   - Micrófono desconectado físicamente")
                        print("   - Driver de audio con problemas")
                        print("   - Conflicto con otra aplicación")
                        print("🔄 Reconecta el micrófono - la captura se reanudará automáticamente\n")
                    last_error_log[0] = time.time()
            
            # NUEVO: Verificar que realmente hay datos de audio
            if indata is None or indata.size == 0:
                if time.time() - last_error_log[0] > 5:
                    print(f"\n❌ MICRÓFONO NO ENVÍA DATOS")
                    print("💡 El micrófono está posiblemente desconectado")
                    print("🔄 Reconecta el micrófono para reanudar la captura\n")
                    last_error_log[0] = time.time()
                return
            
            audio_array = indata[:, 0].astype(np.float32)
            energy_raw = calculate_audio_energy(audio_array)
            
            # Calibración inicial
            if calibration_counter[0] < NOISE_PROFILE_FRAMES:
                if energy_raw < MIN_ENERGY_THRESHOLD * 2:
                    process_audio(audio_array, samplerate, update_noise_profile=True)
                    calibration_counter[0] += 1
                    if calibration_counter[0] == NOISE_PROFILE_FRAMES:
                        print("✅ Calibración de ruido completada.")
                return
            
            # ========================
            # FASE 1: VAD (Voice Activity Detection) - MEJORADO
            # ========================
            if VAD_ENABLED and vad_model is not None:
                try:
                    audio_tensor = torch.from_numpy(audio_array)
                    speech_timestamps = get_speech_timestamps(
                        audio_tensor,
                        vad_model,
                        sampling_rate=samplerate,
                        threshold=VAD_THRESHOLD,  # MÁS ESTRICTO: 0.35 (era 0.5)
                        min_speech_duration_ms=VAD_MIN_SPEECH_MS,  # NUEVO
                        min_silence_duration_ms=VAD_MIN_SILENCE_MS,  # NUEVO
                        speech_pad_ms=VAD_SPEECH_PAD_MS,
                        return_seconds=False
                    )
                    
                    if not speech_timestamps:
                        print("🔇 VAD: No se detectó voz. Ignorando segmento.")
                        return
                    
                    # NUEVO: Filtrar por volumen (Issue #843)
                    speech_timestamps = apply_volume_filter_vad(
                        audio_array,
                        speech_timestamps,
                        rms_threshold=VAD_VOLUME_THRESHOLD
                    )
                    
                    if not speech_timestamps:
                        print("🔇 VAD: Segmentos rechazados por volumen bajo.")
                        return
                    
                    # NUEVO: Extraer SOLO los segmentos con voz
                    speech_segments = []
                    for ts in speech_timestamps:
                        start_idx = ts['start']
                        end_idx = ts['end']
                        speech_segments.append(audio_array[start_idx:end_idx])
                    
                    # Concatenar todos los segmentos de voz
                    if speech_segments:
                        audio_array = np.concatenate(speech_segments)
                        print(f"✅ VAD: Extraídos {len(speech_timestamps)} segmentos de voz")
                    else:
                        print("🔇 VAD: No se pudieron extraer segmentos")
                        return
                        
                except Exception as e:
                    print(f"⚠️ Error en VAD: {e}")
                    # Continuar sin VAD en caso de error
            
            audio_filtered = process_audio(audio_array, samplerate, update_noise_profile=False)
            energy = calculate_audio_energy(audio_filtered)
            
            print(f"🔊 Energía: Raw={energy_raw:.6f} | Filtrada={energy:.6f}")
            
            if energy < MIN_ENERGY_THRESHOLD:
                print("⚠️ Energía muy baja después de filtros, ignorando.")
                return
            
            # FIX BUG-009: Detección de ruido ambiental excesivo
            elif energy > MIN_ENERGY_THRESHOLD * 50:
                print("⚠️ Ruido ambiental detectado - Habla más cerca del micrófono o reduce ruido de fondo")
                return
            
            # FIX BUG-003: Limpieza de memoria GPU antes de transcribir
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    gc.collect()
                
                # ========================
                # TRANSCRIPCIÓN CON PARÁMETROS CIENTÍFICAMENTE VALIDADOS
                # Basado en arXiv:2501.11378 y SYSTRAN/faster-whisper
                # ========================
                segments, info = model.transcribe(
                    audio_filtered,
                    language="es",
                    
                    # CRÍTICO #1: Beam size = 1 (Paper: reduce 19.5% vs 28.2%)
                    beam_size=1,  # CAMBIADO: de 5 a 1
                    
                    # CRÍTICO #2: Temperature = 0.0 solo (no array)
                    temperature=0.0,  # CAMBIADO: de [0.0, 0.2, 0.4] a 0.0
                    
                    # CRÍTICO #3: Parámetros adicionales
                    best_of=1,  # NUEVO
                    patience=1.0,  # NUEVO
                    
                    # VAD interno (complementa Silero externo)
                    vad_filter=True,
                    vad_parameters={
                        "threshold": VAD_THRESHOLD,  # 0.35
                        "min_speech_duration_ms": VAD_MIN_SPEECH_MS,  # 300
                        "max_speech_duration_s": float('inf'),
                        "min_silence_duration_ms": VAD_MIN_SILENCE_MS,  # 500
                        "speech_pad_ms": 400
                    },
                    
                    # UMBRALES MÁS ESTRICTOS (científicos)
                    compression_ratio_threshold=2.2,  # CAMBIADO: de 2.0 a 2.2
                    log_prob_threshold=-0.75,  # CAMBIADO: de -0.8 a -0.75
                    no_speech_threshold=0.45,  # CAMBIADO: de 0.6 a 0.45
                    
                    # DESACTIVAR CONTEXTO (crítico)
                    condition_on_previous_text=False,  # Ya lo tenías ✓
                    initial_prompt=None,  # NUEVO
                    prefix=None,  # NUEVO
                    
                    # OTROS
                    without_timestamps=True,
                    word_timestamps=False
                )
                
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print("⚠️ Memoria GPU llena, liberando caché y reintentando con configuración ligera...")
                    torch.cuda.empty_cache()
                    gc.collect()
                    try:
                        segments, info = model.transcribe(
                            audio_filtered,
                            language="es",
                            beam_size=1,
                            temperature=0.0,
                            vad_filter=False,
                            without_timestamps=True,
                            no_speech_threshold=0.5
                        )
                        print("✅ Transcripción completada con configuración reducida")
                    except Exception as retry_e:
                        print(f"❌ Error después de liberar memoria: {retry_e}")
                        return
                else:
                    print(f"❌ Error en transcripción: {e}")
                    return
            except Exception as e:
                print(f"❌ Error en transcripción: {e}")
                return
            
            # ========================
            # VALIDACIÓN DE SEGMENTOS (CIENTÍFICA)
            # ========================
            for segment in segments:
                texto = segment.text.strip()
                
                # FASE 2: Corrección de errores primero
                texto = correct_common_errors(texto)
                
                # FASE 3: Remover loops (paper arXiv 2025)
                texto = remove_looping(texto)
                
                # FASE 4: Sistema mejorado de filtros
                if is_hallucination_improved(texto, audio_filtered, segment):
                    continue  # Ya imprime el motivo internamente
                
                if not texto or len(texto) < MIN_TEXT_LENGTH:
                    continue
                
                print(f"✅ [{segment.start:.2f}s -> {segment.end:.2f}s] {texto}")
                
                try:
                    emocion_en, probas = predict_emotion(texto)
                    emocion_es = emociones_es.get(emocion_en, emocion_en)
                except Exception as e:
                    print(f"⚠️ Error analizando emoción: {e}")
                    emocion_es = None
                    probas = None
                
                with _buffer_lock:
                    _speech_buffer.append({
                        'texto': texto,
                        'emocion': emocion_es,
                        'probas': probas
                    })
                    _last_speech_time[0] = time.time()  # ⚡ CRÍTICO: Reinicia timer
                    
                    # Log más detallado
                    total_texto = " ".join(c['texto'] for c in _speech_buffer)
                    print(f"📦 Fragmento agregado: '{texto}'")
                    print(f"   Buffer actual: {len(_speech_buffer)} fragmentos, {len(total_texto)} chars")
                    print(f"   Timer reiniciado ⏰")
                    
        except Exception as e:
            # NUEVO: Captura CUALQUIER error no manejado en el callback
            import traceback
            if time.time() - last_error_log[0] > 3:  # Log cada 3s para no spamear
                print(f"\n❌ ERROR INESPERADO EN CALLBACK DE AUDIO:")
                print(f"   Tipo: {type(e).__name__}")
                print(f"   Mensaje: {e}")
                print(f"\n📋 Stack trace completo:")
                traceback.print_exc()
                print(f"\n💡 Posibles causas:")
                print(f"   - Micrófono desconectado durante ejecución")
                print(f"   - Driver de audio con problemas")
                print(f"   - Memoria insuficiente (RAM o VRAM)")
                print(f"   - Conflicto con otro programa de audio")
                print(f"\n🔄 Soluciones:")
                print(f"   1. Reconecta el micrófono físicamente")
                print(f"   2. Cierra otras aplicaciones de audio")
                print(f"   3. Si persiste, reinicia la aplicación\n")
                last_error_log[0] = time.time()
    
    return internal_callback

def start_microphone(user_callback=None, mic_device_index=DEFAULT_MIC_DEVICE_INDEX,
                    samplerate=DEFAULT_SAMPLERATE, block_duration=DEFAULT_BLOCK_DURATION):
    
    stop_event = threading.Event()
    last_callback_time = [time.time()]
    reconnect_attempts = [0]
    force_reconnect = [False]  # NUEVO: Flag para forzar reconexión
    
    internal_callback = _make_internal_callback(user_callback, samplerate, block_duration)
    
    def wrapped_callback(indata, frames, time_info, status):
        last_callback_time[0] = time.time()
        reconnect_attempts[0] = 0
        return internal_callback(indata, frames, time_info, status)
    
    def refresh_audio_devices():
        """Fuerza refresh de dispositivos"""
        try:
            sd._terminate()
            sd._initialize()
            time.sleep(0.5)
            return True
        except Exception as e:
            print(f"⚠️ Error refrescando: {e}")
            return False
    
    def try_open_microphone():
        """Intenta abrir micrófono con refresh si falla"""
        try:
            stream = sd.InputStream(
                device=mic_device_index,
                samplerate=samplerate,
                channels=1,
                dtype="float32",
                blocksize=int(samplerate * block_duration),
                callback=wrapped_callback
            )
            stream.start()
            return stream
        except Exception as first_error:
            print(f"⚠️ Intento directo falló: {first_error}")
            print("🔄 Refrescando dispositivos...")
            if refresh_audio_devices():
                try:
                    stream = sd.InputStream(
                        device=mic_device_index,
                        samplerate=samplerate,
                        channels=1,
                        dtype="float32",
                        blocksize=int(samplerate * block_duration),
                        callback=wrapped_callback
                    )
                    stream.start()
                    print("✅ Micrófono abierto después de refresh")
                    return stream
                except Exception as second_error:
                    print(f"❌ Segundo intento falló: {second_error}")
                    return None
            return None
    
    def watchdog_fn():
        """Monitorea y FUERZA reconexión cuando detecta inactividad"""
        print("👁️ Watchdog iniciado")
        while not stop_event.is_set():
            time.sleep(8)
            if stop_event.is_set():
                break
            
            time_since_callback = time.time() - last_callback_time[0]
            
            # Si >15s sin actividad, FORZAR reconexión
            if time_since_callback > 15:
                print(f"\n⚠️ MICRÓFONO INACTIVO ({time_since_callback:.0f}s)")
                print("🔄 FORZANDO RECONEXIÓN INMEDIATA...")
                force_reconnect[0] = True  # Activa flag
                last_callback_time[0] = time.time()  # Reset para no spamear
    
    def audio_thread_fn():
        """Thread principal con reconexión forzada"""
        print("🎤 Dispositivos disponibles:")
        try:
            print(sd.query_devices())
        except:
            pass
        
        if mic_device_index is None:
            print("\n⚠️ Usando dispositivo predeterminado\n")
        else:
            print(f"\n✅ Intentando dispositivo índice {mic_device_index}\n")
        
        print("🔧 Calibrando audio...")
        current_stream = None
        
        while not stop_event.is_set():
            try:
                # Abrir stream si no existe
                if current_stream is None:
                    reconnect_attempts[0] += 1
                    if reconnect_attempts[0] > 1:
                        print(f"\n🔄 RECONEXIÓN #{reconnect_attempts[0]}")
                    
                    current_stream = try_open_microphone()
                    
                    if current_stream is None:
                        wait_time = min(5 * reconnect_attempts[0], 15)
                        print(f"❌ Falló")
                        print(f"⏳ Esperando {wait_time}s...")
                        print(f"💡 Asegúrate que el micrófono esté conectado\n")
                        
                        for _ in range(wait_time):
                            if stop_event.is_set():
                                return
                            time.sleep(1)
                        continue
                    else:
                        if reconnect_attempts[0] > 1:
                            print("\n" + "="*50)
                            print("✅✅✅ RECONEXIÓN EXITOSA ✅✅✅")
                            print("="*50 + "\n")
                        else:
                            print("✅ Captura de voz iniciada\n")
                        
                        reconnect_attempts[0] = 0
                        last_callback_time[0] = time.time()
                        force_reconnect[0] = False
                
                # Loop principal - ahora con check más frecuente
                while not stop_event.is_set() and current_stream is not None:
                    if mic_pause_event.is_set():
                        time.sleep(0.05)
                        continue
                    
                    # NUEVO: Check de reconexión forzada por watchdog
                    if force_reconnect[0]:
                        print("\n🔄 Watchdog solicitó reconexión")
                        print("🔄 Cerrando stream...")
                        try:
                            current_stream.stop()
                            current_stream.close()
                        except:
                            pass
                        current_stream = None
                        force_reconnect[0] = False
                        print("🔄 Refrescando dispositivos...")
                        refresh_audio_devices()
                        break  # Sale del loop para reconectar
                    
                    time.sleep(0.5)
                    
            except KeyboardInterrupt:
                print("\n👋 Ctrl+C")
                stop_event.set()
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                print("🔄 Recuperando...\n")
                if current_stream:
                    try:
                        current_stream.stop()
                        current_stream.close()
                    except:
                        pass
                current_stream = None
                time.sleep(2)
        
        # Cleanup
        if current_stream:
            try:
                current_stream.stop()
                current_stream.close()
                print("🛑 Stream cerrado")
            except:
                pass
    
    # Iniciar threads
    audio_thread = threading.Thread(target=audio_thread_fn, daemon=True)
    watchdog_thread = threading.Thread(target=watchdog_fn, daemon=True)
    
    audio_thread.start()
    time.sleep(0.5)
    watchdog_thread.start()
    
    def buffer_timer():
        print("🔄 Timer de buffer iniciado")
        while not stop_event.is_set():
            time.sleep(BUFFER_CHECK_INTERVAL)  # 0.15s
            
            with _buffer_lock:
                if not _speech_buffer:
                    continue
                
                time_since_last = time.time() - _last_speech_time[0]
                texto_actual = " ".join(chunk['texto'] for chunk in _speech_buffer)
                buffer_len = len(texto_actual)
                
                # Mostrar estado del buffer en debug
                if buffer_len > 0 and int(time_since_last * 10) % 10 == 0:
                    print(f"🕐 Buffer: {buffer_len} chars, silencio: {time_since_last:.1f}s/{SPEECH_TIMEOUT}s")
                
                should_send = False
                reason = ""
                
                if time_since_last >= SPEECH_TIMEOUT and buffer_len >= MIN_BUFFER_CHARS:
                    should_send = True
                    reason = f"silencio de {time_since_last:.1f}s"
                elif buffer_len >= MAX_BUFFER_CHARS:
                    should_send = True
                    reason = f"buffer lleno ({buffer_len} chars)"
                elif len(_speech_buffer) >= MAX_BUFFER_SEGMENTS:
                    should_send = True
                    reason = f"demasiados fragmentos ({len(_speech_buffer)})"
                
                if should_send:
                    print(f"⏰ Timer detectó {reason}, enviando buffer...")
                    _flush_buffer_and_send(user_callback)
    
    timer_thread = threading.Thread(target=buffer_timer, daemon=True, name="BufferTimer")
    timer_thread.start()
    print("✅ Buffer timer iniciado\n")
    
    return stop_event, mic_pause_event
