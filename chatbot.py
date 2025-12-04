import random
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import threading
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
import numpy as np
from rivescript import RiveScript
import re
from voz import VoiceGenerator
import torch
import json
from whisper import start_microphone
import gc
import concurrent.futures
from rank_bm25 import BM25Okapi  # NUEVO: pip install rank-bm25
import unicodedata
import nltk

# Descargar punkt si no existe
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("📦 Descargando nltk punkt...")
    nltk.download('punkt', quiet=True)

try:
    from TTS.tts.configs.xtts_config import XttsConfig
except Exception as e:
    print("WARNING: No se pudo importar XttsConfig (TTS):", e)
    XttsConfig = None

# ========================================
# CONFIGURACIÓN CIENTÍFICA (2024-2025)
# ========================================
class MatchingConfig:
    """Configuración basada en investigación reciente"""
    # Thresholds calibrados (NO dinámicos)
    THRESHOLD_EXACT = 0.95
    THRESHOLD_HIGH = 0.80
    THRESHOLD_MEDIUM = 0.70  # Más estricto que tu 0.6
    THRESHOLD_LOW = 0.55
    THRESHOLD_REJECT = 0.55
    
    # Hybrid retrieval weights
    BM25_WEIGHT = 0.4  # 40% keyword
    SEMANTIC_WEIGHT = 0.6  # 60% semantic
    
    # OOS detection (Out-of-Scope)
    OOS_RADIUS_MULTIPLIER = 1.15
    
    # Long text handling
    MAX_CHUNK_LENGTH = 100  # palabras
    MIN_LONG_TEXT_WORDS = 30

CONFIG = MatchingConfig()

# ========================================
# ANTI-FALSE-POSITIVE: NER & OOS Detection
# ========================================
class FalsePositiveFilter:
    """Filtro multi-capa basado en investigación 2024-2025"""

    # Lista científicamente construida de keywords OOS (out-of-scope)
    OOS_KEYWORDS = {
        # Política y gobierno
        'presidente', 'presidenta', 'gobierno', 'gobernador', 'alcalde', 
        'ministro', 'ministra', 'congreso', 'senado', 'camara',
        'diputado', 'partido', 'politico', 'politica', 'eleccion', 'electoral',
        'votacion', 'voto', 'candidato', 'mandato', 'legislador',

        # Geografía y países (cuando no es relevante)
        'pais', 'nacion', 'colombia', 'venezuela', 'peru', 'ecuador',
        'internacional', 'mundial', 'extranjero',

        # Temas personales/privados
        'secreto', 'secreta', 'privado', 'privada', 'oculto', 'escondido',
        'confidencial', 'password', 'clave', 'contrasena',

        # Otros dominios no relacionados
        'receta', 'cocina', 'comida', 'restaurante', 'hotel',
        'viaje', 'turismo', 'vacaciones', 'playa',
        'pelicula', 'serie', 'musica', 'cancion', 'artista'
    }

    # Palabras que SÍ son válidas (whitelist)
    VALID_ENTITIES = {
        'epm', 'ema', 'factura', 'saldo', 'pago', 'energia', 'agua', 'gas',
        'medicion', 'contador', 'consumo', 'recibo', 'medellin'
    }

    @staticmethod
    def contains_oos_keywords(text_normalized):
        """Detecta si hay keywords OOS en el texto"""
        words = set(text_normalized.split())
        oos_found = words & FalsePositiveFilter.OOS_KEYWORDS
        return oos_found

    @staticmethod
    def word_overlap_ratio(query_words, trigger_words):
        """Calcula ratio de overlap (mínimo 40% recomendado)"""
        query_set = set(query_words)
        trigger_set = set(trigger_words)

        # Remover stopwords
        stopwords = {'el', 'la', 'los', 'las', 'un', 'una', 'de', 'en', 'a', 'por', 'para', 'que', 'se', 'con', 'del'}
        query_clean = query_set - stopwords
        trigger_clean = trigger_set - stopwords

        if not query_clean or not trigger_clean:
            return 0.0

        intersection = len(query_clean & trigger_clean)
        union = len(query_clean | trigger_clean)

        return intersection / union if union > 0 else 0.0

    @staticmethod
    def context_similarity_check(query_embedding, trigger_embedding, min_cosine=0.75):
        """Verifica similitud semántica contextual (Técnica 4)"""
        from sklearn.metrics.pairwise import cosine_similarity
        sim = cosine_similarity([query_embedding], [trigger_embedding])[0][0]
        return sim >= min_cosine, sim


# ========================================
# NORMALIZACIÓN AVANZADA
# ========================================
def normalize_text_advanced(text):
    """Normalización INTELIGENTE - No normaliza 'es' en contextos ambiguos"""
    text = text.lower()
    text = ''.join(
        c for c in unicodedata.normalize('NFD', text)
        if unicodedata.category(c) != 'Mn'
    )
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    # Normalización verbal CONTEXTUAL (Técnica 5)
    words = text.split()
    normalized = []

    for i, word in enumerate(words):
        prev_word = words[i-1] if i > 0 else ""
        next_word = words[i+1] if i < len(words)-1 else ""

        # NO normalizar "es" si pregunta sobre terceros (out-of-scope indicator)
        if word == 'es':
            # Contextos donde "es" NO debe normalizarse:
            # - "quien es el/la..." (pregunta sobre terceros)
            # - "cual es el/la..." (pregunta sobre propiedad de terceros)
            # - "donde es..." (ubicación de terceros)
            if prev_word in ['quien', 'cual', 'donde', 'cuando']:
                if next_word in ['el', 'la', 'los', 'las', 'su', 'ese', 'esa']:
                    normalized.append(word)  # Mantener "es" sin cambio
                    continue

        # Normalización de otros verbos
        replacements = {
            'haces': 'hacer', 'hace': 'hacer', 'hacemos': 'hacer',
            'estas': 'estar', 'esta': 'estar', 'estoy': 'estar',
            'eres': 'ser', 'soy': 'ser',  # Pero NO "es" en ciertos contextos
            'tienes': 'tener', 'tiene': 'tener', 'tengo': 'tener',
            'quieres': 'querer', 'quiere': 'querer', 'quiero': 'querer',
        }

        normalized.append(replacements.get(word, word))

    return ' '.join(normalized)

def _extract_rivescript_triggers(rive_file_path):
    """Extrae triggers Y guarda originales sin normalizar"""
    triggers_normalized = []
    triggers_original = []  # NUEVO: guardar originales
    
    try:
        with open(rive_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line.startswith('+'):
                    match = re.search(r'^\+\s*\((.*?)\)', line)
                    if match:
                        patterns = match.group(1).split('|')
                        for p in patterns:
                            if p.strip():
                                original = p.strip()  # Sin normalizar
                                normalized = normalize_text_advanced(original)
                                triggers_normalized.append(normalized)
                                triggers_original.append(original)  # Guardar original
                    else:
                        simple_trigger = line[1:].strip()
                        if simple_trigger and simple_trigger != '*':
                            original = simple_trigger
                            normalized = normalize_text_advanced(simple_trigger)
                            triggers_normalized.append(normalized)
                            triggers_original.append(original)  # Guardar original
    except FileNotFoundError:
        print(f"Cuidado: Archivo RiveScript no encontrado: {rive_file_path}")
    
    unique_triggers = list(set(triggers_normalized))
    
    # Crear mapa: normalized → original
    trigger_map = {}
    for norm, orig in zip(triggers_normalized, triggers_original):
        trigger_map[norm] = orig
    
    print(f"✅ {len(unique_triggers)} triggers únicos cargados")
    print(f"✅ {len(trigger_map)} mapeos normalized→original")
    
    print("\n📋 Ejemplos de mapeo:")
    for i, (norm, orig) in enumerate(list(trigger_map.items())[:5], 1):
        print(f"   {i}. '{norm}' → '{orig}'")
    print()
    
    return unique_triggers, trigger_map

def clean_llm_response(text):
    """(Mantener igual)"""
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\b(\w+)( \1\b)+', r'\1', text, flags=re.IGNORECASE)
    sentences = re.split(r'(?<=[.!?]) +', text)
    cleaned = []
    for s in sentences:
        s_strip = s.strip()
        if s_strip and s_strip not in cleaned:
            cleaned.append(s_strip)
    text = " ".join(cleaned)
    if len(text) > 350:
        text = text[:350]
        if not text.endswith('.'):
            text += "."
    text = re.sub(r'(?:\.\s*){2,}', '. ', text)
    text = re.sub(r'(?:, ){2,}', ', ', text)
    text = text.replace("..", ".")
    return text.strip()

# ========================================
# CHATBOT MEJORADO
# ========================================
class SimpleChatbot:
    def __init__(self, model_path=None, enable_voice=True, voice_config=None):
        # RiveScript
        self.rs = RiveScript(utf8=True, debug=False)
        self.rs.load_directory("./reglas")
        self.rs.sort_replies()
        
        # Memoria
        self.memory = []
        self.max_memory = 5
        
        # LLM
        self.llm = None
        if model_path and os.path.exists(model_path):
            try:
                print(f"INFO: Cargando modelo LLM desde {model_path}...")
                self.llm = Llama(model_path=model_path, n_ctx=512, n_gpu_layers=0)
                print("INFO: Modelo LLM cargado.")
            except Exception as e:
                print("ERROR: No se pudo cargar el modelo LLM:", e)
        else:
            print("INFO: Ejecutando sin modelo LLM (modo reglas).")
        
        # Modelo de embeddings
        print("INFO: Cargando modelo de embeddings...")
        self.embedding_model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        
        # Knowledge base
        self.cache_file = "embedding_cache.npz"
        self.cache_meta_file = "embedding_cache_meta.json"
        
        self.knowledge_base_texts = [
            "EPM significa Empresas Públicas de Medellín y presta servicios de energía, agua y gas.",
            "EMA es una asistente virtual multicanal de EPM creada en 2019.",
            "EMA puede consultar saldo de la factura, valor a pagar y fecha límite.",
            "EMA envía facturas por correo electrónico, WhatsApp o SMS.",
            "EMA está disponible en oficinas físicas, en el WhatsApp 302 3000 115, en la página web de EPM y en el contact center.",
            "EMA puede reportar fallas de energía, agua o gas en la línea 604 44 44 115.",
            "EMA informa sobre trámites como duplicados de factura, reconexiones, abonos y orientación de servicios.",
            "Las oficinas de atención de EPM están abiertas de lunes a viernes de 7:30 a.m. a 5:30 p.m. en jornada continua.",
            "EPM trabaja en digitalización de transacciones para reducir esfuerzo y mejorar la experiencia de clientes.",
            "EMA es también un robot humanoide que atiende en salas de espera y reconoce a los clientes con su cámara.",
        ]
        
        # Extraer triggers
        print("INFO: Extrayendo triggers RiveScript...")
        self.rivescript_triggers, self.trigger_original_map = _extract_rivescript_triggers("reglas/ema.rive")
        
        # Cargar embeddings
        self._load_or_create_embeddings()
        
        # Knowledge base NN
        self.nn_model = NearestNeighbors(n_neighbors=4, metric="cosine")
        self.nn_model.fit(self.knowledge_embeddings)
        
        # ========================================
        # NUEVO: SISTEMAS AVANZADOS
        # ========================================
        if self.rivescript_triggers:
            # 1. BM25 para keyword matching
            tokenized_triggers = [t.split() for t in self.rivescript_triggers]
            self.bm25 = BM25Okapi(tokenized_triggers)
            
            # 2. Semantic NN
            self.rs_nn_model = NearestNeighbors(n_neighbors=3, metric="cosine")
            self.rs_nn_model.fit(self.rivescript_trigger_embeddings)
            
            # 3. OOS Detection (Out-of-Scope)
            self.oos_center = np.mean(self.rivescript_trigger_embeddings, axis=0)
            distances_from_center = np.linalg.norm(
                self.rivescript_trigger_embeddings - self.oos_center, axis=1
            )
            self.oos_radius = np.percentile(distances_from_center, 95)
            print(f"📊 Radio OOS: {self.oos_radius:.3f}")
        
        # Voz (mantener igual)
        self.enable_voice = enable_voice
        self.voice_generator = None
        if self.enable_voice:
            try:
                voice_config = voice_config or {"audios_folder": "audios_referencia", "max_seconds": 15}
                safe_used = False
                if XttsConfig is not None and hasattr(torch, "serialization") and hasattr(torch.serialization, "safe_globals"):
                    try:
                        with torch.serialization.safe_globals([XttsConfig]):
                            self.voice_generator = VoiceGenerator(**voice_config)
                        safe_used = True
                    except Exception as inner_e:
                        print("WARNING: safe_globals falló:", inner_e)
                if not safe_used:
                    self.voice_generator = VoiceGenerator(**voice_config)
                print("INFO: Sistema de voz inicializado.")
            except Exception as e:
                print("WARNING: No se pudo inicializar voz:", e)
                self.enable_voice = False
        else:
            print("INFO: Voz deshabilitada.")
        
        self._speaking_lock = threading.Lock()
        self._pause_microphone_event = None
    
    def _load_or_create_embeddings(self):
        """(Mantener igual pero agregar normalización)"""
        cache_valid = False
        if os.path.exists(self.cache_file) and os.path.exists(self.cache_meta_file):
            try:
                with open(self.cache_meta_file, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                if meta.get("knowledge_base_texts") == self.knowledge_base_texts and meta.get("rivescript_triggers") == self.rivescript_triggers:
                    data = np.load(self.cache_file)
                    self.knowledge_embeddings = data["knowledge_embeddings"]
                    self.rivescript_trigger_embeddings = data["rivescript_trigger_embeddings"]
                    cache_valid = True
                    print("✅ Embeddings cargados desde caché.")
            except Exception as e:
                print("WARNING: No se pudo cargar caché:", e)
        
        if not cache_valid:
            print("🧠 Generando embeddings...")
            self.knowledge_embeddings = self.embedding_model.encode(
                self.knowledge_base_texts, convert_to_tensor=False
            )
            self.rivescript_trigger_embeddings = (
                self.embedding_model.encode(self.rivescript_triggers, convert_to_tensor=False)
                if self.rivescript_triggers else np.zeros((0, 384))
            )
            
            np.savez(self.cache_file,
                     knowledge_embeddings=self.knowledge_embeddings,
                     rivescript_trigger_embeddings=self.rivescript_trigger_embeddings)
            with open(self.cache_meta_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "knowledge_base_texts": self.knowledge_base_texts,
                    "rivescript_triggers": self.rivescript_triggers
                }, f, ensure_ascii=False, indent=2)
            print("💾 Embeddings guardados en caché.")
    
    # ========================================
    # NUEVO: MATCHING HÍBRIDO
    # ========================================
    def _hybrid_match(self, query_normalized, query_embedding):
        """
        Hybrid Retrieval: BM25 + Semantic
        Paper: "Building on RAG" (2024)
        """
        # BM25 scores (keyword)
        query_tokens = query_normalized.split()
        bm25_scores = self.bm25.get_scores(query_tokens)
        bm25_scores_norm = bm25_scores / (np.max(bm25_scores) + 1e-9)
        
        # Semantic scores (embedding)
        from sklearn.metrics.pairwise import cosine_similarity
        semantic_scores = cosine_similarity(
            [query_embedding], self.rivescript_trigger_embeddings
        )[0]
        
        # FUSIÓN
        hybrid_scores = (
            CONFIG.BM25_WEIGHT * bm25_scores_norm + 
            CONFIG.SEMANTIC_WEIGHT * semantic_scores
        )
        
        # Mejor match
        best_idx = np.argmax(hybrid_scores)
        
        return {
            'trigger': self.rivescript_triggers[best_idx],
            'index': best_idx,
            'hybrid_score': hybrid_scores[best_idx],
            'bm25_score': bm25_scores_norm[best_idx],
            'semantic_score': semantic_scores[best_idx]
        }
    
    def _check_oos(self, query_embedding):
        """
        Out-of-Scope Detection
        Paper: arXiv 2024 - Constrained embeddings
        """
        distance = np.linalg.norm(query_embedding - self.oos_center)
        is_in_scope = distance <= (self.oos_radius * CONFIG.OOS_RADIUS_MULTIPLIER)
        
        return is_in_scope, distance
    
    def _extract_intent_keywords(self, text):
        """Extrae keywords de intención"""
        intent_keywords = {
            'factura': ['factura', 'pagar', 'valor', 'cuenta', 'saldo', 'debo', 'cuanto'],
            'saludo': ['hola', 'buenos', 'buenas', 'que tal', 'como estas'],
            'despedida': ['adios', 'chao', 'hasta luego', 'nos vemos'],
            'agradecimiento': ['gracias', 'agradezco', 'mil gracias'],
            'falla': ['falla', 'corte', 'problema', 'reportar', 'averia', 'fue'],
            'tramite': ['tramite', 'solicitar', 'duplicado', 'reconexion'],
            'identidad': ['quien eres', 'que eres', 'quien es ema', 'que haces'],
        }
        
        text_lower = text.lower()
        detected = {}
        
        for intent, keywords in intent_keywords.items():
            count = sum(1 for kw in keywords if kw in text_lower)
            if count > 0:
                detected[intent] = count
        
        return detected
    
    def _match_long_text(self, query, query_normalized):
        """
        Long Text Matching
        Paper: PMC 2024
        """
        # 1. Extracción de keywords
        intent_keywords = self._extract_intent_keywords(query)
        
        if intent_keywords:
            best_intent = max(intent_keywords, key=intent_keywords.get)
            print(f"🔍 Keywords: {best_intent} ({intent_keywords[best_intent]} matches)")
            
            # Filtrar triggers por intent
            related_triggers = [
                (i, t) for i, t in enumerate(self.rivescript_triggers)
                if any(kw in t for kw in [best_intent])
            ]
            
            if related_triggers:
                indices, triggers = zip(*related_triggers)
                query_emb = self.embedding_model.encode([query_normalized])[0]
                related_embs = self.rivescript_trigger_embeddings[list(indices)]
                
                from sklearn.metrics.pairwise import cosine_similarity
                sims = cosine_similarity([query_emb], related_embs)[0]
                best_local = np.argmax(sims)
                
                return {
                    'trigger': triggers[best_local],
                    'index': indices[best_local],
                    'similarity': sims[best_local],
                    'method': 'KEYWORD_GUIDED'
                }
        
        # 2. Chunking si muy largo
        word_count = len(query.split())
        if word_count > CONFIG.MIN_LONG_TEXT_WORDS:
            sentences = nltk.sent_tokenize(query, language='spanish')
            if len(sentences) > 2:
                # Procesar solo primeras 2 oraciones (capturan intent principal)
                query_short = ' '.join(sentences[:2])
                query_short_norm = normalize_text_advanced(query_short)
                print(f"📦 Chunk: '{query_short_norm[:60]}...'")
                
                query_emb = self.embedding_model.encode([query_short_norm])[0]
                
                from sklearn.metrics.pairwise import cosine_similarity
                sims = cosine_similarity([query_emb], self.rivescript_trigger_embeddings)[0]
                best_idx = np.argmax(sims)
                
                return {
                    'trigger': self.rivescript_triggers[best_idx],
                    'index': best_idx,
                    'similarity': sims[best_idx],
                    'method': 'CHUNKED'
                }
        
        return None
    
    # ========================================
    # GET_RESPONSE MEJORADO
    # ========================================
    def get_response(self, user_input, speak_response=True):
        # Truncar input si muy largo
        original_length = len(user_input)
        if original_length > 200:
            print(f"⚠️ Input truncado de {original_length} a 200 chars")
            user_input = user_input[:200].strip()
        
        # Limpiar memoria si crece mucho
        if len(self.memory) > 50:
            print("🧹 Limpiando memoria (>50 interacciones)")
            self.memory = self.memory[-25:]
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        # ========================================
        # NORMALIZACIÓN
        # ========================================
        user_input_normalized = normalize_text_advanced(user_input)
        
        print(f"🔍 Original: '{user_input}'")
        print(f"🔍 Normalizado: '{user_input_normalized}'")
        
        # ========================================
        # MATCHING HÍBRIDO MEJORADO
        # ========================================
        matched_rivescript_input = None
        match_method = "NONE"
        similarity = 0.0
        
        if hasattr(self, 'rs_nn_model') and self.rivescript_triggers:
            # Generar embedding
            query_embedding = self.embedding_model.encode([user_input_normalized])[0]
            
            # PASO 1: OOS Detection
            is_in_scope, oos_distance = self._check_oos(query_embedding)
            
            if not is_in_scope:
                print(f"🚫 OUT-OF-SCOPE detectado (dist={oos_distance:.3f} > {self.oos_radius:.3f})")
                matched_rivescript_input = None
                match_method = "OOS_REJECTED"
            
            # PASO 2: Long text handling
            elif len(user_input.split()) > 20:
                long_match = self._match_long_text(user_input, user_input_normalized)
                if long_match:
                    matched_rivescript_input = long_match['trigger']
                    similarity = long_match['similarity']
                    match_method = long_match['method']
            
            # PASO 3: Hybrid matching (BM25 + Semantic)
            if matched_rivescript_input is None and is_in_scope:
                hybrid_result = self._hybrid_match(user_input_normalized, query_embedding)
                
                # Clasificar confianza
                hybrid_score = hybrid_result['hybrid_score']
                
                if hybrid_score >= CONFIG.THRESHOLD_HIGH:
                    # TÉCNICA 1: Check OOS incluso en HIGH score
                    oos_keywords = FalsePositiveFilter.contains_oos_keywords(user_input_normalized)
                    if oos_keywords:
                        print(f"⚠️ HYBRID HIGH RECHAZADO: Keywords OOS: {oos_keywords}")
                        match_method = "HYBRID_HIGH_REJECTED_OOS"
                        # NO asignar matched_rivescript_input
                    else:
                        matched_rivescript_input = hybrid_result['trigger']
                        similarity = hybrid_score
                        match_method = "HYBRID_HIGH"
                        print(f"✅ HYBRID MATCH: '{matched_rivescript_input}' (score={hybrid_score:.3f})")
                    print(f"   BM25={hybrid_result['bm25_score']:.3f}, Semantic={hybrid_result['semantic_score']:.3f}")
                
                elif hybrid_score >= CONFIG.THRESHOLD_MEDIUM:
                    # ========================================
                    # VALIDACIÓN MULTI-CAPA ANTI-FALSOS-POSITIVOS
                    # ========================================
                    query_words = set(user_input_normalized.split())
                    trigger_words = set(hybrid_result['trigger'].split())
                    common = query_words & trigger_words

                    # TÉCNICA 1: Detectar keywords OOS
                    oos_keywords = FalsePositiveFilter.contains_oos_keywords(user_input_normalized)

                    if oos_keywords:
                        print(f"⚠️ HYBRID RECHAZADO: Keywords OOS detectadas: {oos_keywords}")
                        match_method = "HYBRID_REJECTED_OOS_KEYWORDS"
                    else:
                        # TÉCNICA 2: Word Overlap Ratio (mínimo 40%)
                        overlap_ratio = FalsePositiveFilter.word_overlap_ratio(
                            user_input_normalized.split(), 
                            hybrid_result['trigger'].split()
                        )

                        # TÉCNICA 3: Context Validation con embeddings
                        context_valid, context_sim = FalsePositiveFilter.context_similarity_check(
                            query_embedding,
                            self.rivescript_trigger_embeddings[hybrid_result['index']]
                        )

                        print(f"📊 Métricas de validación:")
                        print(f"   Overlap ratio: {overlap_ratio:.2f} (min 0.40)")
                        print(f"   Context similarity: {context_sim:.3f} (min 0.75)")
                        print(f"   Common words: {common}")

                        # Decisión: Requiere AMBOS criterios
                        if overlap_ratio >= 0.40 and context_valid:
                            matched_rivescript_input = hybrid_result['trigger']
                            similarity = hybrid_score
                            match_method = "HYBRID_MEDIUM_VALIDATED"
                            print(f"✅ HYBRID MATCH (validado): '{matched_rivescript_input}' (score={hybrid_score:.3f})")
                        elif overlap_ratio >= 0.30 and context_sim >= 0.80:
                            # Criterio relajado si contexto muy similar
                            matched_rivescript_input = hybrid_result['trigger']
                            similarity = hybrid_score
                            match_method = "HYBRID_MEDIUM_RELAXED"
                            print(f"✅ HYBRID MATCH (relajado): '{matched_rivescript_input}' (context muy similar)")
                        else:
                            print(f"⚠️ HYBRID RECHAZADO: Overlap={overlap_ratio:.2f} o Context={context_sim:.3f} insuficiente")
                            match_method = "HYBRID_REJECTED_LOW_METRICS"

                else:
                    print(f"⚠️ HYBRID score bajo: {hybrid_score:.3f} < {CONFIG.THRESHOLD_MEDIUM}")
                    match_method = "HYBRID_LOW_SCORE"
        
        # ========================================
        # RIVESCRIPT
        # ========================================
        # RIVESCRIPT CON MAPA (TU IDEA)
        # ========================================
        rs_reply = None
        
        if matched_rivescript_input:
            # Buscar trigger original en mapa
            original_trigger = self.trigger_original_map.get(matched_rivescript_input)
            
            if original_trigger:
                print(f"🎯 Embedding match: '{matched_rivescript_input}'")
                print(f"🔄 Trigger original: '{original_trigger}'")
                print(f"📤 Pasando a RiveScript: '{original_trigger}'")
                
                # Pasar trigger ORIGINAL a RiveScript
                rs_reply = self.rs.reply("localuser", original_trigger)
                
                if rs_reply and rs_reply != "[fallback]" and not rs_reply.startswith("ERR:"):
                    print(f"✅ RiveScript SUCCESS")
                else:
                    print(f"⚠️ Falló con original: '{rs_reply}'")
            else:
                print(f"⚠️ Sin mapeo para '{matched_rivescript_input}'")
                rs_reply = self.rs.reply("localuser", matched_rivescript_input)
        
        # Fallback
        if not rs_reply or rs_reply.startswith("ERR:") or rs_reply.strip().lower() == "[fallback]":
            print(f"🔄 Fallback: input normalizado")
            rs_reply = self.rs.reply("localuser", user_input_normalized)
        
        if rs_reply and not rs_reply.startswith("ERR:") and rs_reply.strip().lower() != "[fallback]":
            final_reply = rs_reply
            print(f"✅ RiveScript respondió ({match_method}): '{rs_reply}'")
        else:
            final_reply = None
            print(f"⚠️ RiveScript no match ({match_method}): '{rs_reply}'")
        
        # ========================================
        # LLM FALLBACK (MEJORADO)
        # ========================================
        if not final_reply and self.llm:
            try:
                # Procesamiento paralelo
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                    future_embedding = executor.submit(
                        self.embedding_model.encode,
                        [user_input],
                        convert_to_tensor=False
                    )
                    future_memory = executor.submit(
                        lambda: " ".join([m["user"] + ": " + m["bot"] for m in self.memory[-self.max_memory:]])
                    )
                    
                    query_embedding = future_embedding.result()
                    context_memory = future_memory.result()
                
                distances, indices = self.nn_model.kneighbors(query_embedding)
                context = " ".join([self.knowledge_base_texts[i] for i in indices[0]])
                
                # PROMPT MEJORADO
                prompt = f"""Eres EMA, asistente de EPM.

REGLAS CRÍTICAS:
1. SOLO responde sobre EPM (energía, agua, gas, facturas, trámites)
2. Si preguntan sobre política, presidentes, noticias, eventos NO-EPM: "No puedo ayudarte con eso. Soy especialista en servicios de EPM."
3. Máximo 2 oraciones
4. Tono amable pero profesional
5. NO inventes datos

INFORMACIÓN EPM:
{context}

HISTORIAL:
{context_memory}

PREGUNTA: {user_input}

RESPUESTA (máximo 2 oraciones):"""
                
                output = self.llm(
                    prompt,
                    max_tokens=80,
                    temperature=0.3,
                    top_p=0.85,
                    top_k=40,
                    repeat_penalty=1.2,
                    stop=["\n\n", "\n", "PREGUNTA:", "Usuario:"],
                    echo=False
                )
                
                llm_response = output["choices"][0]["text"].strip()
                
                # Limpiar respuesta
                if llm_response:
                    prefixes = ["RESPUESTA:", "EMA:", "Asistente:", "Bot:"]
                    for prefix in prefixes:
                        if llm_response.startswith(prefix):
                            llm_response = llm_response[len(prefix):].strip()
                    
                    if llm_response and llm_response[0] in ['#', '*', '-', '>', '<', '=', '_', ':']:
                        llm_response = llm_response[1:].strip()
                    
                    sentences = re.split(r'([.!?]+\s+)', llm_response)
                    if len(sentences) > 4:
                        llm_response = ''.join(sentences[:4])
                    
                    if len(llm_response) < 10 or len(llm_response) > 300:
                        llm_response = ""
                    
                    llm_response = clean_llm_response(llm_response)
                    final_reply = llm_response or "No tengo información sobre eso."
            
            except Exception as e:
                print("ERROR en LLM:", e)
                final_reply = "Hubo un error procesando tu pregunta."
        
        # ========================================
        # FALLBACK FINAL
        # ========================================
        if not final_reply:
            final_reply = random.choice([
                "Lo siento, no tengo información sobre eso. ¿Puedo ayudarte con algo relacionado a EPM?",
                "No entendí tu pregunta. Puedo ayudarte con facturas, saldos, trámites o reportar fallas de EPM.",
                "¿Podrías reformular tu pregunta? Estoy aquí para ayudarte con servicios de EPM."
            ])
        
        # Guardar en memoria
        self.memory.append({"user": user_input, "bot": final_reply})
        if len(self.memory) > self.max_memory:
            self.memory.pop(0)
        
        # Voz
        if speak_response and self.enable_voice and self.voice_generator:
            self._speak_response(final_reply)
        
        return final_reply
    
    def analyze_llm_response(self, text):
        """(Mantener igual)"""
        if not text or len(text) < 10:
            return "No tengo suficiente información para responder."
        words = text.split()
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.6:
            text = re.sub(r'\b(\w+)( \1\b)+', r'\1', text)
            text += " Puedo darte más detalles si lo deseas."
        incoherente = False
        if text.count('.') > 5 and len(text.split('.')) < 3:
            incoherente = True
        if any(x in text.lower() for x in ["...", "??", "!!", "###"]):
            incoherente = True
        if incoherente or len(text.split()) < 5:
            text = re.sub(r'[\.\\,\!]+', '.', text)
            text = text.strip().capitalize() + ". Permíteme explicarlo mejor."
        if len(text) > 400:
            text = text[:400]
            if not text.endswith('.'):
                text += "."
        return text.strip()
    
    def _speak_response(self, response):
        """(Mantener igual)"""
        if self.voice_generator and response.strip():
            self._speaking_lock.acquire()
            if self._pause_microphone_event:
                self._pause_microphone_event.set()
            try:
                self.voice_generator.speak(response, play_audio=True)
            finally:
                if self._pause_microphone_event:
                    self._pause_microphone_event.clear()
                self._speaking_lock.release()

def main():
    llm_model_path = "phi-1_5-Q6_K.gguf"
    chatbot = SimpleChatbot(model_path=llm_model_path, enable_voice=True)
    
    def voice_callback(texto, emocion, probas):
        if texto:
            if chatbot._pause_microphone_event and chatbot._pause_microphone_event.is_set():
                return
            respuesta = chatbot.get_response(texto, speak_response=True)
            if emocion:
                print(f"🗣️ Usuario ({emocion}): {texto}")
            else:
                print(f"🗣️ Usuario: {texto}")
            print("🤖 Bot:", respuesta)
    
    stop_event, pause_event = start_microphone(user_callback=voice_callback)
    chatbot._pause_microphone_event = pause_event
    
    try:
        while True:
            import time
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n🛑 Detenido por usuario.")
    finally:
        if stop_event:
            stop_event.set()
        print("👋 Chatbot EMA finalizado.")

if __name__ == "__main__":
    main()