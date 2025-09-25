import random
import os
import threading
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
import numpy as np
from rivescript import RiveScript
import re
from voz import VoiceGenerator
import torch

# Intentar importar XttsConfig; si falla, lo dejamos en None
try:
    from TTS.tts.configs.xtts_config import XttsConfig
except Exception as e:
    print("WARNING: No se pudo importar XttsConfig (TTS). La inicialización del TTS puede fallar:", e)
    XttsConfig = None

# Importar módulo de micrófono/Whisper
from whisper import start_microphone
WHISPER_AVAILABLE = True

SIMILARITY_THRESHOLD = 0.6  # Ajusta según necesidad

# ---------------------------
# Función para extraer triggers RiveScript
# ---------------------------
def _extract_rivescript_triggers(rive_file_path):
    triggers = []
    try:
        with open(rive_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line.startswith('+'):
                    match = re.search(r'^\+\s*\((.*?)\)', line)
                    if match:
                        patterns = match.group(1).split('|')
                        triggers.extend([p.strip() for p in patterns if p.strip()])
                    else:
                        simple_trigger = line[1:].strip()
                        if simple_trigger and simple_trigger != '*':
                            triggers.append(simple_trigger)
    except FileNotFoundError:
        print(f"Cuidado: Archivo RiveScript no encontrado: {rive_file_path}")
    return list(set(triggers))

# ---------------------------
# Clase del chatbot
# ---------------------------
class SimpleChatbot:
    def __init__(self, model_path=None, enable_voice=True, voice_config=None):
        # Motor de reglas
        self.rs = RiveScript()
        self.rs.load_directory("./reglas")
        self.rs.sort_replies()

        # LLM phi
        self.llm = None
        if model_path and os.path.exists(model_path):
            print(f"INFO: Cargando modelo LLM desde {model_path}...")
            try:
                self.llm = Llama(model_path=model_path, n_ctx=512, n_gpu_layers=0)
                print("INFO: Modelo LLM cargado exitosamente.")
            except Exception as e:
                print(f"ERROR: No se pudo cargar el LLM: {e}")
        else:
            print("INFO: No se encontró modelo LLM, operando solo con reglas.")

        # Embeddings
        print("INFO: Cargando embeddings...")
        self.embedding_model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

        # Base de conocimiento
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
        print("INFO: Generando embeddings de conocimiento...")
        self.knowledge_embeddings = self.embedding_model.encode(
            self.knowledge_base_texts, convert_to_tensor=False
        )
        self.nn_model = NearestNeighbors(n_neighbors=4, metric="cosine")
        self.nn_model.fit(self.knowledge_embeddings)

        # Triggers de RiveScript
        print("INFO: Extrayendo triggers de RiveScript...")
        self.rivescript_triggers = _extract_rivescript_triggers("reglas/ema.rive")
        if self.rivescript_triggers:
            self.rivescript_trigger_embeddings = self.embedding_model.encode(
                self.rivescript_triggers, convert_to_tensor=False
            )
            self.rs_nn_model = NearestNeighbors(n_neighbors=1, metric="cosine")
            self.rs_nn_model.fit(self.rivescript_trigger_embeddings)

        # TTS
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
                        print("WARNING: safe_globals falló al inicializar TTS:", inner_e)
                if not safe_used:
                    self.voice_generator = VoiceGenerator(**voice_config)
                print("INFO: Sistema de voz inicializado exitosamente.")
            except Exception as e:
                import traceback
                print(f"WARNING: No se pudo inicializar el sistema de voz: {e}")
                traceback.print_exc()
                self.enable_voice = False
                self.voice_generator = None
        else:
            print("INFO: Sistema de voz deshabilitado.")

        # Lock para pausar micrófono mientras habla
        self._speaking_lock = threading.Lock()
        self._pause_microphone_event = None  # Esto se asignará desde whisper.py

    # ---------------------------
    # Función principal de respuesta
    # ---------------------------
    def get_response(self, user_input, speak_response=True):
        user_input_processed = user_input.lower()
        matched_rivescript_input = user_input

        # Smart dispatcher RiveScript
        if hasattr(self, 'rs_nn_model') and self.rivescript_triggers:
            query_embedding = self.embedding_model.encode([user_input_processed], convert_to_tensor=False)
            distances, indices = self.rs_nn_model.kneighbors(query_embedding)
            similarity = 1 - distances[0][0]
            most_similar_trigger = self.rivescript_triggers[indices[0][0]]
            if similarity >= SIMILARITY_THRESHOLD:
                matched_rivescript_input = most_similar_trigger

        rs_reply = self.rs.reply("localuser", matched_rivescript_input)
        if rs_reply and not rs_reply.startswith("ERR:") and rs_reply.strip().lower() != "[fallback]":
            if speak_response and self.enable_voice and self.voice_generator:
                self._speak_response(rs_reply)
            return rs_reply

        # RAG + LLM
        if self.llm:
            try:
                query_embedding = self.embedding_model.encode([user_input], convert_to_tensor=False)
                distances, indices = self.nn_model.kneighbors(query_embedding)
                context = " ".join([self.knowledge_base_texts[i] for i in indices[0]])
                prompt = f"""Eres EMA, un asistente de EPM.
Responde siempre en español, de manera clara, útil y amable.
Usa el contexto solo como referencia, no lo repitas literalmente.
CONTEXTO: {context}
PREGUNTA: {user_input}
RESPUESTA:"""
                output = self.llm(prompt, max_tokens=200, stop=["\n", "\n\n"], echo=False)
                llm_response = output["choices"][0]["text"].strip()
                if llm_response:
                    if speak_response and self.enable_voice and self.voice_generator:
                        self._speak_response(llm_response)
                    return llm_response
            except Exception as e:
                print(f"ERROR: LLM con RAG: {e}")

        # Respuesta por defecto
        response = random.choice([
            "Lo siento, no entendí tu pregunta.",
            "¿Podrías repetirlo de otra manera?",
            "No estoy seguro, pero puedo seguir aprendiendo.",
        ])
        if speak_response and self.enable_voice and self.voice_generator:
            self._speak_response(response)
        return response

    # ---------------------------
    # TTS con bloqueo y pausa de micrófono
    # ---------------------------
    def _speak_response(self, response):
        if self.voice_generator and response.strip():
            # Bloqueamos speaking y pausamos micrófono
            self._speaking_lock.acquire()
            if self._pause_microphone_event:
                self._pause_microphone_event.set()
            try:
                self.voice_generator.speak(response, play_audio=True)
            finally:
                if self._pause_microphone_event:
                    self._pause_microphone_event.clear()
                self._speaking_lock.release()

# ---------------------------
# Main
# ---------------------------
def main():
    llm_model_path = "phi-1_5-Q6_K.gguf"
    chatbot = SimpleChatbot(model_path=llm_model_path, enable_voice=True)

    # Callback para micrófono
    def voice_callback(texto, emocion, probas):
        if texto:
            # Pausamos procesamiento si TTS está hablando
            if chatbot._pause_microphone_event and chatbot._pause_microphone_event.is_set():
                return
        
            respuesta = chatbot.get_response(texto, speak_response=True)
            # Mostramos también la emoción detectada
            if emocion:
                print(f"🗣️ Usuario ({emocion}): {texto}")
            else:
                print(f"🗣️ Usuario: {texto}")
            print("🤖 Bot:", respuesta)

    # Iniciar micrófono
    if WHISPER_AVAILABLE:
        stop_event, pause_event = start_microphone(user_callback=voice_callback)
        chatbot._pause_microphone_event = pause_event
    else:
        stop_event = None

    print("🤖 Chatbot EMA (voz + texto) listo. Escribe tu mensaje o habla por micrófono.")
    try:
        while True:
            user_input = input("\nTú: ")
            if user_input.lower() == "salir":
                break
            elif user_input.lower() == "voz on":
                chatbot.enable_voice = True
                print("INFO: Voz activada.")
                continue
            elif user_input.lower() == "voz off":
                chatbot.enable_voice = False
                print("INFO: Voz desactivada.")
                continue
            elif user_input.lower() == "sin voz":
                respuesta = chatbot.get_response(user_input, speak_response=False)
                print("Bot:", respuesta)
                continue

            respuesta = chatbot.get_response(user_input, speak_response=True)
            print("Bot:", respuesta)

    except KeyboardInterrupt:
        print("\n🛑 Chatbot detenido por usuario.")
    finally:
        if stop_event:
            stop_event.set()

if __name__ == "__main__":
    main()