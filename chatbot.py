import random
import os
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
import numpy as np
from rivescript import RiveScript
import re
from voz import VoiceGenerator

SIMILARITY_THRESHOLD = 0.6  # Ajusta este valor según sea necesario

def _extract_rivescript_triggers(rive_file_path):
    """
    Extrae los activadores canónicos de RiveScript de un archivo .rive.
    Para patrones como "+ (hola|holis)", devuelve "hola".
    """
    triggers = []
    try:
        with open(rive_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line.startswith('+'):
                    # Extract content within parentheses
                    match = re.search(r'^\+\s*\((.*?)\)', line)
                    if match:
                        patterns = match.group(1).split('|')
                        if patterns:
                            # Agregar todos los patrones como triggers
                            for pattern in patterns:
                                canonical_trigger = pattern.strip()
                                if canonical_trigger:
                                    triggers.append(canonical_trigger)
                    else: # Handle triggers without parentheses, e.g., "+ hello" or "+ *"
                        # Remove "+ " and any leading/trailing whitespace
                        simple_trigger = line[1:].strip()
                        if simple_trigger and simple_trigger != '*': # Exclude the generic fallback trigger
                            triggers.append(simple_trigger)
    except FileNotFoundError:
        print(f"Cuidado: Archivo RiveScript no encontrado: {rive_file_path}")
    return list(set(triggers)) # Return unique triggers

class SimpleChatbot:
    def __init__(self, model_path=None, enable_voice=True, voice_config=None):
        # ========================
        # 1️⃣ Motor de reglas (RiveScript)
        # ========================
        self.rs = RiveScript()
        self.rs.load_directory("./reglas")  # carpeta con .rive
        self.rs.sort_replies()

        # ========================
        # 2️⃣ LLM (phi en GGUF con llama.cpp)
        # ========================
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

        # ========================
        # 3️⃣ Embeddings para RAG
        # ========================
        print("INFO: Cargando modelo de embeddings para RAG...")
        self.embedding_model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        print("INFO: Modelo de embeddings cargado exitosamente.")

        # Base de conocimiento sobre EMA/EPM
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

        print("INFO: Generando embeddings para la base de conocimiento...")
        self.knowledge_embeddings = self.embedding_model.encode(
            self.knowledge_base_texts, convert_to_tensor=False
        )
        self.nn_model = NearestNeighbors(n_neighbors=4, metric="cosine")
        self.nn_model.fit(self.knowledge_embeddings)
        print("INFO: Base de conocimiento RAG lista.")

        # ========================
        # 4️⃣ Embeddings para RiveScript Triggers
        # ========================
        print("INFO: Extrayendo y embebiendo triggers de RiveScript...")
        self.rivescript_triggers = _extract_rivescript_triggers("reglas/ema.rive")
        if self.rivescript_triggers:
            self.rivescript_trigger_embeddings = self.embedding_model.encode(
                self.rivescript_triggers, convert_to_tensor=False
            )
            self.rs_nn_model = NearestNeighbors(n_neighbors=1, metric="cosine")
            self.rs_nn_model.fit(self.rivescript_trigger_embeddings)
            print(f"INFO: {len(self.rivescript_triggers)} triggers de RiveScript embebidos.")
        else:
            print("WARNING: No se encontraron triggers de RiveScript para embeber.")

        # ========================
        # 5️⃣ Sistema de voz (TTS)
        # ========================
        self.enable_voice = enable_voice
        self.voice_generator = None
        
        if self.enable_voice:
            try:
                # Configuración por defecto para voz
                voice_config = voice_config or {
                    "audios_folder": "audios_referencia",
                    "max_seconds": 15
                }
                
                print("INFO: Inicializando sistema de voz...")
                self.voice_generator = VoiceGenerator(**voice_config)
                print("INFO: Sistema de voz inicializado exitosamente.")
            except Exception as e:
                print(f"WARNING: No se pudo inicializar el sistema de voz: {e}")
                print("INFO: Continuando sin funcionalidad de voz.")
                self.enable_voice = False
                self.voice_generator = None
        else:
            print("INFO: Sistema de voz deshabilitado.")

    # ========================
    # Motor de conversación
    # ========================
    def get_response(self, user_input, speak_response=True):
        """
        Genera una respuesta y opcionalmente la reproduce por voz.
        
        Args:
            user_input (str): Input del usuario
            speak_response (bool): Si reproducir la respuesta por voz
            
        Returns:
            str: Respuesta generada
        """
        # Preprocesar input del usuario para embeddings
        user_input_processed = user_input.lower()

        # ========================
        # 1. Intentar con reglas (prioridad alta) - con Smart Dispatcher
        # ========================
        matched_rivescript_input = user_input  # Default to original input
        if hasattr(self, 'rs_nn_model') and self.rivescript_triggers:
            query_embedding = self.embedding_model.encode(
                [user_input_processed], convert_to_tensor=False
            )
            distances, indices = self.rs_nn_model.kneighbors(query_embedding)

            # Cosine similarity is 1 - distance when using cosine metric
            similarity = 1 - distances[0][0]
            most_similar_trigger = self.rivescript_triggers[indices[0][0]]

            print(f"DEBUG: User input: '{user_input}'")
            print(f"DEBUG: Most similar trigger: '{most_similar_trigger}' (Similarity: {similarity:.4f})")

            if similarity >= SIMILARITY_THRESHOLD:
                matched_rivescript_input = most_similar_trigger
                print(f"INFO: Smart Dispatcher: Usando trigger semántico: '{matched_rivescript_input}'")
            else:
                print(f"INFO: Smart Dispatcher: Sin match semántico alto, usando input original para RiveScript.")

        rs_reply = self.rs.reply("localuser", matched_rivescript_input)
        if rs_reply and not rs_reply.startswith("ERR:"):
            # Si Rive devuelve fallback, se ignora y se pasa al LLM
            if rs_reply.strip().lower() != "[fallback]":
                response = rs_reply
                # Reproducir por voz si está habilitado
                if speak_response and self.enable_voice and self.voice_generator:
                    self._speak_response(response)
                return response

        # 2. Intentar con RAG + LLM (phi)
        if self.llm:
            try:
                query_embedding = self.embedding_model.encode(
                    [user_input], convert_to_tensor=False
                )
                distances, indices = self.nn_model.kneighbors(query_embedding)
                context = " ".join([self.knowledge_base_texts[i] for i in indices[0]])

                prompt = f"""Eres EMA, un asistente de EPM.
Responde siempre en español, de manera clara, útil y amable.
Usa el contexto solo como referencia, no lo repitas literalmente.
CONTEXTO: {context}
PREGUNTA: {user_input}
RESPUESTA:"""

                output = self.llm(
                    prompt,
                    max_tokens=200,
                    stop=["\n", "\n\n"],
                    echo=False,
                )
                llm_response = output["choices"][0]["text"].strip()
                if llm_response:
                    # Reproducir por voz si está habilitado
                    if speak_response and self.enable_voice and self.voice_generator:
                        self._speak_response(llm_response)
                    return llm_response
            except Exception as e:
                print(f"ERROR: Error en LLM con RAG: {e}")

        # 3. Respuesta por defecto
        response = random.choice([
            "Lo siento, no entendí tu pregunta.",
            "¿Podrías repetirlo de otra manera?",
            "No estoy seguro, pero puedo seguir aprendiendo.",
        ])
        
        # Reproducir por voz si está habilitado
        if speak_response and self.enable_voice and self.voice_generator:
            self._speak_response(response)
        
        return response
    
    def _speak_response(self, response):
        """
        Reproduce una respuesta por voz.
        
        Args:
            response (str): Texto a reproducir
        """
        try:
            if self.voice_generator and response.strip():
                self.voice_generator.speak(response, play_audio=True)
        except Exception as e:
            print(f"WARNING: Error reproduciendo voz: {e}")
    
    def toggle_voice(self):
        """Alterna la funcionalidad de voz."""
        self.enable_voice = not self.enable_voice
        status = "habilitada" if self.enable_voice else "deshabilitada"
        print(f"INFO: Funcionalidad de voz {status}.")
        return self.enable_voice

def main():
    llm_model_path = "phi-1_5-Q6_K.gguf"  # tu modelo local
    chatbot = SimpleChatbot(model_path=llm_model_path, enable_voice=True)
    
    print("🤖 Chatbot EMA (Reglas + Phi + RAG + Voz)")
    print("Comandos especiales:")
    print("  - 'salir': Terminar el programa")
    print("  - 'voz on/off': Activar/desactivar voz")
    print("  - 'sin voz': Respuesta sin voz (una sola vez)")
    print("Escribe tu mensaje:")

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
        
        # Respuesta normal con voz
        respuesta = chatbot.get_response(user_input, speak_response=True)
        print("Bot:", respuesta)

if __name__ == "__main__":
    main()