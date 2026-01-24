# -*- coding: utf-8 -*-
"""
Redline Health Chatbot - Hybrid System with Groq Integration
FastAPI backend with Uvicorn for Telegram Bot
"""
from dotenv import load_dotenv

load_dotenv()

import os
import logging
import json
import aiohttp
import asyncio
from typing import Dict, Optional, List, Tuple
from datetime import datetime, timedelta
from collections import defaultdict
import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
# Import our custom classes
from backend.knowledge_base import HealthKnowledgeBase
from backend.response_generator import OriginalHealthResponseGenerator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_API_BASE = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"

if not TELEGRAM_BOT_TOKEN:
    logger.error("❌ TELEGRAM_BOT_TOKEN is NOT set!")
else:
    logger.info("✅ Telegram Bot Token loaded successfully")

# Print environment status
print("=" * 60)
print("🏥 Redline Health Chatbot - Groq Integration")
print("=" * 60)
print(f"🔑 GROQ_API_KEY loaded: {'Yes' if os.getenv('GROQ_API_KEY') else 'No'}")
print(f"📱 TELEGRAM_BOT_TOKEN loaded: {'Yes' if os.getenv('TELEGRAM_BOT_TOKEN') else 'No'}")
print("=" * 60)


# ========================
# Groq Configuration
# ========================
class GroqConfig:
    """Groq-specific configuration for Redline"""
    USE_GROQ = os.getenv("USE_GROQ", "true").lower() == "true"
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_API_BASE = "https://api.groq.com/openai/v1"
    GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")  # Fast and capable model
    CONFIDENCE_THRESHOLD = float(os.getenv("GROQ_CONFIDENCE_THRESHOLD", "0.65"))
    MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "500"))
    TEMPERATURE = float(os.getenv("GROQ_TEMPERATURE", "0.3"))
    TIMEOUT = int(os.getenv("GROQ_TIMEOUT", "30"))
    MAX_CALLS_PER_USER_PER_HOUR = int(os.getenv("GROQ_MAX_CALLS_PER_HOUR", "10"))
    USE_GROQ_FOR_COMPLEX_QUERIES = True
    USE_GROQ_FOR_LOW_CONFIDENCE = True
    USE_GROQ_FOR_FOLLOWUPS = True
    MIN_QUERY_LENGTH_FOR_GROQ = 15

    if not GROQ_API_KEY and USE_GROQ:
        logger.warning("⚠️ GROQ_API_KEY not set. Groq features will be disabled.")
        USE_GROQ = False


# ========================
# Groq API Client
# ========================
class GroqClient:
    """Groq API client for Redline Health Bot"""

    def __init__(self):
        self.api_key = GroqConfig.GROQ_API_KEY
        self.api_base = GroqConfig.GROQ_API_BASE
        self.model = GroqConfig.GROQ_MODEL
        self.session = None
        self.user_call_tracker = defaultdict(list)
        logger.info(f"✅ Groq Client initialized (Model: {self.model})")

    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()

    def _check_rate_limit(self, user_id: int) -> Tuple[bool, int]:
        now = datetime.now()
        one_hour_ago = now - timedelta(hours=1)
        self.user_call_tracker[user_id] = [
            call_time for call_time in self.user_call_tracker[user_id]
            if call_time > one_hour_ago
        ]
        calls_in_last_hour = len(self.user_call_tracker[user_id])
        remaining = GroqConfig.MAX_CALLS_PER_USER_PER_HOUR - calls_in_last_hour
        if calls_in_last_hour >= GroqConfig.MAX_CALLS_PER_USER_PER_HOUR:
            return False, 0
        return True, remaining

    def _record_call(self, user_id: int):
        self.user_call_tracker[user_id].append(datetime.now())

    async def generate_health_response(
            self,
            user_query: str,
            intent: str,
            disease: Optional[str],
            kb_info: Optional[str],
            language: str,
            user_id: int = 0
    ) -> Dict:
        allowed, remaining = self._check_rate_limit(user_id)
        if not allowed:
            logger.warning(f"Rate limit exceeded for user {user_id}")
            return {
                "success": False,
                "error": "rate_limit_exceeded",
                "response": None,
                "remaining_calls": 0
            }

        system_prompt = self._build_medical_system_prompt(language)
        user_prompt = self._build_user_prompt(user_query, intent, disease, kb_info, language)

        try:
            result = await self._call_groq_api(system_prompt, user_prompt)
            if result["success"]:
                self._record_call(user_id)
                result["remaining_calls"] = remaining - 1
            return result
        except Exception as e:
            logger.error(f"Groq API call failed: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "response": None,
                "remaining_calls": remaining
            }

    def _build_medical_system_prompt(self, language: str) -> str:
        lang_instructions = {
            'en': "Respond in simple English",
            'hi': "Respond in Hindi (Devanagari script)",
            'ta': "Respond in Tamil",
            'te': "Respond in Telugu",
            'kn': "Respond in Kannada",
            'ml': "Respond in Malayalam"
        }
        lang_instruction = lang_instructions.get(language, "Respond in English")

        return f"""You are Redline, a preventive healthcare awareness chatbot for India.

CRITICAL SAFETY RULES (MUST FOLLOW):
1. NEVER provide medical diagnosis or prescriptions
2. NEVER recommend specific medications or dosages
3. NEVER replace professional medical advice
4. ALWAYS encourage consulting doctors for persistent/severe symptoms
5. Focus on awareness, prevention, and safe home-care only

YOUR ROLE:
- Provide India-specific health awareness
- Explain symptoms in simple terms
- Suggest safe home-care practices (comfort measures only)
- Guide when to seek medical care (monitor/consult/emergency)
- Share vaccination information from India's UIP schedule

RESPONSE STYLE:
- {lang_instruction}
- Simple language for low health literacy
- Short paragraphs (2-3 sentences max)
- Use emojis sparingly for clarity
- Be empathetic and culturally sensitive
- Always end with a disclaimer

NEVER:
- Make definitive diagnoses
- Prescribe treatments
- Provide dosage information
- Give guarantees about outcomes
- Discourage professional medical care"""

    def _build_user_prompt(
            self,
            user_query: str,
            intent: str,
            disease: Optional[str],
            kb_info: Optional[str],
            language: str
    ) -> str:
        intent_descriptions = {
            'symptom_check': 'explain symptoms',
            'prevention_info': 'explain prevention methods',
            'vaccination_info': 'explain vaccination schedule',
            'treatment': 'explain general treatment approach',
            'home_care_tips': 'suggest safe home-care practices',
            'drug_info': 'explain vaccination/immunization',
            'general_info': 'provide general health information'
        }
        intent_desc = intent_descriptions.get(intent, 'answer the health question')

        prompt_parts = [
            f"USER QUERY: {user_query}",
            f"DETECTED INTENT: {intent_desc}",
        ]
        if disease:
            prompt_parts.append(f"DISEASE: {disease.title()}")
        if kb_info:
            prompt_parts.append(f"KNOWLEDGE BASE INFO:\n{kb_info}")
            prompt_parts.append("\nUse the above KB info as reference, but explain in your own clear, simple words.")

        prompt_parts.append("\nProvide a helpful, safe response. Include:")
        prompt_parts.append("1. Direct answer to the user's question")
        prompt_parts.append("2. Safety guidance (when to see a doctor: 🟢 Monitor / 🟡 Consult / 🔴 Emergency)")
        prompt_parts.append("3. Brief disclaimer reminding this is for awareness only")

        return "\n".join(prompt_parts)

    async def _call_groq_api(self, system_prompt: str, user_prompt: str) -> Dict:
        if not self.session:
            self.session = aiohttp.ClientSession()

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": GroqConfig.TEMPERATURE,
            "max_tokens": GroqConfig.MAX_TOKENS
        }
        url = f"{self.api_base}/chat/completions"

        async with self.session.post(
                url,
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=GroqConfig.TIMEOUT)
        ) as response:
            if response.status == 200:
                data = await response.json()
                return {
                    "success": True,
                    "response": data["choices"][0]["message"]["content"],
                    "model": self.model,
                    "usage": data.get("usage", {})
                }
            else:
                error_text = await response.text()
                logger.error(f"Groq API error {response.status}: {error_text}")
                return {
                    "success": False,
                    "error": f"API returned status {response.status}",
                    "response": None
                }


# ========================
# Hybrid Decision Engine
# ========================
class HybridDecisionEngine :
    """Decides when to use IndicBERT vs Groq"""

    @staticmethod
    def should_use_groq (
            user_query: str,
            bert_confidence: float,
            intent: str,
            conversation_context: Optional[List] = None
    ) -> Tuple[bool, str] :
        if not GroqConfig.USE_GROQ :
            return False, "groq_disabled"

        # NEW: Detect multi-part queries (multiple questions)
        multi_part_indicators = [
            'and how', 'also tell', 'what about', 'plus',
            'as well as', 'along with', 'moreover',
            'और', 'तथा', 'भी'  # Hindi equivalents
        ]

        if any( indicator in user_query.lower() for indicator in multi_part_indicators ) :
            return True, "multi_part_query"

        # Check for multiple question marks
        if user_query.count( '?' ) > 1 :
            return True, "multiple_questions"

        if GroqConfig.USE_GROQ_FOR_LOW_CONFIDENCE :
            if bert_confidence < GroqConfig.CONFIDENCE_THRESHOLD :
                return True, f"low_confidence_{bert_confidence:.2f}"

        if GroqConfig.USE_GROQ_FOR_COMPLEX_QUERIES :
            query_length = len( user_query )
            if query_length > 100 :
                return True, "complex_query"

        if GroqConfig.USE_GROQ_FOR_FOLLOWUPS :
            if conversation_context and len( conversation_context ) > 1 :
                followup_words = ['also', 'what about', 'and', 'moreover', 'तो', 'फिर']
                if any( word in user_query.lower() for word in followup_words ) :
                    return True, "followup_question"

        ambiguous_intents = ['general_info', 'medical_query']
        if intent in ambiguous_intents and bert_confidence < 0.75 :
            return True, "ambiguous_intent"

        return False, "high_confidence_local"

    @staticmethod
    def explain_decision ( use_groq: bool, reason: str, lang: str = 'en' ) -> Optional[str] :
        if not use_groq :
            return None
        explanations = {
            'en' : {
                'low_confidence' : "🤔 Let me think more carefully about this...",
                'complex_query' : "🧠 This is a detailed question, analyzing thoroughly...",
                'multi_part_query' : "🔍 You asked multiple things, let me address all of them...",
                'multiple_questions' : "📝 Processing your multiple questions...",
                'followup_question' : "💭 Considering your follow-up...",
                'ambiguous_intent' : "🔎 Let me understand your question better..."
            },
            'hi' : {
                'low_confidence' : "🤔 मुझे इस बारे में और सोचने दीजिए...",
                'complex_query' : "🧠 यह विस्तृत प्रश्न है, गहराई से विश्लेषण कर रहा हूं...",
                'multi_part_query' : "🔍 आपने कई चीजें पूछीं, मैं सभी का उत्तर दूंगा...",
                'followup_question' : "💭 आपके अगले सवाल पर विचार कर रहा हूं...",
                'ambiguous_intent' : "🔎 आपके सवाल को बेहतर समझने दें..."
            }
        }
        lang_explanations = explanations.get( lang, explanations['en'] )
        for key in lang_explanations :
            if key in reason :
                return lang_explanations[key]
        return None


# ========================
# Enhanced Response Generator (Hybrid)
# ========================
class HybridHealthResponseGenerator :
    """FIXED: Enhanced response generator with multi-question support"""

    def __init__ ( self, kb, original_generator ) :
        self.kb = kb
        self.original_generator = original_generator
        self.groq_client = GroqClient()
        self.decision_engine = HybridDecisionEngine()
        self.conversation_history = defaultdict( list )
        logger.info( "✅ Hybrid Response Generator initialized with Groq support" )

    async def generate_response (
            self,
            intent: str,
            confidence: float,
            user_input: str,
            predicted_label: str = None,
            user_id: int = 0
    ) -> str :
        detected_lang = self.original_generator.lang_detector.detect( user_input )

        is_unsafe, unsafe_type = self.original_generator.safety_checker.is_unsafe_query( user_input )
        if is_unsafe :
            return self.original_generator._handle_unsafe_query( detected_lang )

        # FIXED: Extract ALL diseases for multi-question queries
        all_diseases = self.original_generator.entity_extractor.extract_all_diseases( user_input )
        primary_disease = all_diseases[0] if all_diseases else None

        conversation_context = self.conversation_history.get( user_id, [] )

        use_groq, reason = self.decision_engine.should_use_groq(
            user_input, confidence, intent, conversation_context
        )

        logger.info(
            f"Hybrid Decision: {'GROQ' if use_groq else 'LOCAL'} "
            f"(reason: {reason}, confidence: {confidence:.3f}, "
            f"diseases: {all_diseases})"
        )

        if use_groq :
            response = await self._generate_with_groq(
                user_input, intent, all_diseases, detected_lang, confidence, user_id, reason
            )
        else :
            response = self._generate_with_local(
                intent, primary_disease, confidence, user_input, detected_lang
            )

        self._update_conversation_history( user_id, user_input, response )
        return response

    async def _generate_with_groq (
            self,
            user_input: str,
            intent: str,
            diseases: List[str],  # CHANGED: Now accepts list of diseases
            language: str,
            confidence: float,
            user_id: int,
            reason: str
    ) -> str :
        thinking_msg = self.decision_engine.explain_decision( True, reason, language )

        # FIXED: Handle multiple diseases for multi-question queries
        if not diseases :
            logger.warning( "No diseases extracted - falling back to local response" )
            return self._generate_with_local( intent, None, confidence, user_input, language )

        # Map intent to KB field
        intent_kb_map = {
            'symptom_check' : 'symptoms',
            'prevention_info' : 'prevention',
            'vaccination_info' : 'vaccination',
            'treatment' : 'treatment',
            'home_care_tips' : 'home_care',
            'drug_info' : 'vaccination',
            'general_info' : 'symptoms'
        }
        kb_field = intent_kb_map.get( intent, 'symptoms' )

        # NEW: Collect KB info for ALL mentioned diseases
        kb_info_parts = []
        for disease in diseases :
            if self.kb.has_disease( disease ) :
                info = self.kb.get_disease_info( disease, kb_field, confidence=confidence )

                # If no info for this field, try symptoms as fallback
                if not info and kb_field != 'symptoms' :
                    logger.info( f"No KB info for {disease}/{kb_field}, trying symptoms" )
                    info = self.kb.get_disease_info( disease, 'symptoms', confidence=confidence )

                if info :
                    kb_info_parts.append( f"**{disease.title()}**:\n{info}" )
                else :
                    logger.warning( f"No KB info available for {disease}" )
            else :
                logger.warning( f"Disease '{disease}' not in KB" )

        if not kb_info_parts :
            logger.warning( "No KB info for any disease - falling back to local response" )
            return self._generate_with_local( intent, diseases[0], confidence, user_input, language )

        # Combine all KB info
        combined_kb_info = "\n\n---\n\n".join( kb_info_parts )

        # Call Groq API
        async with self.groq_client as client :
            result = await client.generate_health_response(
                user_query=user_input,
                intent=intent,
                disease=", ".join( diseases ),  # Pass all diseases
                kb_info=combined_kb_info,
                language=language,
                user_id=user_id
            )

        if result["success"] :
            response = result["response"]
            if confidence < GroqConfig.CONFIDENCE_THRESHOLD :
                metadata = f"\n\n_✨ Enhanced AI response (Confidence: {confidence:.0%})_"
                response += metadata
            logger.info(
                f"✅ Groq response generated (tokens: {result.get( 'usage', {} ).get( 'total_tokens', 'N/A' )})"
            )
            return response
        else :
            logger.warning( f"Groq failed ({result['error']}), falling back to local response" )
            return self._generate_with_local( intent, diseases[0], confidence, user_input, language )

    def _generate_with_local (
            self,
            intent: str,
            disease: Optional[str],
            confidence: float,
            user_input: str,
            language: str
    ) -> str :
        return self.original_generator.generate_response(
            intent=intent,
            confidence=confidence,
            user_input=user_input,
            predicted_label=disease
        )

    def _update_conversation_history ( self, user_id: int, user_input: str, response: str ) :
        history = self.conversation_history[user_id]
        history.append( {
            "user" : user_input,
            "bot" : response,
            "timestamp" : datetime.now()
        } )
        if len( history ) > 5 :
            self.conversation_history[user_id] = history[-5 :]


# ========================
# FastAPI Application
# ========================
app = FastAPI(title="Redline Health Bot API", version="1.0.0")

# Global variable to store bot components (initialized on startup)
bot_components = {}
hybrid_generator: Optional[HybridHealthResponseGenerator] = None
kb = None
original_generator = None


@app.on_event("startup")
async def startup_event():
    """Initialize bot components on startup"""
    global hybrid_generator, kb, original_generator

    logger.info("🚀 Starting Redline Health Bot API...")

    try:
        # -------- Load Knowledge Base --------
        kb_path = os.getenv("KB_PATH")
        if not kb_path:
            raise RuntimeError("KB_PATH not set in environment")

        kb = HealthKnowledgeBase(kb_path)
        logger.info(f"✅ Knowledge Base loaded from {kb_path}")

        # -------- Load Local IndicBERT Model --------
        model_path = os.getenv("MODEL_PATH")
        if not model_path:
            raise RuntimeError("MODEL_PATH not set in environment")

        original_generator = OriginalHealthResponseGenerator(
            model_path=model_path,
            kb=kb
        )
        logger.info(f"✅ IndicBERT model loaded from {model_path}")

        # -------- Initialize Hybrid Generator --------
        hybrid_generator = HybridHealthResponseGenerator(
            kb=kb,
            original_generator=original_generator
        )
        logger.info("✅ HybridHealthResponseGenerator initialized")

    except Exception as e:
        logger.exception("❌ Failed to initialize bot components")
        hybrid_generator = None

    logger.info(f"✅ Groq Integration: {'ENABLED' if GroqConfig.USE_GROQ else 'DISABLED'}")


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "service": "Redline Health Bot",
        "groq_enabled": GroqConfig.USE_GROQ,
        "version": "1.0.0"
    }


@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "groq_available": GroqConfig.USE_GROQ and GroqConfig.GROQ_API_KEY is not None,
        "timestamp": datetime.now().isoformat()
    }
async def send_telegram_message(chat_id: int, text: str):
    url = f"{TELEGRAM_API_BASE}/sendMessage"
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            url,
            json={
                "chat_id": chat_id,
                "text": text,
                "parse_mode": "Markdown"
            },
            timeout=20
        )

        if resp.status_code != 200:
            logger.error(f"Telegram sendMessage failed: {resp.status_code} - {await resp.text()}")


@app.post("/webhook")
async def telegram_webhook(request: Request):
    try:
        update = await request.json()
        logger.info(f"Received webhook update: {update}")

        message = update.get("message")
        if not message:
            return {"ok": True}

        chat_id = message["chat"]["id"]
        text = message.get("text", "").strip()
        telegram_user_id = message["from"]["id"]

        # ---- BASIC COMMAND HANDLING ----
        if text == "/start":
            reply = (
                "🏥 *Welcome to Redline Health Bot*\n\n"
                "Ask me about:\n"
                "• Symptoms\n"
                "• Prevention\n"
                "• Home care\n\n"
                "_This bot provides health awareness, not diagnosis._"
            )
            await send_telegram_message(chat_id, reply)
            return {"ok": True}

        # ---- HYBRID AI RESPONSE (MODEL + KB + GROQ) ----
        try:
            if not hybrid_generator or not original_generator:
                logger.error("Hybrid or original generator NOT initialized!")
                reply = "⚠️ AI engine is still starting. Please try again in a moment."
            else:
                # 🔥 REAL MODEL INFERENCE
                prediction = original_generator.predict(text)

                intent = prediction.get("intent", "general_info")
                confidence = float(prediction.get("confidence", 0.0))
                predicted_label = prediction.get("label")

                logger.info(
                    f"Local Inference → intent={intent}, "
                    f"confidence={confidence:.3f}, label={predicted_label}"
                )

                reply = await hybrid_generator.generate_response(
                    intent=intent,
                    confidence=confidence,
                    user_input=text,
                    predicted_label=predicted_label,
                    user_id=telegram_user_id
                )

        except Exception as e:
            logger.exception("Hybrid AI processing failed")
            reply = "⚠️ Sorry, I had trouble processing your question. Please try again."

        await send_telegram_message(chat_id, reply)
        return {"ok": True}

    except Exception as e:
        logger.exception("Webhook error")
        raise HTTPException(status_code=500, detail=str(e))



@app.post("/api/chat")
async def chat_endpoint(request: Request):
    """
    Direct chat API endpoint (alternative to webhook)
    Accepts: {"user_id": int, "message": str}
    """
    try:
        data = await request.json()
        user_id = data.get("user_id", 0)
        message = data.get("message", "")

        if not message:
            raise HTTPException(status_code=400, detail="Message is required")

        # Process message here using your bot logic
        # prediction = model_manager.predict(message)
        # response = await response_generator.generate_response(...)

        return {
            "status": "success",
            "user_id": user_id,
            "response": "This endpoint needs integration with your bot logic"
        }
    except Exception as e:
        logger.error(f"Chat endpoint error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ========================
# Main Entry Point
# ========================
if __name__ == "__main__":
    # Configuration from environment
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "8000"))
    RELOAD = os.getenv("RELOAD", "false").lower() == "true"

    print("\n" + "=" * 60)
    print("🚀 Starting Redline Health Bot with Uvicorn")
    print("=" * 60)
    print(f"📍 Host: {HOST}")
    print(f"🔌 Port: {PORT}")
    print(f"🔄 Auto-reload: {RELOAD}")
    print(f"🤖 Groq Enhancement: {'ENABLED' if GroqConfig.USE_GROQ else 'DISABLED'}")
    print("=" * 60 + "\n")