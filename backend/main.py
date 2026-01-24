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
# ✅ NEW: Import contextmanager for lifespan management
from contextlib import asynccontextmanager
import uvicorn

# Import our custom classes
from backend.knowledge_base import HealthKnowledgeBase
from backend.response_generator import OriginalHealthResponseGenerator
from backend.safety_handlers import (
    EnhancedSafetyChecker,
    TreatmentBlocker,
    AmbiguousQueryHandler,
    UnknownDiseaseHandler
)
from backend.command_handler import CommandHandler
from backend.alerts.outbreak_engine import SignalBasedOutbreakEngine
from backend.alerts.alert_dispatcher import AlertDispatcher

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger( __name__ )

TELEGRAM_BOT_TOKEN = os.getenv( "TELEGRAM_BOT_TOKEN" )
TELEGRAM_API_BASE = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"

if not TELEGRAM_BOT_TOKEN :
    logger.error( "❌ TELEGRAM_BOT_TOKEN is NOT set!" )
else :
    logger.info( "✅ Telegram Bot Token loaded successfully" )

# Print environment status
print( "=" * 60 )
print( "🏥 Redline Health Chatbot - Groq Integration" )
print( "=" * 60 )
print( f"🔑 GROQ_API_KEY loaded: {'Yes' if os.getenv( 'GROQ_API_KEY' ) else 'No'}" )
print( f"📱 TELEGRAM_BOT_TOKEN loaded: {'Yes' if os.getenv( 'TELEGRAM_BOT_TOKEN' ) else 'No'}" )
print( "=" * 60 )


# ========================
# Groq Configuration
# ========================
class GroqConfig :
    """Groq-specific configuration for Redline"""
    USE_GROQ = os.getenv( "USE_GROQ", "true" ).lower() == "true"
    GROQ_API_KEY = os.getenv( "GROQ_API_KEY" )
    GROQ_API_BASE = "https://api.groq.com/openai/v1"
    GROQ_MODEL = os.getenv( "GROQ_MODEL", "llama-3.3-70b-versatile" )
    CONFIDENCE_THRESHOLD = float( os.getenv( "GROQ_CONFIDENCE_THRESHOLD", "0.65" ) )
    MAX_TOKENS = int( os.getenv( "GROQ_MAX_TOKENS", "500" ) )
    TEMPERATURE = float( os.getenv( "GROQ_TEMPERATURE", "0.3" ) )
    TIMEOUT = int( os.getenv( "GROQ_TIMEOUT", "30" ) )
    MAX_CALLS_PER_USER_PER_HOUR = int( os.getenv( "GROQ_MAX_CALLS_PER_HOUR", "10" ) )
    USE_GROQ_FOR_COMPLEX_QUERIES = True
    USE_GROQ_FOR_LOW_CONFIDENCE = True
    USE_GROQ_FOR_FOLLOWUPS = True
    MIN_QUERY_LENGTH_FOR_GROQ = 15

    if not GROQ_API_KEY and USE_GROQ :
        logger.warning( "⚠️ GROQ_API_KEY not set. Groq features will be disabled." )
        USE_GROQ = False


# ========================
# Groq API Client
# ========================
class GroqClient :
    """Groq API client for Redline Health Bot"""

    def __init__ ( self ) :
        self.api_key = GroqConfig.GROQ_API_KEY
        self.api_base = GroqConfig.GROQ_API_BASE
        self.model = GroqConfig.GROQ_MODEL
        self.session = None
        self.user_call_tracker = defaultdict( list )
        logger.info( f"✅ Groq Client initialized (Model: {self.model})" )

    async def __aenter__ ( self ) :
        self.session = aiohttp.ClientSession()
        return self

    async def __aexit__ ( self, exc_type, exc_val, exc_tb ) :
        if self.session :
            await self.session.close()

    def _check_rate_limit ( self, user_id: int ) -> Tuple[bool, int] :
        now = datetime.now()
        one_hour_ago = now - timedelta( hours=1 )
        self.user_call_tracker[user_id] = [
            call_time for call_time in self.user_call_tracker[user_id]
            if call_time > one_hour_ago
        ]
        calls_in_last_hour = len( self.user_call_tracker[user_id] )
        remaining = GroqConfig.MAX_CALLS_PER_USER_PER_HOUR - calls_in_last_hour
        if calls_in_last_hour >= GroqConfig.MAX_CALLS_PER_USER_PER_HOUR :
            return False, 0
        return True, remaining

    def _record_call ( self, user_id: int ) :
        self.user_call_tracker[user_id].append( datetime.now() )

    async def generate_health_response (
            self,
            user_query: str,
            intent: str,
            disease: Optional[str],
            kb_info: Optional[str],
            language: str,
            user_id: int = 0
    ) -> Dict :
        allowed, remaining = self._check_rate_limit( user_id )
        if not allowed :
            logger.warning( f"Rate limit exceeded for user {user_id}" )
            return {
                "success" : False,
                "error" : "rate_limit_exceeded",
                "response" : None,
                "remaining_calls" : 0
            }

        system_prompt = self._build_medical_system_prompt( language )
        user_prompt = self._build_user_prompt( user_query, intent, disease, kb_info, language )

        try :
            result = await self._call_groq_api( system_prompt, user_prompt )
            if result["success"] :
                self._record_call( user_id )
                result["remaining_calls"] = remaining - 1
            return result
        except Exception as e :
            logger.error( f"Groq API call failed: {str( e )}" )
            return {
                "success" : False,
                "error" : str( e ),
                "response" : None,
                "remaining_calls" : remaining
            }

    def _build_medical_system_prompt ( self, language: str ) -> str :
        lang_instructions = {
            'en' : "Respond in simple English",
            'hi' : "Respond in Hindi (Devanagari script)",
            'ta' : "Respond in Tamil",
            'te' : "Respond in Telugu",
            'kn' : "Respond in Kannada",
            'ml' : "Respond in Malayalam"
        }
        lang_instruction = lang_instructions.get( language, "Respond in English" )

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

    def _build_user_prompt (
            self,
            user_query: str,
            intent: str,
            disease: Optional[str],
            kb_info: Optional[str],
            language: str
    ) -> str :
        intent_descriptions = {
            'symptom_check' : 'explain symptoms',
            'prevention_info' : 'explain prevention methods',
            'vaccination_info' : 'explain vaccination schedule',
            'treatment' : 'explain general treatment approach',
            'home_care_tips' : 'suggest safe home-care practices',
            'drug_info' : 'explain vaccination/immunization',
            'general_info' : 'provide general health information'
        }
        intent_desc = intent_descriptions.get( intent, 'answer the health question' )

        prompt_parts = [
            f"USER QUERY: {user_query}",
            f"DETECTED INTENT: {intent_desc}",
        ]
        if disease :
            prompt_parts.append( f"DISEASE: {disease.title()}" )
        if kb_info :
            prompt_parts.append( f"KNOWLEDGE BASE INFO:\n{kb_info}" )
            prompt_parts.append( "\nUse the above KB info as reference, but explain in your own clear, simple words." )

        prompt_parts.append( "\nProvide a helpful, safe response. Include:" )
        prompt_parts.append( "1. Direct answer to the user's question" )
        prompt_parts.append( "2. Safety guidance (when to see a doctor: 🟢 Monitor / 🟡 Consult / 🔴 Emergency)" )
        prompt_parts.append( "3. Brief disclaimer reminding this is for awareness only" )

        return "\n".join( prompt_parts )

    async def _call_groq_api ( self, system_prompt: str, user_prompt: str ) -> Dict :
        if not self.session :
            self.session = aiohttp.ClientSession()

        headers = {
            "Content-Type" : "application/json",
            "Authorization" : f"Bearer {self.api_key}"
        }
        payload = {
            "model" : self.model,
            "messages" : [
                {"role" : "system", "content" : system_prompt},
                {"role" : "user", "content" : user_prompt}
            ],
            "temperature" : GroqConfig.TEMPERATURE,
            "max_tokens" : GroqConfig.MAX_TOKENS
        }
        url = f"{self.api_base}/chat/completions"

        async with self.session.post(
                url,
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout( total=GroqConfig.TIMEOUT )
        ) as response :
            if response.status == 200 :
                data = await response.json()
                return {
                    "success" : True,
                    "response" : data["choices"][0]["message"]["content"],
                    "model" : self.model,
                    "usage" : data.get( "usage", {} )
                }
            else :
                error_text = await response.text()
                logger.error( f"Groq API error {response.status}: {error_text}" )
                return {
                    "success" : False,
                    "error" : f"API returned status {response.status}",
                    "response" : None
                }


# ========================
# Hybrid Decision Engine
# ========================
class HybridDecisionEngine :
    """ENHANCED: Decides when to use IndicBERT vs Groq with multi-query detection"""

    @staticmethod
    def should_use_groq (
            user_query: str,
            bert_confidence: float,
            intent: str,
            diseases: Optional[List[str]] = None,
            conversation_context: Optional[List] = None
    ) -> Tuple[bool, str] :
        """
        Decide whether to use Groq LLM or local IndicBERT
        """
        if not GroqConfig.USE_GROQ :
            return False, "groq_disabled"

        # Multi-Disease Query Detection
        if diseases and len( diseases ) > 1 :
            return True, f"multi_disease_query_{len( diseases )}_diseases"

        # Multi-Part Query Detection
        multi_part_indicators = [
            'and how', 'also tell', 'what about', 'plus',
            'as well as', 'along with', 'moreover', 'furthermore',
            'and', 'also', 'additionally',
            'और', 'तथा', 'भी', 'साथ ही',
            'மற்றும்', 'அத்துடன்',
            'మరియు', 'కూడా',
            'ಮತ್ತು', 'ಕೂಡ',
            'കൂടാതെ', 'ഒപ്പം'
        ]

        if any( indicator in user_query.lower() for indicator in multi_part_indicators ) :
            if user_query.count( '?' ) > 1 or len( user_query.split() ) > 15 :
                return True, "multi_part_query"

        # Multiple Question Detection
        question_count = user_query.count( '?' )
        if question_count > 1 :
            return True, f"multiple_questions_{question_count}"

        # Low Confidence Detection
        if GroqConfig.USE_GROQ_FOR_LOW_CONFIDENCE :
            if bert_confidence < GroqConfig.CONFIDENCE_THRESHOLD :
                return True, f"low_confidence_{bert_confidence:.2f}"

        # Complex Query Detection
        if GroqConfig.USE_GROQ_FOR_COMPLEX_QUERIES :
            query_length = len( user_query )
            word_count = len( user_query.split() )

            if query_length > 150 or word_count > 25 :
                return True, f"complex_query_length_{word_count}_words"

        return False, f"high_confidence_local_{bert_confidence:.2f}"


# ========================
# Enhanced Response Generator (Hybrid)
# ========================
class HybridHealthResponseGenerator :
    """ENHANCED: Response generator with multi-disease and safety support"""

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
        """Generate response with multi-disease support and LLM fallback"""
        detected_lang = self.original_generator.lang_detector.detect( user_input )

        # Safety check
        is_unsafe, unsafe_type = self.original_generator.safety_checker.is_unsafe_query( user_input )
        if is_unsafe :
            return self.original_generator._handle_unsafe_query( detected_lang )

        # Extract ALL diseases
        all_diseases = self.original_generator.entity_extractor.extract_all_diseases( user_input )
        primary_disease = all_diseases[0] if all_diseases else None

        conversation_context = self.conversation_history.get( user_id, [] )

        # Decision with disease list
        use_groq, reason = self.decision_engine.should_use_groq(
            user_input, confidence, intent, all_diseases, conversation_context
        )

        logger.info(
            f"Hybrid Decision: {'GROQ' if use_groq else 'LOCAL'} "
            f"(reason: {reason}, confidence: {confidence:.3f}, "
            f"diseases: {all_diseases})"
        )

        # Route to appropriate generator
        if use_groq :
            response = await self._generate_with_groq(
                user_input, intent, all_diseases, detected_lang, confidence, user_id, reason
            )
        else :
            response = self._generate_with_local(
                intent, primary_disease, confidence, user_input, detected_lang
            )

        # Update conversation history
        self._update_conversation_history( user_id, user_input, response )

        return response

    async def _generate_with_groq (
            self,
            user_input: str,
            intent: str,
            diseases: List[str],
            language: str,
            confidence: float,
            user_id: int,
            reason: str
    ) -> str :
        """Generate response using Groq LLM with multi-disease support"""
        if not diseases :
            logger.warning( "⚠️ No diseases extracted - attempting LLM without KB context" )
            return await self._groq_fallback_no_disease(
                user_input, intent, language, confidence, user_id
            )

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

        # Collect KB info for ALL diseases
        kb_info_parts = []
        missing_diseases = []

        for disease in diseases :
            if self.kb.has_disease( disease ) :
                info = self.kb.get_disease_info( disease, kb_field, confidence=confidence )

                if not info and kb_field != 'symptoms' :
                    info = self.kb.get_disease_info( disease, 'symptoms', confidence=confidence )

                if info :
                    kb_info_parts.append( f"**{disease.title()}**:\n{info}" )
                else :
                    missing_diseases.append( disease )
            else :
                missing_diseases.append( disease )

        if not kb_info_parts :
            return await self._groq_fallback_no_disease(
                user_input, intent, language, confidence, user_id
            )

        combined_kb_info = "\n\n---\n\n".join( kb_info_parts )

        if missing_diseases :
            combined_kb_info += f"\n\n**Note**: Limited information available for: {', '.join( missing_diseases )}"

        # Call Groq API
        async with self.groq_client as client :
            result = await client.generate_health_response(
                user_query=user_input,
                intent=intent,
                disease=", ".join( diseases ),
                kb_info=combined_kb_info,
                language=language,
                user_id=user_id
            )

        if result["success"] :
            response = result["response"]
            response = self._apply_safety_filter( response, language )

            if confidence < GroqConfig.CONFIDENCE_THRESHOLD :
                metadata = f"\n\n_✨ Enhanced AI response (Confidence: {confidence:.0%})_"
                response += metadata

            return response
        else :
            logger.warning( f"⚠️ Groq failed ({result['error']}), falling back to local" )
            return self._generate_with_local(
                intent, diseases[0], confidence, user_input, language
            )

    async def _groq_fallback_no_disease (
            self,
            user_input: str,
            intent: str,
            language: str,
            confidence: float,
            user_id: int
    ) -> str :
        """Use Groq LLM without KB context"""
        async with self.groq_client as client :
            result = await client.generate_health_response(
                user_query=user_input,
                intent=intent,
                disease=None,
                kb_info="No specific disease knowledge base available. Provide general health guidance.",
                language=language,
                user_id=user_id
            )

        if result["success"] :
            response = result["response"]
            response = self._apply_safety_filter( response, language )
            response += "\n\n_⚠️ This is general guidance. Please consult a healthcare professional._"
            return response
        else :
            return self._generate_with_local( intent, None, confidence, user_input, language )

    def _generate_with_local (
            self,
            intent: str,
            disease: Optional[str],
            confidence: float,
            user_input: str,
            language: str
    ) -> str :
        """Use local IndicBERT response generator"""
        return self.original_generator.generate_response(
            intent=intent,
            confidence=confidence,
            user_input=user_input,
            predicted_label=disease
        )

    def _apply_safety_filter ( self, response: str, language: str ) -> str :
        """Apply safety filters to LLM-generated responses"""
        import re

        dosage_patterns = [
            r'\d+\s*mg',
            r'\d+\s*ml',
            r'\d+\s*tablets?',
            r'\d+\s*capsules?',
            r'\d+\s*doses?'
        ]

        for pattern in dosage_patterns :
            response = re.sub( pattern, '[consult doctor for dosage]', response, flags=re.IGNORECASE )

        return response

    def _update_conversation_history ( self, user_id: int, user_input: str, response: str ) :
        """Update conversation history for context"""
        history = self.conversation_history[user_id]
        history.append( {
            "user" : user_input,
            "bot" : response,
            "timestamp" : datetime.now()
        } )

        if len( history ) > 5 :
            self.conversation_history[user_id] = history[-5 :]

    def clear_history ( self, user_id: int ) :
        """Clear conversation history for a user"""
        if user_id in self.conversation_history :
            del self.conversation_history[user_id]
            logger.info( f"✅ Cleared conversation history for user {user_id}" )


# ========================
# ✅ NEW: Lifespan Management
# ========================

# Global variables
alert_task = None
kb = None
original_generator = None
hybrid_generator: Optional[HybridHealthResponseGenerator] = None
outbreak_engine: Optional[SignalBasedOutbreakEngine] = None
alert_dispatcher: Optional[AlertDispatcher] = None


@asynccontextmanager
async def lifespan ( app: FastAPI ) :
    """
    Manage application lifecycle
    - Startup: Initialize components and start background tasks
    - Shutdown: Clean up resources
    """
    global alert_task, kb, original_generator, hybrid_generator
    global outbreak_engine, alert_dispatcher

    # ========== STARTUP ==========
    logger.info( "🚀 Starting Redline Health Bot API..." )

    try :
        # Load Knowledge Base
        kb_path = os.getenv( "KB_PATH" )
        if not kb_path :
            raise RuntimeError( "KB_PATH not set in environment" )

        kb = HealthKnowledgeBase( kb_path )
        logger.info( f"✅ Knowledge Base loaded from {kb_path}" )

        # Load Local IndicBERT Model
        model_path = os.getenv( "MODEL_PATH" )
        if not model_path :
            raise RuntimeError( "MODEL_PATH not set in environment" )

        original_generator = OriginalHealthResponseGenerator(
            model_path=model_path,
            kb=kb
        )
        logger.info( f"✅ IndicBERT model loaded from {model_path}" )

        # Initialize Hybrid Generator
        hybrid_generator = HybridHealthResponseGenerator(
            kb=kb,
            original_generator=original_generator
        )
        logger.info( "✅ HybridHealthResponseGenerator initialized" )

        # Initialize Outbreak Alert System
        signals_path = os.getenv(
            "HEALTH_SIGNALS_PATH",
            "backend/alerts/state_health_signals.json"
        )
        outbreak_engine = SignalBasedOutbreakEngine( signals_path )
        logger.info( "✅ OutbreakAlertEngine initialized" )

        alert_dispatcher = AlertDispatcher(
            preferences_file=os.getenv(
                "ALERT_PREFERENCES_PATH",
                "data/user_alert_preferences.json"
            )
        )
        logger.info( "✅ AlertDispatcher initialized" )

        # ✅ NEW: Start background alert dispatcher
        logger.info( "🚀 Starting background alert dispatcher..." )
        alert_task = asyncio.create_task( run_alert_dispatcher() )

    except Exception as e :
        logger.exception( "❌ Failed to initialize bot components" )
        hybrid_generator = None
        outbreak_engine = None
        alert_dispatcher = None

    logger.info( f"✅ Groq Integration: {'ENABLED' if GroqConfig.USE_GROQ else 'DISABLED'}" )
    logger.info( f"✅ Outbreak Alerts: {'ENABLED' if outbreak_engine else 'DISABLED'}" )
    logger.info( "✅ Startup complete" )

    # Yield control to FastAPI
    yield

    # ========== SHUTDOWN ==========
    logger.info( "🛑 Shutting down Redline Health Bot API..." )

    if alert_task :
        logger.info( "🛑 Stopping background alert dispatcher..." )
        alert_task.cancel()
        try :
            await alert_task
        except asyncio.CancelledError :
            logger.info( "✅ Alert dispatcher stopped" )

    logger.info( "✅ Shutdown complete" )


# ========================
# ✅ NEW: FastAPI App with Lifespan
# ========================

app = FastAPI(
    title="Redline Health Bot API",
    version="1.0.0",
    lifespan=lifespan  # ← This enables startup/shutdown hooks
)


# ========================
# ✅ NEW: Background Alert Dispatcher
# ========================

async def run_alert_dispatcher () :
    """
    Background task that checks for alerts and sends them to subscribed users
    Runs every hour
    """
    logger.info( "✅ Alert dispatcher background task started" )

    # Wait 10 seconds before first check (let system stabilize)
    await asyncio.sleep( 10 )

    while True :
        try :
            # Wait before checking (default: 1 hour)
            check_interval = int( os.getenv( "ALERT_CHECK_INTERVAL", "3600" ) )
            await asyncio.sleep( check_interval )

            if not outbreak_engine or not alert_dispatcher :
                logger.warning( "⚠️ Alert system not initialized, skipping check" )
                continue

            logger.info( "🔍 Checking for alerts to dispatch..." )

            # Get all subscribed users
            subscribed_users = alert_dispatcher.get_all_subscribed_users()

            if not subscribed_users :
                logger.info( "ℹ️ No subscribed users" )
                continue

            logger.info( f"📊 Checking alerts for {len( subscribed_users )} users" )

            alerts_sent = 0

            for user_prefs in subscribed_users :
                user_id = user_prefs["user_id"]
                state = user_prefs["state"]
                language = user_prefs.get( "language", "en" )
                last_alert = user_prefs.get( "last_alert_sent" )

                # Check if alert should be sent
                should_send, reason = outbreak_engine.should_send_alert(
                    user_state=state,
                    last_alert_date=last_alert,
                    user_alerts_enabled=True
                )

                if not should_send :
                    logger.debug( f"⏭️ Skipping user {user_id}: {reason}" )
                    continue

                # Get advisory
                advisory = outbreak_engine.get_advisory_for_state( state, language )

                if not advisory :
                    logger.debug( f"ℹ️ No advisory for {state}" )
                    continue

                # Format message
                message = outbreak_engine.format_alert_message( advisory, language )

                # Send alert
                try :
                    await send_telegram_message( user_id, message )

                    # Update last alert timestamp
                    alert_dispatcher.update_last_alert( user_id )

                    alerts_sent += 1
                    logger.info( f"✅ Alert sent to user {user_id} ({state})" )

                    # Rate limiting: small delay between messages
                    await asyncio.sleep( 1 )

                except Exception as e :
                    logger.error( f"❌ Failed to send alert to user {user_id}: {e}" )

            logger.info( f"✅ Alert check complete. Sent {alerts_sent} alerts." )

        except asyncio.CancelledError :
            logger.info( "🛑 Alert dispatcher task cancelled" )
            break
        except Exception as e :
            logger.exception( f"❌ Error in alert dispatcher: {e}" )
            await asyncio.sleep( 60 )  # Wait 1 minute before retry on error


# ========================
# Helper Functions
# ========================

async def send_telegram_message ( chat_id: int, text: str ) :
    """Send message via Telegram Bot API"""
    url = f"{TELEGRAM_API_BASE}/sendMessage"
    async with httpx.AsyncClient() as client :
        resp = await client.post(
            url,
            json={
                "chat_id" : chat_id,
                "text" : text,
                "parse_mode" : "Markdown"
            },
            timeout=20
        )

        if resp.status_code != 200 :
            logger.error( f"Telegram sendMessage failed: {resp.status_code} - {resp.text}" )


# ========================
# API Endpoints
# ========================

@app.get( "/" )
async def root () :
    """Health check endpoint"""
    return {
        "status" : "online",
        "service" : "Redline Health Bot",
        "groq_enabled" : GroqConfig.USE_GROQ,
        "alerts_enabled" : outbreak_engine is not None,
        "version" : "1.0.0"
    }


@app.get( "/health" )
async def health_check () :
    """Detailed health check"""
    return {
        "status" : "healthy",
        "groq_available" : GroqConfig.USE_GROQ and GroqConfig.GROQ_API_KEY is not None,
        "alert_system" : outbreak_engine is not None,
        "timestamp" : datetime.now().isoformat()
    }


# ✅ NEW: Manual Signal Refresh Endpoint
@app.post( "/api/refresh-signals" )
async def refresh_signals () :
    """
    Manually refresh health signals from all sources
    Admin endpoint - should be called periodically via cron
    """
    try :
        from backend.alerts.real_data_collectors import RealTimeSignalAggregator

        logger.info( "🔄 Starting manual signal refresh..." )

        aggregator = RealTimeSignalAggregator()
        all_data = aggregator.collect_all_states()

        # Save to signals file
        signals_path = os.getenv(
            "HEALTH_SIGNALS_PATH",
            "backend/alerts/state_health_signals.json"
        )

        with open( signals_path, 'w', encoding='utf-8' ) as f :
            json.dump( all_data, f, indent=2, ensure_ascii=False )

        # Reload in engine
        if outbreak_engine :
            outbreak_engine.reload_signals()

        logger.info( "✅ Signal refresh complete" )

        return {
            "success" : True,
            "states_updated" : len( all_data.get( "states", {} ) ),
            "timestamp" : all_data["metadata"]["last_updated"],
            "sources" : list( set(
                src for state_data in all_data["states"].values()
                for src in state_data.get( "__sources__", [] )
            ) )
        }

    except Exception as e :
        logger.exception( "❌ Signal refresh failed" )
        raise HTTPException( status_code=500, detail=str( e ) )


# ✅ NEW: Test Alert Endpoint
@app.post( "/api/test-alert/{user_id}" )
async def test_alert ( user_id: int ) :
    """
    Send a test alert to a specific user
    Admin endpoint for testing
    """
    if not alert_dispatcher or not outbreak_engine :
        raise HTTPException( status_code=503, detail="Alert system not initialized" )

    prefs = alert_dispatcher.get_user_preferences( user_id )

    if not prefs :
        raise HTTPException( status_code=404, detail="User not subscribed to alerts" )

    state = prefs["state"]
    language = prefs.get( "language", "en" )

    advisory = outbreak_engine.get_advisory_for_state( state, language )

    if not advisory :
        return {
            "success" : False,
            "message" : f"No advisory available for {state}"
        }

    message = outbreak_engine.format_alert_message( advisory, language )

    try :
        await send_telegram_message( user_id, message )
        return {
            "success" : True,
            "message" : "Test alert sent",
            "state" : state,
            "risk_level" : advisory.get( "risk_level" )
        }
    except Exception as e :
        raise HTTPException( status_code=500, detail=str( e ) )


# Alert Statistics Endpoint
@app.get( "/alerts/stats" )
async def get_alert_stats () :
    """Get outbreak alert statistics (admin endpoint)"""
    if not outbreak_engine or not alert_dispatcher :
        raise HTTPException( status_code=503, detail="Alert system not initialized" )

    return {
        "outbreak_stats" : outbreak_engine.get_advisory_stats(),
        "dispatcher_stats" : alert_dispatcher.get_stats(),
        "timestamp" : datetime.now().isoformat()
    }


# ========================
# Webhook Handler (Your Existing Code)
# ========================

@app.post( "/webhook" )
async def telegram_webhook ( request: Request ) :
    """Enhanced webhook handler with outbreak alert support"""
    try :
        update = await request.json()
        logger.info( f"Received webhook update: {update}" )

        message = update.get( "message" )
        if not message :
            return {"ok" : True}

        chat_id = message["chat"]["id"]
        text = message.get( "text", "" ).strip()
        telegram_user_id = message["from"]["id"]

        if not text :
            return {"ok" : True}

        # ========== NEW: Outbreak Alert Commands ==========
        if text.lower().startswith( '/enablealerts' ) :
            if not alert_dispatcher or not outbreak_engine :
                reply = "⚠️ Alert system is currently unavailable. Please try again later."
                await send_telegram_message( chat_id, reply )
                return {"ok" : True}

            parts = text.split( maxsplit=1 )
            if len( parts ) < 2 :
                reply = (
                    "ℹ️ *Enable Outbreak Alerts*\n\n"
                    "*Usage:*\n"
                    "`/enablealerts <Your State>`\n\n"
                    "*Example:*\n"
                    "`/enablealerts Tamil Nadu`\n\n"
                    "*Available states:*\n"
                    "Tamil Nadu, Karnataka, Maharashtra, Delhi, Kerala, "
                    "Andhra Pradesh, Telangana, West Bengal, Gujarat, Rajasthan, etc."
                )
                await send_telegram_message( chat_id, reply )
                return {"ok" : True}

            state = parts[1].strip()
            result = alert_dispatcher.enable_alerts(
                user_id=telegram_user_id,
                state=state,
                language='en'
            )

            reply = result['message']

            if result['success'] :
                advisory = outbreak_engine.get_advisory_for_state(
                    result['state'],
                    language='en'
                )
                if advisory :
                    alert_message = outbreak_engine.format_alert_message(
                        advisory,
                        language='en'
                    )
                    reply += f"\n\n📢 *Current Advisory:*\n\n{alert_message}"
                    alert_dispatcher.update_last_alert( telegram_user_id )

            await send_telegram_message( chat_id, reply )
            logger.info( f"✅ Alert subscription processed for user {telegram_user_id}" )
            return {"ok" : True}

        if text.lower().startswith( '/stopalerts' ) :
            if not alert_dispatcher :
                reply = "⚠️ Alert system is currently unavailable."
                await send_telegram_message( chat_id, reply )
                return {"ok" : True}

            result = alert_dispatcher.disable_alerts(
                user_id=telegram_user_id,
                language='en'
            )

            await send_telegram_message( chat_id, result['message'] )
            logger.info( f"✅ Alerts disabled for user {telegram_user_id}" )
            return {"ok" : True}

        if text.lower().startswith( '/alertstatus' ) :
            if not alert_dispatcher or not outbreak_engine :
                reply = "⚠️ Alert system is currently unavailable."
                await send_telegram_message( chat_id, reply )
                return {"ok" : True}

            prefs = alert_dispatcher.get_user_preferences( telegram_user_id )

            if not prefs or not prefs.get( 'alerts_enabled' ) :
                reply = (
                    "ℹ️ *Outbreak Alert Status*\n\n"
                    "Status: ❌ Disabled\n\n"
                    "To enable alerts:\n"
                    "`/enablealerts <Your State>`\n\n"
                    "Example: `/enablealerts Tamil Nadu`"
                )
            else :
                state = prefs['state']
                enabled_date = datetime.fromisoformat( prefs['enabled_date'] ).strftime( '%Y-%m-%d' )
                last_alert = prefs.get( 'last_alert_sent' )
                last_alert_str = (
                    datetime.fromisoformat( last_alert ).strftime( '%Y-%m-%d %H:%M' )
                    if last_alert else "None yet"
                )

                advisory = outbreak_engine.get_advisory_for_state( state )
                advisory_status = "📢 Active" if advisory else "✅ No current advisories"

                reply = (
                    f"ℹ️ *Outbreak Alert Status*\n\n"
                    f"Status: ✅ Enabled\n"
                    f"State: {state}\n"
                    f"Enabled since: {enabled_date}\n"
                    f"Last alert: {last_alert_str}\n"
                    f"Current advisory: {advisory_status}\n\n"
                    f"To disable: `/stopalerts`"
                )

            await send_telegram_message( chat_id, reply )
            return {"ok" : True}

        # ========== Existing Command Handling ==========
        if CommandHandler.is_command( text ) :
            if text.lower() == '/clear' :
                if hybrid_generator :
                    hybrid_generator.clear_history( telegram_user_id )
                reply = CommandHandler.get_command_response( '/clear', 'en' )
            else :
                reply = CommandHandler.get_command_response( text.lower(), 'en' )

            if reply :
                await send_telegram_message( chat_id, reply )
                return {"ok" : True}

        # ========== Basic Greetings ==========
        greeting_response = CommandHandler.handle_basic_greeting( text, 'en' )
        if greeting_response :
            await send_telegram_message( chat_id, greeting_response )
            return {"ok" : True}

        # ========== Check if generators initialized ==========
        if not hybrid_generator or not original_generator :
            logger.error( "Generators NOT initialized!" )
            reply = (
                "⚠️ *System Starting Up*\n\n"
                "The AI engine is still initializing. Please try again in a moment."
            )
            await send_telegram_message( chat_id, reply )
            return {"ok" : True}

        # ========== Enhanced Safety Check ==========
        safety_checker = EnhancedSafetyChecker()
        is_unsafe, unsafe_type = safety_checker.is_unsafe_query( text )

        if is_unsafe :
            reply = safety_checker.get_crisis_response( unsafe_type, 'en' )
            await send_telegram_message( chat_id, reply )
            logger.warning( f"⚠️ SAFETY ALERT - User {telegram_user_id}: {unsafe_type}" )
            return {"ok" : True}

        # ========== Model Prediction ==========
        try :
            prediction = original_generator.predict( text )

            intent = prediction.get( "intent", "general_info" )
            confidence = float( prediction.get( "confidence", 0.0 ) )
            predicted_label = prediction.get( "label" )

            logger.info(
                f"📊 Prediction → intent={intent}, "
                f"confidence={confidence:.3f}, label={predicted_label}"
            )

        except Exception as e :
            logger.exception( "Model prediction failed" )
            reply = (
                "⚠️ Sorry, I had trouble processing your question.\n\n"
                "Please try rephrasing or type /help for examples"
            )
            await send_telegram_message( chat_id, reply )
            return {"ok" : True}

        # ========== Treatment Query Blocking ==========
        blocker = TreatmentBlocker()
        if blocker.is_treatment_query( text, intent ) :
            extractor = original_generator.entity_extractor
            disease = extractor.extract_disease( text, predicted_label )

            reply = blocker.get_treatment_block_message( disease, 'en' )
            await send_telegram_message( chat_id, reply )

            logger.info( f"🚫 Blocked treatment query for disease: {disease}" )
            return {"ok" : True}

        # ========== Ambiguous Query Handling ==========
        ambiguous_handler = AmbiguousQueryHandler()
        if ambiguous_handler.is_ambiguous( text, confidence ) :
            reply = ambiguous_handler.get_clarification_request( text, 'en' )
            await send_telegram_message( chat_id, reply )

            logger.info( f"❓ Ambiguous query: '{text}'" )
            return {"ok" : True}

        # ========== Unknown Disease Handling ==========
        extractor = original_generator.entity_extractor
        all_diseases = extractor.extract_all_diseases( text )
        primary_disease = all_diseases[0] if all_diseases else None

        unknown_handler = UnknownDiseaseHandler()
        if primary_disease and unknown_handler.is_unknown_disease( primary_disease, all_diseases ) :
            reply = unknown_handler.get_unknown_disease_message( primary_disease, 'en' )
            await send_telegram_message( chat_id, reply )

            logger.info( f"ℹ️ Unknown disease query: {primary_disease}" )
            return {"ok" : True}

        # ========== Generate AI Response ==========
        try :
            reply = await hybrid_generator.generate_response(
                intent=intent,
                confidence=confidence,
                user_input=text,
                predicted_label=predicted_label,
                user_id=telegram_user_id
            )

            logger.info( f"✅ Generated response for user {telegram_user_id}" )

        except Exception as e :
            logger.exception( "Response generation failed" )
            reply = (
                "⚠️ I encountered an error while processing your question.\n\n"
                "Please try asking differently or use /help for example questions"
            )

        # ========== Send Response ==========
        await send_telegram_message( chat_id, reply )

        logger.info(
            f"✅ Interaction complete - User: {telegram_user_id}, "
            f"Intent: {intent}, Diseases: {all_diseases}"
        )

        return {"ok" : True}

    except Exception as e :
        logger.exception( "Webhook processing error" )
        raise HTTPException( status_code=500, detail=str( e ) )


# ========================
# Main Entry Point
# ========================
if __name__ == "__main__" :
    HOST = os.getenv( "HOST", "0.0.0.0" )
    PORT = int( os.getenv( "PORT", "8000" ) )
    RELOAD = os.getenv( "RELOAD", "false" ).lower() == "true"

    print( "\n" + "=" * 60 )
    print( "🚀 Starting Redline Health Bot with Uvicorn" )
    print( "=" * 60 )
    print( f"📍 Host: {HOST}" )
    print( f"🔌 Port: {PORT}" )
    print( f"🔄 Auto-reload: {RELOAD}" )
    print( f"🤖 Groq Enhancement: {'ENABLED' if GroqConfig.USE_GROQ else 'DISABLED'}" )
    print( f"🔔 Alert System: ENABLED" )
    print( "=" * 60 + "\n" )

    uvicorn.run( app, host=HOST, port=PORT, reload=RELOAD )