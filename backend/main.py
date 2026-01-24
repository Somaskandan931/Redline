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
from backend.safety_handlers import (
    EnhancedSafetyChecker,
    TreatmentBlocker,
    AmbiguousQueryHandler,
    UnknownDiseaseHandler
)
from backend.command_handler import CommandHandler
from backend.alerts.outbreak_engine import OutbreakAlertEngine
from backend.alerts.alert_dispatcher import AlertDispatcher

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

        Args:
            user_query: User's input text
            bert_confidence: Confidence score from IndicBERT
            intent: Predicted intent
            diseases: List of extracted diseases
            conversation_context: Previous conversation history

        Returns:
            (use_groq: bool, reason: str)
        """
        if not GroqConfig.USE_GROQ :
            return False, "groq_disabled"

        # ========================================
        # NEW: Multi-Disease Query Detection
        # ========================================
        if diseases and len( diseases ) > 1 :
            return True, f"multi_disease_query_{len( diseases )}_diseases"

        # ========================================
        # NEW: Multi-Part Query Detection
        # ========================================
        multi_part_indicators = [
            'and how', 'also tell', 'what about', 'plus',
            'as well as', 'along with', 'moreover', 'furthermore',
            'and', 'also', 'additionally',
            # Hindi
            'और', 'तथा', 'भी', 'साथ ही',
            # Tamil
            'மற்றும்', 'அத்துடன்',
            # Telugu
            'మరియు', 'కూడా',
            # Kannada
            'ಮತ್ತು', 'ಕೂಡ',
            # Malayalam
            'കൂടാതെ', 'ഒപ്പം'
        ]

        if any( indicator in user_query.lower() for indicator in multi_part_indicators ) :
            # Additional check: ensure it's not just a simple compound sentence
            if user_query.count( '?' ) > 1 or len( user_query.split() ) > 15 :
                return True, "multi_part_query"

        # ========================================
        # NEW: Multiple Question Detection
        # ========================================
        question_count = user_query.count( '?' )
        if question_count > 1 :
            return True, f"multiple_questions_{question_count}"

        # Check for multiple sentences (even without question marks)
        sentences = user_query.split( '.' )
        sentences = [s.strip() for s in sentences if s.strip()]
        if len( sentences ) > 2 :
            return True, f"multi_sentence_query_{len( sentences )}_sentences"

        # ========================================
        # EXISTING: Low Confidence Detection
        # ========================================
        if GroqConfig.USE_GROQ_FOR_LOW_CONFIDENCE :
            if bert_confidence < GroqConfig.CONFIDENCE_THRESHOLD :
                return True, f"low_confidence_{bert_confidence:.2f}"

        # ========================================
        # EXISTING: Complex Query Detection
        # ========================================
        if GroqConfig.USE_GROQ_FOR_COMPLEX_QUERIES :
            query_length = len( user_query )
            word_count = len( user_query.split() )

            # Enhanced complexity detection
            if query_length > 150 or word_count > 25 :
                return True, f"complex_query_length_{word_count}_words"

        # ========================================
        # NEW: Comparative Query Detection
        # ========================================
        comparative_keywords = [
            'difference', 'compare', 'versus', 'vs', 'better', 'worse',
            'अंतर', 'तुलना', 'बेहतर', 'வித்தியாசம்', 'తేడా', 'ವ್ಯತ್ಯಾಸ'
        ]
        if any( keyword in user_query.lower() for keyword in comparative_keywords ) :
            return True, "comparative_query"

        # ========================================
        # EXISTING: Follow-up Question Detection
        # ========================================
        if GroqConfig.USE_GROQ_FOR_FOLLOWUPS :
            if conversation_context and len( conversation_context ) > 1 :
                followup_words = [
                    'also', 'what about', 'and', 'moreover', 'then',
                    'तो', 'फिर', 'பின்னர்', 'తరువాత', 'ನಂತರ', 'പിന്നീട്'
                ]
                if any( word in user_query.lower() for word in followup_words ) :
                    return True, "followup_question"

        # ========================================
        # EXISTING: Ambiguous Intent Detection
        # ========================================
        ambiguous_intents = ['general_info', 'medical_query', 'other']
        if intent in ambiguous_intents and bert_confidence < 0.75 :
            return True, "ambiguous_intent"

        # ========================================
        # NEW: No Disease Extracted but High Confidence
        # ========================================
        if not diseases and bert_confidence < 0.85 :
            return True, "no_disease_extracted"

        # Default: Use local IndicBERT
        return False, f"high_confidence_local_{bert_confidence:.2f}"

    @staticmethod
    def explain_decision ( use_groq: bool, reason: str, lang: str = 'en' ) -> Optional[str] :
        """
        ENHANCED: Generate user-friendly explanation for LLM usage

        Returns:
            Human-readable explanation or None
        """
        if not use_groq :
            return None

        explanations = {
            'en' : {
                'low_confidence' : "🤔 Let me think more carefully about this...",
                'complex_query' : "🧠 This is a detailed question, analyzing thoroughly...",
                'multi_part_query' : "📋 You asked multiple things, let me address all of them...",
                'multiple_questions' : "📝 Processing your multiple questions...",
                'multi_disease_query' : "🏥 Analyzing multiple diseases for you...",
                'comparative_query' : "⚖️ Comparing the information for you...",
                'followup_question' : "💭 Considering your follow-up...",
                'ambiguous_intent' : "🔎 Let me understand your question better...",
                'no_disease_extracted' : "🤖 Using advanced AI to help with your query...",
                'multi_sentence_query' : "📖 Processing your detailed query..."
            },
            'hi' : {
                'low_confidence' : "🤔 मुझे इस बारे में और सोचने दीजिए...",
                'complex_query' : "🧠 यह विस्तृत प्रश्न है, गहराई से विश्लेषण कर रहा हूं...",
                'multi_part_query' : "📋 आपने कई चीजें पूछीं, मैं सभी का उत्तर दूंगा...",
                'multiple_questions' : "📝 आपके कई सवालों पर काम कर रहा हूं...",
                'multi_disease_query' : "🏥 कई बीमारियों का विश्लेषण कर रहा हूं...",
                'comparative_query' : "⚖️ आपके लिए तुलना कर रहा हूं...",
                'followup_question' : "💭 आपके अगले सवाल पर विचार कर रहा हूं...",
                'ambiguous_intent' : "🔎 आपके सवाल को बेहतर समझने दें...",
                'no_disease_extracted' : "🤖 उन्नत AI का उपयोग कर रहा हूं...",
                'multi_sentence_query' : "📖 आपके विस्तृत प्रश्न पर काम कर रहा हूं..."
            },
            'ta' : {
                'multi_part_query' : "📋 நீங்கள் பல விஷயங்களைக் கேட்டீர்கள், அனைத்திற்கும் பதிலளிக்கிறேன்...",
                'multi_disease_query' : "🏥 பல நோய்களை பகுப்பாய்வு செய்கிறேன்...",
                'comparative_query' : "⚖️ உங்களுக்காக ஒப்பிட்டுப் பார்க்கிறேன்..."
            }
        }

        lang_explanations = explanations.get( lang, explanations['en'] )

        # Try to find the most specific match
        for key in lang_explanations :
            if key in reason :
                return lang_explanations[key]

        # Fallback
        return "🤖 Using advanced AI for better response..."

    @staticmethod
    def get_decision_metadata ( reason: str ) -> Dict :
        """
        NEW: Return structured metadata about the decision

        Useful for logging and analytics
        """
        return {
            'decision_type' : reason.split( '_' )[0],
            'reason' : reason,
            'requires_llm' : True,
            'complexity_level' : HybridDecisionEngine._assess_complexity( reason )
        }

    @staticmethod
    def _assess_complexity ( reason: str ) -> str :
        """Assess query complexity level"""
        if 'multi_disease' in reason or 'comparative' in reason :
            return 'high'
        elif 'multi_part' in reason or 'multiple' in reason :
            return 'medium'
        elif 'low_confidence' in reason :
            return 'low'
        else :
            return 'standard'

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
        """
        ENHANCED: Generate response with multi-disease support and LLM fallback
        """
        detected_lang = self.original_generator.lang_detector.detect( user_input )

        # Safety check
        is_unsafe, unsafe_type = self.original_generator.safety_checker.is_unsafe_query( user_input )
        if is_unsafe :
            return self.original_generator._handle_unsafe_query( detected_lang )

        # ========================================
        # ENHANCED: Extract ALL diseases
        # ========================================
        all_diseases = self.original_generator.entity_extractor.extract_all_diseases( user_input )
        primary_disease = all_diseases[0] if all_diseases else None

        conversation_context = self.conversation_history.get( user_id, [] )

        # ========================================
        # ENHANCED: Decision with disease list
        # ========================================
        use_groq, reason = self.decision_engine.should_use_groq(
            user_input, confidence, intent, all_diseases, conversation_context
        )

        logger.info(
            f"Hybrid Decision: {'GROQ' if use_groq else 'LOCAL'} "
            f"(reason: {reason}, confidence: {confidence:.3f}, "
            f"diseases: {all_diseases})"
        )

        # ========================================
        # Route to appropriate generator
        # ========================================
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
        """
        ENHANCED: Generate response using Groq LLM with multi-disease support
        """
        # Show thinking indicator
        thinking_msg = self.decision_engine.explain_decision( True, reason, language )

        # ========================================
        # ENHANCED: Handle multiple diseases
        # ========================================
        if not diseases :
            logger.warning( "⚠️ No diseases extracted - attempting LLM without KB context" )
            # Try LLM anyway for general health queries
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

        # ========================================
        # NEW: Collect KB info for ALL diseases
        # ========================================
        kb_info_parts = []
        missing_diseases = []

        for disease in diseases :
            if self.kb.has_disease( disease ) :
                info = self.kb.get_disease_info( disease, kb_field, confidence=confidence )

                # Fallback to symptoms if requested field is empty
                if not info and kb_field != 'symptoms' :
                    logger.info( f"No KB info for {disease}/{kb_field}, trying symptoms" )
                    info = self.kb.get_disease_info( disease, 'symptoms', confidence=confidence )

                if info :
                    kb_info_parts.append( f"**{disease.title()}**:\n{info}" )
                else :
                    logger.warning( f"⚠️ No KB info available for {disease}" )
                    missing_diseases.append( disease )
            else :
                logger.warning( f"⚠️ Disease '{disease}' not in KB" )
                missing_diseases.append( disease )

        # If no KB info found for ANY disease, try LLM without context
        if not kb_info_parts :
            logger.warning( "⚠️ No KB info for any disease - using LLM without KB context" )
            return await self._groq_fallback_no_disease(
                user_input, intent, language, confidence, user_id
            )

        # ========================================
        # NEW: Combine all KB info
        # ========================================
        combined_kb_info = "\n\n---\n\n".join( kb_info_parts )

        # Add note about missing diseases
        if missing_diseases :
            combined_kb_info += f"\n\n**Note**: Limited information available for: {', '.join( missing_diseases )}"

        # ========================================
        # Call Groq API
        # ========================================
        async with self.groq_client as client :
            result = await client.generate_health_response(
                user_query=user_input,
                intent=intent,
                disease=", ".join( diseases ),  # Pass all diseases
                kb_info=combined_kb_info,
                language=language,
                user_id=user_id
            )

        # ========================================
        # ENHANCED: Process response with safety
        # ========================================
        if result["success"] :
            response = result["response"]

            # Apply safety filter
            response = self._apply_safety_filter( response, language )

            # Add metadata for low confidence
            if confidence < GroqConfig.CONFIDENCE_THRESHOLD :
                metadata = f"\n\n_✨ Enhanced AI response (Confidence: {confidence:.0%})_"
                response += metadata

            # Add token usage info (optional, for debugging)
            logger.info(
                f"✅ Groq response generated "
                f"(tokens: {result.get( 'usage', {} ).get( 'total_tokens', 'N/A' )}, "
                f"diseases: {len( diseases )})"
            )

            return response
        else :
            # Groq failed, fallback to local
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
        """
        NEW: Use Groq LLM without KB context (for queries with no disease detected)
        """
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
            # Ultimate fallback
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
        """
        NEW: Apply safety filters to LLM-generated responses

        Ensures medical safety and appropriateness
        """
        # Remove any medication dosages (basic regex)
        import re

        # Pattern for dosages like "500mg", "2 tablets", etc.
        dosage_patterns = [
            r'\d+\s*mg',
            r'\d+\s*ml',
            r'\d+\s*tablets?',
            r'\d+\s*capsules?',
            r'\d+\s*doses?'
        ]

        for pattern in dosage_patterns :
            response = re.sub( pattern, '[consult doctor for dosage]', response, flags=re.IGNORECASE )

        # Flag potentially unsafe content
        unsafe_keywords = ['surgery', 'operation', 'prescription', 'dosage']
        for keyword in unsafe_keywords :
            if keyword.lower() in response.lower() :
                logger.warning( f"⚠️ Response contains potentially unsafe keyword: {keyword}" )

        return response

    def _update_conversation_history ( self, user_id: int, user_input: str, response: str ) :
        """Update conversation history for context"""
        history = self.conversation_history[user_id]
        history.append( {
            "user" : user_input,
            "bot" : response,
            "timestamp" : datetime.now()
        } )

        # Keep only last 5 exchanges
        if len( history ) > 5 :
            self.conversation_history[user_id] = history[-5 :]

    def clear_history ( self, user_id: int ) :
        """NEW: Clear conversation history for a user"""
        if user_id in self.conversation_history :
            del self.conversation_history[user_id]
            logger.info( f"✅ Cleared conversation history for user {user_id}" )

    def get_stats ( self ) -> Dict :
        """NEW: Get usage statistics"""
        return {
            'total_users' : len( self.conversation_history ),
            'total_conversations' : sum( len( h ) for h in self.conversation_history.values() )
        }

# ========================
# FastAPI Application
# ========================
app = FastAPI(title="Redline Health Bot API", version="1.0.0")

# Global variable to store bot components (initialized on startup)
bot_components = {}
hybrid_generator: Optional[HybridHealthResponseGenerator] = None
kb = None
original_generator = None
outbreak_engine: Optional[OutbreakAlertEngine] = None
alert_dispatcher: Optional[AlertDispatcher] = None

@app.on_event( "startup" )
async def startup_event () :
    """Initialize bot components on startup"""
    global hybrid_generator, kb, original_generator, outbreak_engine, alert_dispatcher

    logger.info( "🚀 Starting Redline Health Bot API..." )

    try :
        # -------- Load Knowledge Base --------
        kb_path = os.getenv( "KB_PATH" )
        if not kb_path :
            raise RuntimeError( "KB_PATH not set in environment" )

        kb = HealthKnowledgeBase( kb_path )
        logger.info( f"✅ Knowledge Base loaded from {kb_path}" )

        # -------- Load Local IndicBERT Model --------
        model_path = os.getenv( "MODEL_PATH" )
        if not model_path :
            raise RuntimeError( "MODEL_PATH not set in environment" )

        original_generator = OriginalHealthResponseGenerator(
            model_path=model_path,
            kb=kb
        )
        logger.info( f"✅ IndicBERT model loaded from {model_path}" )

        # -------- Initialize Hybrid Generator --------
        hybrid_generator = HybridHealthResponseGenerator(
            kb=kb,
            original_generator=original_generator
        )
        logger.info( "✅ HybridHealthResponseGenerator initialized" )

        # -------- NEW: Initialize Outbreak Alert System --------
        advisory_path = os.getenv(
            "ADVISORY_STORE_PATH",
            "backend/alerts/advisory_store.json"
        )
        outbreak_engine = OutbreakAlertEngine( advisory_path )
        logger.info( "✅ OutbreakAlertEngine initialized" )

        alert_dispatcher = AlertDispatcher(
            preferences_file=os.getenv(
                "ALERT_PREFERENCES_PATH",
                "data/user_alert_preferences.json"
            )
        )
        logger.info( "✅ AlertDispatcher initialized" )

    except Exception as e :
        logger.exception( "❌ Failed to initialize bot components" )
        hybrid_generator = None
        outbreak_engine = None
        alert_dispatcher = None

    logger.info( f"✅ Groq Integration: {'ENABLED' if GroqConfig.USE_GROQ else 'DISABLED'}" )
    logger.info( f"✅ Outbreak Alerts: {'ENABLED' if outbreak_engine else 'DISABLED'}" )


# Add new endpoint for alert management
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

            # Extract state from command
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
                    "Andhra Pradesh, Telangana, West Bengal, Gujarat, Rajasthan, etc.\n\n"
                    "💡 Type your state name after the command."
                )
                await send_telegram_message( chat_id, reply )
                return {"ok" : True}

            state = parts[1].strip()
            result = alert_dispatcher.enable_alerts(
                user_id=telegram_user_id,
                state=state,
                language='en'  # TODO: Detect from user preferences
            )

            reply = result['message']

            # If successful and there's an active advisory, send it immediately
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

                # Check for active advisory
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
                "The AI engine is still initializing. Please try again in a moment.\n\n"
                "_This usually takes 10-15 seconds after server restart._"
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
                "Please try:\n"
                "• Rephrasing your question\n"
                "• Being more specific\n"
                "• Typing /help for examples"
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
                "*Please try:*\n"
                "• Asking a simpler question\n"
                "• Being more specific about the disease\n"
                "• Using /help for example questions"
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