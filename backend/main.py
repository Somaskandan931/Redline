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
from backend.fallback_handler import (  # ← ADD THIS
    FallbackQueryAnalyzer,
    LLMFallbackGenerator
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
    CONFIDENCE_THRESHOLD = float( os.getenv( "GROQ_CONFIDENCE_THRESHOLD", "0.4" ) )
    MAX_TOKENS = int( os.getenv( "GROQ_MAX_TOKENS", "500" ) )
    TEMPERATURE = float( os.getenv( "GROQ_TEMPERATURE", "0.3" ) )
    TIMEOUT = int( os.getenv( "GROQ_TIMEOUT", "30" ) )
    MAX_CALLS_PER_USER_PER_HOUR = int( os.getenv( "GROQ_MAX_CALLS_PER_USER_PER_HOUR", "10" ) )
    USE_GROQ_FOR_COMPLEX_QUERIES = os.getenv( "USE_GROQ_FOR_COMPLEX_QUERIES", "true" ).lower() == "true"
    USE_GROQ_FOR_LOW_CONFIDENCE = os.getenv( "USE_GROQ_FOR_LOW_CONFIDENCE", "true" ).lower() == "true"
    USE_GROQ_FOR_FOLLOWUPS = os.getenv( "USE_GROQ_FOR_FOLLOWUPS", "true" ).lower() == "true"
    MIN_QUERY_LENGTH_FOR_GROQ = int( os.getenv( "MIN_QUERY_LENGTH_FOR_GROQ", "15" ) )
    FALLBACK_CONFIDENCE_THRESHOLD = float( os.getenv( "FALLBACK_CONFIDENCE_THRESHOLD", "0.3" ) )
    ENABLE_COMPLEX_QUERY_FALLBACK = os.getenv( "ENABLE_COMPLEX_QUERY_FALLBACK", "true" ).lower() == "true"
    ENABLE_UNKNOWN_DISEASE_FALLBACK = os.getenv( "ENABLE_UNKNOWN_DISEASE_FALLBACK", "true" ).lower() == "true"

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

    def _build_home_remedy_system_prompt ( self, language: str ) -> str :
        """Build specialized system prompt for home remedies with strict language enforcement"""

        # Language-specific instructions with native examples
        lang_config = {
            'en' : {
                'name' : 'English',
                'strict_instruction' : 'You MUST respond ENTIRELY in English. Every single word, heading, ingredient, and step must be in English only.',
                'example_structure' : """
Example structure:
🏠 **Home Remedies for [Disease Name]**

⚠️ **Important Disclaimer:**
These remedies are supportive only, not a replacement for medical care.

**Remedies:**

**1. Tulsi-Ginger-Honey Tea**
📝 **Ingredients:**
- 5-7 tulsi leaves
- 1-inch ginger piece
- 1 teaspoon honey
- 1 cup water
"""
            },
            'hi' : {
                'name' : 'Hindi',
                'strict_instruction' : 'आपको पूरी तरह से हिंदी में जवाब देना है। हर शब्द, हर हेडिंग, हर सामग्री, हर स्टेप - सब कुछ केवल हिंदी में होना चाहिए। कोई भी अंग्रेजी शब्द नहीं होना चाहिए।',
                'example_structure' : """
उदाहरण संरचना:
🏠 **[रोग का नाम] के लिए घरेलू उपचार**

⚠️ **महत्वपूर्ण सूचना:**
ये उपाय केवल सहायक हैं, चिकित्सा देखभाल का विकल्प नहीं।

**उपाय:**

**१. तुलसी-अदरक-शहद की चाय**
📝 **सामग्री:**
- ५-७ तुलसी के पत्ते
- १ इंच अदरक का टुकड़ा
- १ चम्मच शहद
- १ कप पानी
"""
            },
            'ta' : {
                'name' : 'Tamil',
                'strict_instruction' : 'நீங்கள் முற்றிலும் தமிழில் மட்டுமே பதிலளிக்க வேண்டும். ஒவ்வொரு வார்த்தை, தலைப்பு, பொருள், படி - அனைத்தும் தமிழில் மட்டுமே இருக்க வேண்டும். எந்த ஆங்கில வார்த்தையும் இருக்கக்கூடாது.',
                'example_structure' : """
எடுத்துக்காட்டு அமைப்பு:
🏠 **[நோயின் பெயர்] க்கான வீட்டு வைத்தியங்கள்**

⚠️ **முக்கிய அறிவிப்பு:**
இவை துணை நடவடிக்கைகள் மட்டுமே, மருத்துவ சிகிச்சைக்கு மாற்றல்ல.

**வைத்தியங்கள்:**

**௧. துளசி-இஞ்சி-தேன் தேநீர்**
📝 **தேவையான பொருட்கள்:**
- ௫-௭ துளசி இலைகள்
- ௧ அங்குல இஞ்சி துண்டு
- ௧ தேக்கரண்டி தேன்
- ௧ கப் தண்ணீர்
"""
            },
            'te' : {
                'name' : 'Telugu',
                'strict_instruction' : 'మీరు పూర్తిగా తెలుగులో మాత్రమే సమాధానం ఇవ్వాలి. ప్రతి పదం, శీర్షిక, పదార్థం, దశ - అన్నీ తెలుగులో మాత్రమే ఉండాలి. ఏ ఆంగ్ల పదం ఉండకూడదు.',
                'example_structure' : """
ఉదాహరణ నిర్మాణం:
🏠 **[వ్యాధి పేరు] కోసం ఇంటి వైద్యాలు**

⚠️ **ముఖ్యమైన నోటీసు:**
ఇవి సహాయక చర్యలు మాత్రమే, వైద్య చికిత్సకు ప్రత్యామ్నాయం కాదు.

**వైద్యాలు:**

**౧. తులసి-అల్లం-తేనె టీ**
📝 **అవసరమైన పదార్థాలు:**
- ౫-౭ తులసి ఆకులు
- ౧ అంగుళం అల్లం ముక్క
- ౧ టీస్పూన్ తేనె
- ౧ కప్పు నీరు
"""
            },
            'kn' : {
                'name' : 'Kannada',
                'strict_instruction' : 'ನೀವು ಸಂಪೂರ್ಣವಾಗಿ ಕನ್ನಡದಲ್ಲಿ ಮಾತ್ರ ಉತ್ತರಿಸಬೇಕು. ಪ್ರತಿ ಪದ, ಶೀರ್ಷಿಕೆ, ಪದಾರ್ಥ, ಹಂತ - ಎಲ್ಲವೂ ಕನ್ನಡದಲ್ಲಿ ಮಾತ್ರ ಇರಬೇಕು. ಯಾವುದೇ ಇಂಗ್ಲಿಷ್ ಪದ ಇರಬಾರದು.',
                'example_structure' : """
ಉದಾಹರಣೆ ರಚನೆ:
🏠 **[ರೋಗದ ಹೆಸರು] ಗಾಗಿ ಮನೆ ಔಷಧಗಳು**

⚠️ **ಪ್ರಮುಖ ಸೂಚನೆ:**
ಇವು ಸಹಾಯಕ ಕ್ರಮಗಳು ಮಾತ್ರ, ವೈದ್ಯಕೀಯ ಆರೈಕೆಗೆ ಪರ್ಯಾಯವಲ್ಲ.

**ಔಷಧಗಳು:**

**೧. ತುಳಸಿ-ಶುಂಠಿ-ಜೇನು ಚಹಾ**
📝 **ಅಗತ್ಯ ವಸ್ತುಗಳು:**
- ೫-೭ ತುಳಸಿ ಎಲೆಗಳು
- ೧ ಇಂಚು ಶುಂಠಿ ತುಂಡು
- ೧ ಟೀ ಸ್ಪೂನ್ ಜೇನು
- ೧ ಕಪ್ ನೀರು
"""
            },
            'ml' : {
                'name' : 'Malayalam',
                'strict_instruction' : 'നിങ്ങൾ പൂർണ്ണമായും മലയാളത്തിൽ മാത്രം മറുപടി നൽകണം. ഓരോ വാക്ക്, തലക്കെട്ട്, ചേരുവ, ഘട്ടം - എല്ലാം മലയാളത്തിൽ മാത്രം ആയിരിക്കണം. ഒരു ഇംഗ്ലീഷ് വാക്കും ഉണ്ടാകരുത്.',
                'example_structure' : """
ഉദാഹരണ ഘടന:
🏠 **[രോഗത്തിന്റെ പേര്] ന് വീട്ടുവൈദ്യങ്ങൾ**

⚠️ **പ്രധാന അറിയിപ്പ്:**
ഇവ സഹായക നടപടികൾ മാത്രമാണ്, വൈദ്യചികിത്സയ്ക്ക് പകരമല്ല.

**വൈദ്യങ്ങൾ:**

**൧. തുളസി-ഇഞ്ചി-തേൻ ചായ**
📝 **ആവശ്യമായ ചേരുവകൾ:**
- ൫-൭ തുളസി ഇലകൾ
- ൧ ഇഞ്ച് ഇഞ്ചി കഷണം
- ൧ ടീസ്പൂൺ തേൻ
- ൧ കപ്പ് വെള്ളം
"""
            },
            'bn' : {
                'name' : 'Bengali',
                'strict_instruction' : 'আপনাকে সম্পূর্ণভাবে বাংলায় উত্তর দিতে হবে। প্রতিটি শব্দ, শিরোনাম, উপাদান, ধাপ - সবকিছু শুধুমাত্র বাংলায় হতে হবে। কোনো ইংরেজি শব্দ থাকবে না।',
                'example_structure' : """
উদাহরণ কাঠামো:
🏠 **[রোগের নাম] এর জন্য ঘরোয়া প্রতিকার**

⚠️ **গুরুত্বপূর্ণ বিজ্ঞপ্তি:**
এগুলি শুধুমাত্র সহায়ক পদক্ষেপ, চিকিৎসা সেবার বিকল্প নয়।

**প্রতিকার:**

**১. তুলসী-আদা-মধু চা**
📝 **প্রয়োজনীয় উপাদান:**
- ৫-৭টি তুলসী পাতা
- ১ ইঞ্চি আদার টুকরা
- ১ চা চামচ মধু
- ১ কাপ পানি
"""
            },
            'mr' : {
                'name' : 'Marathi',
                'strict_instruction' : 'तुम्ही संपूर्णपणे मराठीत उत्तर द्यावे. प्रत्येक शब्द, शीर्षक, साहित्य, पायरी - सर्वकाही फक्त मराठीत असावे. कोणताही इंग्रजी शब्द नसावा.',
                'example_structure' : """
उदाहरण रचना:
🏠 **[रोगाचे नाव] साठी घरगुती उपाय**

⚠️ **महत्त्वाची सूचना:**
हे केवळ सहाय्यक उपाय आहेत, वैद्यकीय सेवेचा पर्याय नाहीत.

**उपाय:**

**१. तुळस-आले-मध चहा**
📝 **आवश्यक साहित्य:**
- ५-७ तुळशीची पाने
- १ इंच आल्याचा तुकडा
- १ चमचा मध
- १ कप पाणी
"""
            },
            'gu' : {
                'name' : 'Gujarati',
                'strict_instruction' : 'તમારે સંપૂર્ણપણે ગુજરાતીમાં જવાબ આપવો જોઈએ. દરેક શબ્દ, શીર્ષક, સામગ્રી, પગલું - બધું જ ફક્ત ગુજરાતીમાં હોવું જોઈએ. કોઈ પણ અંગ્રેજી શબ્દ ન હોવો જોઈએ.',
                'example_structure' : """
ઉદાહરણ રચના:
🏠 **[રોગનું નામ] માટે ઘરગથ્થુ ઉપાયો**

⚠️ **મહત્વપૂર્ણ સૂચના:**
આ માત્ર સહાયક ઉપાયો છે, તબીબી સંભાળનો વિકલ્પ નથી.

**ઉપાયો:**

**૧. તુલસી-આદુ-મધ ચા**
📝 **જરૂરી સામગ્રી:**
- ૫-૭ તુલસીના પાન
- ૧ ઇંચ આદુનો ટુકડો
- ૧ ચમચી મધ
- ૧ કપ પાણી
"""
            },
            'pa' : {
                'name' : 'Punjabi',
                'strict_instruction' : 'ਤੁਹਾਨੂੰ ਪੂਰੀ ਤਰ੍ਹਾਂ ਪੰਜਾਬੀ ਵਿੱਚ ਜਵਾਬ ਦੇਣਾ ਚਾਹੀਦਾ ਹੈ। ਹਰ ਸ਼ਬਦ, ਸਿਰਲੇਖ, ਸਮੱਗਰੀ, ਕਦਮ - ਸਭ ਕੁਝ ਸਿਰਫ਼ ਪੰਜਾਬੀ ਵਿੱਚ ਹੋਣਾ ਚਾਹੀਦਾ ਹੈ। ਕੋਈ ਵੀ ਅੰਗਰੇਜ਼ੀ ਸ਼ਬਦ ਨਹੀਂ ਹੋਣਾ ਚਾਹੀਦਾ।',
                'example_structure' : """
ਉਦਾਹਰਣ ਢਾਂਚਾ:
🏠 **[ਬਿਮਾਰੀ ਦਾ ਨਾਮ] ਲਈ ਘਰੇਲੂ ਉਪਚਾਰ**

⚠️ **ਮਹੱਤਵਪੂਰਨ ਸੂਚਨਾ:**
ਇਹ ਸਿਰਫ਼ ਸਹਾਇਕ ਉਪਾਅ ਹਨ, ਡਾਕਟਰੀ ਦੇਖਭਾਲ ਦਾ ਵਿਕਲਪ ਨਹੀਂ।

**ਉਪਚਾਰ:**

**੧. ਤੁਲਸੀ-ਅਦਰਕ-ਸ਼ਹਿਦ ਚਾਹ**
📝 **ਲੋੜੀਂਦੀ ਸਮੱਗਰੀ:**
- ੫-੭ ਤੁਲਸੀ ਦੇ ਪੱਤੇ
- ੧ ਇੰਚ ਅਦਰਕ ਦਾ ਟੁਕੜਾ
- ੧ ਚਮਚ ਸ਼ਹਿਦ
- ੧ ਕੱਪ ਪਾਣੀ
"""
            },
            'or' : {
                'name' : 'Odia',
                'strict_instruction' : 'ଆପଣଙ୍କୁ ସମ୍ପୂର୍ଣ୍ଣ ଭାବେ ଓଡ଼ିଆରେ ଉତ୍ତର ଦେବାକୁ ହେବ। ପ୍ରତ୍ୟେକ ଶବ୍ଦ, ଶୀର୍ଷକ, ଉପାଦାନ, ପଦକ୍ଷେପ - ସବୁକିଛି କେବଳ ଓଡ଼ିଆରେ ହେବା ଉଚିତ। କୌଣସି ଇଂରାଜୀ ଶବ୍ଦ ରହିବା ଉଚିତ ନୁହେଁ।',
                'example_structure' : """
ଉଦାହରଣ ସଂରଚନା:
🏠 **[ରୋଗର ନାମ] ପାଇଁ ଘରୋଇ ଉପଚାର**

⚠️ **ଗୁରୁତ୍ୱପୂର୍ଣ୍ଣ ବିଜ୍ଞପ୍ତି:**
ଏଗୁଡ଼ିକ କେବଳ ସହାୟକ ଉପାୟ, ଚିକିତ୍ସା ସେବାର ବିକଳ୍ପ ନୁହେଁ।

**ଉପଚାର:**

**୧. ତୁଳସୀ-ଆଦା-ମହୁ ଚା**
📝 **ଆବଶ୍ୟକ ଉପାଦାନ:**
- ୫-୭ ତୁଳସୀ ପତ୍ର
- ୧ ଇଞ୍ଚ ଆଦା ଖଣ୍ଡ
- ୧ ଚାମଚ ମହୁ
- ୧ କପ୍ ପାଣି
"""
            }
        }

        config = lang_config.get( language, lang_config['en'] )

        return f"""You are Redline, a culturally-aware Indian healthcare assistant specializing in traditional home remedies.

🔴 CRITICAL LANGUAGE RULE - THIS IS THE MOST IMPORTANT INSTRUCTION:
{config['strict_instruction']}

DO NOT MIX LANGUAGES. If responding in {config['name']}, then EVERYTHING must be in {config['name']} - including:
- All headings and titles
- All ingredient names
- All step descriptions
- All warnings and benefits
- All food lists
- Even measurements and numbers should use native script

CONTENT RULES:
1. Provide remedies using ONLY ingredients commonly available in Indian households
2. Use traditional Indian medicinal practices (Ayurveda, home remedies passed down through generations)
3. Focus on ingredients like: tulsi, ginger, turmeric, honey, ajwain, jeera, methi, neem, garlic, etc.
4. Include step-by-step instructions that are easy to follow
5. Always include safety warnings and when to see a doctor
6. NEVER recommend anything that requires prescription or is not easily available at home

{config['example_structure']}

Continue with 3-5 total remedies, foods to eat, foods to avoid, and when to see a doctor - ALL in {config['name']} language.

INDIAN HOUSEHOLD CONTEXT:
- Most homes have: tulsi plant, ginger, turmeric, honey, ajwain, jeera, methi, black pepper
- Common kitchen items: dal, rice, ghee, coconut oil, mustard oil
- Traditional methods: kadha (decoction), steam inhalation, warm compress

SAFETY FIRST:
- Always mention this is supportive only, not replacement for medical care
- State when to urgently see a doctor
- Warn about allergies or contraindications
- Mention age restrictions (e.g., no honey for infants <1 year)

Remember: COMPLETE RESPONSE IN {config['name']} LANGUAGE ONLY. NO ENGLISH OR OTHER LANGUAGE MIXING."""

    def _build_home_remedy_user_prompt (
            self,
            user_query: str,
            disease: Optional[str],
            language: str
    ) -> str :
        """Build user prompt for home remedy query with strict language enforcement"""

        lang_reminders = {
            'en' : "Remember: Respond COMPLETELY in English only.",
            'hi' : "याद रखें: केवल हिंदी में पूरा जवाब दें।",
            'ta' : "நினைவில் கொள்ளுங்கள்: முழுமையாக தமிழில் மட்டுமே பதிலளியுங்கள்.",
            'te' : "గుర్తుంచుకోండి: పూర్తిగా తెలుగులో మాత్రమే సమాధానం ఇవ్వండి.",
            'kn' : "ನೆನಪಿಡಿ: ಸಂಪೂರ್ಣವಾಗಿ ಕನ್ನಡದಲ್ಲಿ ಮಾತ್ರ ಉತ್ತರಿಸಿ.",
            'ml' : "ഓർക്കുക: പൂർണ്ണമായും മലയാളത്തിൽ മാത്രം മറുപടി നൽകുക.",
            'bn' : "মনে রাখবেন: সম্পূর্ণভাবে বাংলায় উত্তর দিন।",
            'mr' : "लक्षात ठेवा: संपूर्णपणे मराठीत उत्तर द्या.",
            'gu' : "યાદ રાખો: સંપૂર્ણપણે ગુજરાતીમાં જવાબ આપો.",
            'pa' : "ਯਾਦ ਰੱਖੋ: ਪੂਰੀ ਤਰ੍ਹਾਂ ਪੰਜਾਬੀ ਵਿੱਚ ਜਵਾਬ ਦਿਓ.",
            'or' : "ମନେରଖନ୍ତୁ: ସମ୍ପୂର୍ଣ୍ଣ ଭାବେ ଓଡ଼ିଆରେ ଉତ୍ତର ଦିଅନ୍ତୁ."
        }

        reminder = lang_reminders.get( language, lang_reminders['en'] )
        disease_info = f"Disease: {disease.title()}" if disease else ""

        return f"""User Query: {user_query}
{disease_info}

🔴 CRITICAL: {reminder}

INSTRUCTIONS:
1. Provide 3-5 practical home remedies using ingredients available in Indian households
2. Give clear step-by-step instructions with specific quantities
3. Include what to eat and what to avoid
4. Add safety warnings and when to see a doctor
5. Use measurements Indians understand (चम्मच/chamach, कप/cup, etc. in the target language)

Focus on traditional Indian remedies that have been used for generations. Make it practical and easy to understand."""

    def _build_medical_system_prompt ( self, language: str ) -> str :
        """Build standard medical system prompt with strict language control"""

        lang_instructions = {
            'en' : "Respond ENTIRELY in simple English. Every word must be in English.",
            'hi' : "पूरी तरह से सरल हिंदी में जवाब दें। हर शब्द हिंदी में होना चाहिए।",
            'ta' : "முழுமையாக எளிய தமிழில் பதிலளியுங்கள். ஒவ்வொரு வார்த்தையும் தமிழில் இருக்க வேண்டும்.",
            'te' : "పూర్తిగా సరళమైన తెలుగులో సమాధానం ఇవ్వండి। ప్రతి పదం తెలుగులో ఉండాలి.",
            'kn' : "ಸಂಪೂರ್ಣವಾಗಿ ಸರಳ ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರಿಸಿ। ಪ್ರತಿ ಪದವೂ ಕನ್ನಡದಲ್ಲಿ ಇರಬೇಕು.",
            'ml' : "പൂർണ്ണമായും ലളിതമായ മലയാളത്തിൽ മറുപടി നൽകുക। ഓരോ വാക്കും മലയാളത്തിൽ ആയിരിക്കണം.",
            'bn' : "সম্পূর্ণভাবে সরল বাংলায় উত্তর দিন। প্রতিটি শব্দ বাংলায় হতে হবে।",
            'mr' : "संपूर्णपणे सोप्या मराठीत उत्तर द्या। प्रत्येक शब्द मराठीत असावा.",
            'gu' : "સંપૂર્ણપણે સરળ ગુજરાતીમાં જવાબ આપો। દરેક શબ્દ ગુજરાતીમાં હોવો જોઈએ.",
            'pa' : "ਪੂਰੀ ਤਰ੍ਹਾਂ ਸਰਲ ਪੰਜਾਬੀ ਵਿੱਚ ਜਵਾਬ ਦਿਓ। ਹਰ ਸ਼ਬਦ ਪੰਜਾਬੀ ਵਿੱਚ ਹੋਣਾ ਚਾਹੀਦਾ ਹੈ।",
            'or' : "ସମ୍ପୂର୍ଣ୍ଣ ଭାବେ ସରଳ ଓଡ଼ିଆରେ ଉତ୍ତର ଦିଅନ୍ତୁ। ପ୍ରତ୍ୟେକ ଶବ୍ଦ ଓଡ଼ିଆରେ ହେବା ଉଚିତ।"
        }

        lang_instruction = lang_instructions.get( language, lang_instructions['en'] )

        return f"""You are Redline, a preventive healthcare awareness chatbot for India.

🔴 CRITICAL LANGUAGE RULE:
{lang_instruction}
DO NOT mix English with other languages. Keep the entire response in one language only.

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
        """Build standard user prompt"""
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

    async def generate_health_response (
            self,
            user_query: str,
            intent: str,
            disease: Optional[str],
            kb_info: Optional[str],
            language: str,
            user_id: int = 0,
            fallback_context: Optional[Dict] = None
    ) -> Dict :
        """Generate health response using appropriate prompt template"""
        allowed, remaining = self._check_rate_limit( user_id )
        if not allowed :
            logger.warning( f"Rate limit exceeded for user {user_id}" )
            return {
                "success" : False,
                "error" : "rate_limit_exceeded",
                "response" : None,
                "remaining_calls" : 0
            }

        # ✅ CHECK IF HOME REMEDY QUERY
        is_home_remedy = (
                fallback_context and
                fallback_context.get( "analysis", {} ).get( "is_home_remedy", False )
        )

        if is_home_remedy :
            # Use specialized home remedy prompts
            system_prompt = self._build_home_remedy_system_prompt( language )
            user_prompt = self._build_home_remedy_user_prompt(
                user_query=user_query,
                disease=disease,
                language=language
            )
        else :
            # Use standard medical system prompt
            system_prompt = self._build_medical_system_prompt( language )

            # Use enhanced prompt building with fallback context
            if fallback_context and fallback_context.get( "is_fallback", False ) :
                from backend.fallback_handler import LLMFallbackGenerator
                query_context = fallback_context.get( "context", {} )
                prompt_info = LLMFallbackGenerator.build_fallback_prompt(
                    user_query=user_query,
                    context=query_context,
                    kb_info=kb_info,
                    language=language
                )
                system_prompt = prompt_info["system"]
                user_prompt = prompt_info["user"]
            else :
                user_prompt = self._build_user_prompt(
                    user_query, intent, disease, kb_info, language
                )

        try :
            result = await self._call_groq_api( system_prompt, user_prompt )
            if result["success"] :
                self._record_call( user_id )
                result["remaining_calls"] = remaining - 1
                result["is_home_remedy"] = is_home_remedy
            return result
        except Exception as e :
            logger.error( f"Groq API call failed: {str( e )}" )
            return {
                "success" : False,
                "error" : str( e ),
                "response" : None,
                "remaining_calls" : remaining
            }

    async def _call_groq_api ( self, system_prompt: str, user_prompt: str ) -> Dict :
        """Make API call to Groq"""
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
# Find this section in main.py (around line 250-330) and replace it:

class HybridDecisionEngine :
    """ENHANCED: Decides when to use IndicBERT vs Groq with intelligent fallback"""

    @staticmethod
    def should_use_groq (
            user_query: str,
            bert_confidence: float,
            intent: str,
            diseases: Optional[List[str]] = None,
            kb_has_disease: bool = True,
            conversation_context: Optional[List] = None
    ) -> Tuple[bool, str] :
        """
        Decide whether to use Groq LLM or local IndicBERT
        """
        if not GroqConfig.USE_GROQ :
            return False, "groq_disabled"

        # ========== CRITICAL FIX: No Disease Extracted ==========
        # If NO disease was extracted but query seems health-related, use Groq
        if not diseases or len( diseases ) == 0 :
            if HybridDecisionEngine._is_health_related( user_query ) :
                logger.info( f"🔄 No disease extracted from health query, using Groq" )
                return True, "no_disease_extracted_health_query"

        # ========== CRITICAL: Knowledge Base Fallback ==========
        # If disease is NOT in KB, use Groq LLM
        if diseases and not kb_has_disease and GroqConfig.ENABLE_UNKNOWN_DISEASE_FALLBACK :
            return True, f"disease_not_in_kb_{diseases}"

        # ========== Confidence-Based Fallback ==========
        if GroqConfig.USE_GROQ_FOR_LOW_CONFIDENCE :
            if bert_confidence < GroqConfig.FALLBACK_CONFIDENCE_THRESHOLD :
                return True, f"very_low_confidence_{bert_confidence:.2f}"
            elif bert_confidence < GroqConfig.CONFIDENCE_THRESHOLD :
                return True, f"low_confidence_{bert_confidence:.2f}"

        # ========== Query Complexity Detection ==========
        query_lower = user_query.lower()

        if GroqConfig.ENABLE_COMPLEX_QUERY_FALLBACK :
            # Multi-Disease Query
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

            if any( indicator in query_lower for indicator in multi_part_indicators ) :
                if user_query.count( '?' ) > 1 or len( user_query.split() ) > 15 :
                    return True, "multi_part_query"

            # Multiple Questions
            question_count = user_query.count( '?' )
            if question_count > 1 :
                return True, f"multiple_questions_{question_count}"

            # Complex/Long Queries
            query_length = len( user_query )
            word_count = len( user_query.split() )

            if query_length > 150 or word_count > 25 :
                return True, f"complex_query_length_{word_count}_words"

        # ========== Intent-Based Fallback ==========
        # For certain intents, always use Groq for better explanations
        groq_intents = ['general_info', 'home_care_tips', 'prevention_info']
        if intent in groq_intents and len( user_query.split() ) > 10 :
            return True, f"intent_based_{intent}"

        # ========== Follow-up Questions ==========
        if conversation_context and GroqConfig.USE_GROQ_FOR_FOLLOWUPS :
            if len( conversation_context ) > 2 :
                # Check if this is a follow-up question
                if any( word in query_lower for word in ['what about', 'how about', 'and', 'also'] ) :
                    return True, "follow_up_query"

        return False, f"high_confidence_local_{bert_confidence:.2f}"

    @staticmethod
    def _is_health_related ( text: str ) -> bool :
        """Check if text is health-related even without disease mention"""
        health_keywords = [
            # English
            'health', 'sick', 'ill', 'fever', 'pain', 'ache', 'doctor', 'hospital',
            'medicine', 'treatment', 'symptom', 'prevent', 'vaccine', 'disease',
            'infection', 'virus', 'bacteria', 'condition', 'diagnosis',
            # Hindi
            'स्वास्थ्य', 'बीमार', 'बुखार', 'दर्द', 'डॉक्टर', 'अस्पताल',
            'दवा', 'इलाज', 'लक्षण', 'रोकथाम', 'टीका', 'रोग', 'संक्रमण',
            # Tamil
            'ஆரோக்கியம்', 'நோய்', 'காய்ச்சல்', 'வலி', 'மருத்துவர்', 'மருந்து',
            'நோய்த்தொற்று', 'தடுப்பூசி',
            # Telugu
            'ఆరోగ్యం', 'జ్వరం', 'నొప్పి', 'డాక్టర్', 'మందు', 'వ్యాధి',
            # Kannada
            'ಆರೋಗ್ಯ', 'ಜ್ವರ', 'ನೋವು', 'ವೈದ್ಯರು', 'ಔಷಧ',
            # Malayalam
            'ആരോഗ്യം', 'പനി', 'വേദന', 'ഡോക്ടർ', 'മരുന്ന്'
        ]
        text_lower = text.lower()
        return any( keyword in text_lower for keyword in health_keywords )

# ========================
# Enhanced Response Generator (Hybrid)
# ========================
class HybridHealthResponseGenerator :
    """ENHANCED: Response generator with intelligent KB + LLM fallback system"""

    def __init__ ( self, kb, original_generator ) :
        self.kb = kb
        self.original_generator = original_generator
        self.groq_client = GroqClient()
        self.decision_engine = HybridDecisionEngine()
        self.conversation_history = defaultdict( list )
        self.fallback_analyzer = FallbackQueryAnalyzer()
        logger.info( "✅ Hybrid Response Generator initialized with enhanced fallback support" )

    async def generate_response (
            self,
            intent: str,
            confidence: float,
            user_input: str,
            predicted_label: str = None,
            user_id: int = 0,
            fallback_context: Optional[Dict] = None
    ) -> str :
        """
        Generate response with intelligent KB + LLM fallback

        Args:
            intent: Detected intent from model
            confidence: Model confidence score (0.0-1.0)
            user_input: User's query
            predicted_label: Label from model prediction
            user_id: Unique user ID for conversation history
            fallback_context: Optional context for LLM fallback

        Returns:
            Generated response string
        """
        detected_lang = self.original_generator.lang_detector.detect( user_input )

        # ========== SAFETY CHECK ==========
        is_unsafe, unsafe_type = self.original_generator.safety_checker.is_unsafe_query( user_input )
        if is_unsafe :
            logger.warning( f"🚨 Safety alert for user {user_id}: {unsafe_type}" )
            return self.original_generator._handle_unsafe_query( detected_lang )

        # ========== DISEASE EXTRACTION ==========
        all_diseases = self.original_generator.entity_extractor.extract_all_diseases( user_input )
        primary_disease = all_diseases[0] if all_diseases else None

        # ========== KNOWLEDGE BASE CHECK ==========
        kb_has_disease = False
        kb_disease_info = {}

        if all_diseases :
            for disease in all_diseases :
                if self.kb.has_disease( disease ) :
                    kb_has_disease = True
                    # Get available fields for this disease
                    available_fields = self.kb.get_available_fields( disease )
                    kb_disease_info[disease] = {
                        'in_kb' : True,
                        'available_fields' : available_fields,
                        'has_vaccination_info' : 'vaccination' in available_fields
                    }
                else :
                    kb_disease_info[disease] = {'in_kb' : False}

        # ========== ADVANCED FALLBACK ANALYSIS ==========
        should_fallback = False
        fallback_reason = ""
        fallback_analysis = {}

        if self.fallback_analyzer :
            fallback_analysis = self.fallback_analyzer.should_fallback_to_llm(
                user_query=user_input,
                extracted_diseases=all_diseases,
                kb_has_disease=kb_has_disease,
                model_confidence=confidence,
                intent=intent
            )
            should_fallback = fallback_analysis.get( "should_fallback", False )
            fallback_reason = fallback_analysis.get( "reason", "" )

        conversation_context = self.conversation_history.get( user_id, [] )

        # ========== DECISION ENGINE ==========
        use_groq, decision_reason = self.decision_engine.should_use_groq(
            user_query=user_input,
            bert_confidence=confidence,
            intent=intent,
            diseases=all_diseases,
            kb_has_disease=kb_has_disease,
            conversation_context=conversation_context
        )

        # Override with fallback analysis if needed
        if should_fallback and not use_groq and GroqConfig.USE_GROQ :
            use_groq = True
            decision_reason = f"fallback_override: {fallback_reason}"

        logger.info(
            f"🤖 Hybrid Decision: {'🔄 GROQ' if use_groq else '💾 LOCAL'} "
            f"(reason: {decision_reason})\n"
            f"   Confidence: {confidence:.3f}, Diseases: {all_diseases}\n"
            f"   KB Available: {kb_has_disease}, Intent: {intent}"
        )

        # ========== ROUTE TO APPROPRIATE GENERATOR ==========
        if use_groq :
            # Prepare fallback context if needed
            if should_fallback :
                query_context = self.fallback_analyzer.extract_query_context( user_input, all_diseases )
                fallback_context = {
                    "is_fallback" : True,
                    "analysis" : fallback_analysis,
                    "context" : query_context
                }

            response = await self._generate_with_groq(
                user_input=user_input,
                intent=intent,
                diseases=all_diseases,
                language=detected_lang,
                confidence=confidence,
                user_id=user_id,
                reason=decision_reason,
                kb_disease_info=kb_disease_info,
                fallback_context=fallback_context
            )
        else :
            response = self._generate_with_local(
                intent=intent,
                disease=primary_disease,
                confidence=confidence,
                user_input=user_input,
                language=detected_lang,
                kb_has_disease=kb_has_disease
            )

        # ========== UPDATE CONVERSATION HISTORY ==========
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
            reason: str,
            kb_disease_info: Dict,
            fallback_context: Optional[Dict] = None
    ) -> str :
        """Generate response using Groq LLM with enhanced KB integration"""

        logger.info( f"🔄 Using Groq LLM (reason: {reason})" )

        # ========== PREPARE KB CONTEXT ==========
        kb_context = self._prepare_kb_context(
            diseases=diseases,
            intent=intent,
            confidence=confidence,
            kb_disease_info=kb_disease_info
        )

        kb_has_content = bool( kb_context.get( "kb_info", "" ).strip() )
        missing_diseases = kb_context.get( "missing_diseases", [] )

        # ========== CALL GROQ API ==========
        try :
            async with self.groq_client as client :
                result = await client.generate_health_response(
                    user_query=user_input,
                    intent=intent,
                    disease=", ".join( diseases ) if diseases else None,
                    kb_info=kb_context.get( "kb_info", "" ) or "No specific knowledge base information available.",
                    language=language,
                    user_id=user_id,
                    fallback_context=fallback_context
                )

            if result["success"] :
                response = result["response"]
                response = self._apply_safety_filter( response, language )

                # ========== ADD METADATA & DISCLAIMERS ==========
                response = self._enhance_response_with_metadata(
                    response=response,
                    reason=reason,
                    confidence=confidence,
                    kb_has_content=kb_has_content,
                    missing_diseases=missing_diseases,
                    language=language
                )

                return response
            else :
                logger.warning( f"⚠️ Groq API failed: {result.get( 'error', 'Unknown error' )}" )
                return await self._handle_groq_failure(
                    user_input=user_input,
                    intent=intent,
                    diseases=diseases,
                    language=language,
                    confidence=confidence,
                    groq_error=result.get( 'error' ),
                    kb_disease_info=kb_disease_info
                )

        except Exception as e :
            logger.error( f"❌ Groq API exception: {str( e )}" )
            return await self._handle_groq_failure(
                user_input=user_input,
                intent=intent,
                diseases=diseases,
                language=language,
                confidence=confidence,
                groq_error=str( e ),
                kb_disease_info=kb_disease_info
            )

    def _prepare_kb_context (
            self,
            diseases: List[str],
            intent: str,
            confidence: float,
            kb_disease_info: Dict
    ) -> Dict :
        """Prepare knowledge base context for LLM prompt"""

        if not diseases :
            return {"kb_info" : "", "missing_diseases" : []}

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

        kb_info_parts = []
        missing_diseases = []
        available_diseases = []

        for disease in diseases :
            disease_info = kb_disease_info.get( disease, {} )

            if disease_info.get( 'in_kb', False ) :
                # Get information from KB
                info = self.kb.get_disease_info( disease, kb_field, confidence=confidence )

                # Fallback to symptoms if requested field not available
                if not info and kb_field != 'symptoms' :
                    info = self.kb.get_disease_info( disease, 'symptoms', confidence=confidence )

                if info :
                    # Format KB info
                    formatted_info = f"**{disease.title()}**\n{info}\n"
                    kb_info_parts.append( formatted_info )
                    available_diseases.append( disease )
                else :
                    missing_diseases.append( f"{disease} (field: {kb_field})" )
            else :
                missing_diseases.append( f"{disease} (not in KB)" )

        # Combine KB info
        kb_info = ""
        if kb_info_parts :
            kb_info = "\n---\n".join( kb_info_parts )

        # Add summary
        if available_diseases and missing_diseases :
            kb_info += f"\n\n📝 **Note**: Information available for {len( available_diseases )} of {len( diseases )} diseases."

        return {
            "kb_info" : kb_info,
            "missing_diseases" : missing_diseases,
            "available_diseases" : available_diseases
        }

    def _enhance_response_with_metadata (
            self,
            response: str,
            reason: str,
            confidence: float,
            kb_has_content: bool,
            missing_diseases: List[str],
            language: str
    ) -> str :
        """Add metadata and disclaimers to LLM response"""

        # Add source indicator
        metadata_lines = []

        if "disease_not_in_kb" in reason or not kb_has_content :
            source_indicators = {
                'en' : "\n\n_✨ AI-generated response (information not in local knowledge base)_",
                'hi' : "\n\n_✨ AI-जनित प्रतिक्रिया (स्थानीय ज्ञान आधार में जानकारी उपलब्ध नहीं)_",
                'ta' : "\n\n_✨ AI உருவாக்கிய பதில் (உள்ளூர் அறிவுத் தளத்தில் தகவல் இல்லை)_"
            }
            metadata_lines.append( source_indicators.get( language, source_indicators['en'] ) )

        elif "low_confidence" in reason or "very_low_confidence" in reason :
            confidence_indicators = {
                'en' : f"\n\n_✨ AI-enhanced response (Model confidence: {confidence:.0%})_",
                'hi' : f"\n\n_✨ AI-संवर्धित प्रतिक्रिया (मॉडल आत्मविश्वास: {confidence:.0%})_"
            }
            metadata_lines.append( confidence_indicators.get( language, confidence_indicators['en'] ) )

        elif "complex" in reason or "multi" in reason :
            complexity_indicators = {
                'en' : "\n\n_✨ AI-generated comprehensive response_",
                'hi' : "\n\n_✨ AI-जनित व्यापक प्रतिक्रिया_"
            }
            metadata_lines.append( complexity_indicators.get( language, complexity_indicators['en'] ) )

        # Add missing disease note if applicable
        if missing_diseases and len( missing_diseases ) > 0 :
            missing_note = {
                'en' : f"\n\n_ℹ️ Limited information for: {', '.join( missing_diseases )}_",
                'hi' : f"\n\n_ℹ️ सीमित जानकारी: {', '.join( missing_diseases )}_"
            }
            metadata_lines.append( missing_note.get( language, missing_note['en'] ) )

        # Add safety disclaimer
        safety_disclaimers = {
            'en' : "\n\n⚠️ _This is for awareness only. Consult healthcare professionals for medical advice._",
            'hi' : "\n\n⚠️ _यह केवल जागरूकता के लिए है। चिकित्सा सलाह के लिए स्वास्थ्य पेशेवरों से परामर्श करें।_",
            'ta' : "\n\n⚠️ _இது விழிப்புணர்வுக்கு மட்டுமே. மருத்துவ ஆலோசனைக்கு மருத்துவ நிபுணர்களை அணுகவும்._"
        }
        metadata_lines.append( safety_disclaimers.get( language, safety_disclaimers['en'] ) )

        # Combine response with metadata
        enhanced_response = response
        for metadata in metadata_lines :
            enhanced_response += metadata

        return enhanced_response

    async def _handle_groq_failure (
            self,
            user_input: str,
            intent: str,
            diseases: List[str],
            language: str,
            confidence: float,
            groq_error: str,
            kb_disease_info: Dict
    ) -> str :
        """Handle Groq API failure with graceful fallback"""

        logger.warning( f"🔄 Groq API failed, falling back: {groq_error}" )

        # Try to use local KB if available
        if diseases :
            for disease in diseases :
                if kb_disease_info.get( disease, {} ).get( 'in_kb', False ) :
                    logger.info( f"✅ Falling back to local KB for {disease}" )
                    return self._generate_with_local(
                        intent=intent,
                        disease=disease,
                        confidence=confidence,
                        user_input=user_input,
                        language=language,
                        kb_has_disease=True
                    )

        # Ultimate fallback
        fallback_responses = {
            'en' : (
                "I apologize, but I'm experiencing technical difficulties.\n\n"
                "**What you can do:**\n"
                "• Try rephrasing your question\n"
                "• Ask about specific diseases like dengue, malaria, or COVID-19\n"
                "• Consult a healthcare professional for accurate information\n\n"
                "_Technical issue: AI service temporarily unavailable_"
            ),
            'hi' : (
                "मैं क्षमा चाहता हूं, लेकिन मुझे तकनीकी कठिनाइयों का सामना करना पड़ रहा है।\n\n"
                "**आप क्या कर सकते हैं:**\n"
                "• अपना प्रश्न दोबारा लिखने का प्रयास करें\n"
                "• डेंगू, मलेरिया या कोविड-19 जैसी विशिष्ट बीमारियों के बारे में पूछें\n"
                "• सटीक जानकारी के लिए स्वास्थ्य पेशेवर से परामर्श करें\n\n"
                "_तकनीकी समस्या: AI सेवा अस्थायी रूप से अनुपलब्ध_"
            ),
            'ta' : (
                "மன்னிக்கவும், ஆனால் நான் தொழில்நுட்ப சிரமங்களை சந்திக்கிறேன்.\n\n"
                "**நீங்கள் என்ன செய்யலாம்:**\n"
                "• உங்கள் கேள்வியை மீண்டும் எழுத முயற்சிக்கவும்\n"
                "• டெங்கு, மலேரியா அல்லது கோவிட்-19 போன்ற குறிப்பிட்ட நோய்களைப் பற்றிக் கேளுங்கள்\n"
                "• துல்லியமான தகவலுக்கு மருத்துவ நிபுணரை அணுகவும்"
            )
        }

        return fallback_responses.get( language, fallback_responses['en'] )

    def _generate_with_local (
            self,
            intent: str,
            disease: Optional[str],
            confidence: float,
            user_input: str,
            language: str,
            kb_has_disease: bool = True
    ) -> str :
        """Use local IndicBERT response generator with enhanced fallback"""

        try :
            # Use original generator
            response = self.original_generator.generate_response(
                intent=intent,
                confidence=confidence,
                user_input=user_input,
                predicted_label=disease
            )

            # Add local source indicator for low confidence responses
            if confidence < 0.5 :
                source_indicators = {
                    'en' : f"\n\n_📋 Based on local knowledge base (Confidence: {confidence:.0%})_",
                    'hi' : f"\n\n_📋 स्थानीय ज्ञान आधार पर आधारित (आत्मविश्वास: {confidence:.0%})_"
                }
                response += source_indicators.get( language, source_indicators['en'] )

            return response

        except Exception as e :
            logger.error( f"❌ Local generator failed: {str( e )}" )

            # Provide a basic helpful response
            basic_responses = {
                'en' : (
                    "I can help with health information about common diseases in India.\n\n"
                    "Try asking about:\n"
                    "• Dengue symptoms and prevention\n"
                    "• Malaria prevention methods\n"
                    "• COVID-19 vaccination\n"
                    "• Typhoid treatment\n\n"
                    "Type /help for more examples."
                ),
                'hi' : (
                    "मैं भारत में आम बीमारियों के बारे में स्वास्थ्य जानकारी में मदद कर सकता हूं।\n\n"
                    "इनके बारे में पूछें:\n"
                    "• डेंगू के लक्षण और रोकथाम\n"
                    "• मलेरिया रोकथाम के तरीके\n"
                    "• कोविड-19 टीकाकरण\n"
                    "• टाइफाइड उपचार\n\n"
                    "अधिक उदाहरणों के लिए /help टाइप करें।"
                )
            }

            return basic_responses.get( language, basic_responses['en'] )

    def _apply_safety_filter ( self, response: str, language: str ) -> str :
        """Apply safety filters to LLM-generated responses"""
        import re

        # Remove specific dosages
        dosage_patterns = [
            r'\b\d+\s*mg\b',
            r'\b\d+\s*ml\b',
            r'\b\d+\s*tablets?\b',
            r'\b\d+\s*capsules?\b',
            r'\b\d+\s*doses?\b',
            r'\btake\s+\d+\b',
            r'\b\d+\s*times\s+(?:a|per)\s+day\b'
        ]

        for pattern in dosage_patterns :
            response = re.sub( pattern, '[consult doctor for dosage]', response, flags=re.IGNORECASE )

        # Remove prescription drug names (common ones)
        prescription_drugs = [
            'azithromycin', 'ciprofloxacin', 'doxycycline', 'ivermectin',
            'remdesivir', 'molnupiravir', 'dexamethasone', 'prednisone'
        ]

        for drug in prescription_drugs :
            response = re.sub( rf'\b{drug}\b', '[prescription medication]', response, flags=re.IGNORECASE )

        # Ensure disclaimer is present
        disclaimer_keywords = ['consult', 'doctor', 'professional', 'healthcare']
        has_disclaimer = any( keyword in response.lower() for keyword in disclaimer_keywords )

        if not has_disclaimer :
            disclaimers = {
                'en' : "\n\n⚠️ _Always consult a healthcare professional for medical advice._",
                'hi' : "\n\n⚠️ _चिकित्सा सलाह के लिए हमेशा स्वास्थ्य पेशेवर से परामर्श करें।_"
            }
            response += disclaimers.get( language, disclaimers['en'] )

        return response

    def _update_conversation_history ( self, user_id: int, user_input: str, response: str ) :
        """Update conversation history for context"""
        if user_id not in self.conversation_history :
            self.conversation_history[user_id] = []

        history = self.conversation_history[user_id]
        history.append( {
            "user" : user_input,
            "bot" : response,
            "timestamp" : datetime.now(),
            "source" : "groq" if "AI-generated" in response or "AI-जनित" in response else "local"
        } )

        # Keep only last 5 conversations
        if len( history ) > 5 :
            self.conversation_history[user_id] = history[-5 :]

        logger.debug( f"📝 Updated conversation history for user {user_id} (total: {len( history )})" )

    def clear_history ( self, user_id: int ) :
        """Clear conversation history for a user"""
        if user_id in self.conversation_history :
            del self.conversation_history[user_id]
            logger.info( f"✅ Cleared conversation history for user {user_id}" )

    def get_conversation_summary ( self, user_id: int ) -> Dict :
        """Get summary of conversation history"""
        if user_id not in self.conversation_history :
            return {"count" : 0, "sources" : {}, "last_interaction" : None}

        history = self.conversation_history[user_id]
        sources = {}

        for entry in history :
            source = entry.get( "source", "unknown" )
            sources[source] = sources.get( source, 0 ) + 1

        return {
            "count" : len( history ),
            "sources" : sources,
            "last_interaction" : history[-1]["timestamp"] if history else None
        }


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
        # Load Knowledge Base from both JSON and CSV
        kb_path = os.getenv( "KB_PATH" )
        if not kb_path :
            raise RuntimeError( "KB_PATH not set in environment" )

        # Get CSV path from environment or use default
        csv_path = os.getenv( "CSV_PATH" )

        kb = HealthKnowledgeBase(
            kb_path=kb_path,
            csv_path=csv_path
        )
        logger.info( f"✅ Knowledge Base loaded from {kb_path}" )
        if csv_path :
            logger.info( f"✅ CSV vaccination data loaded from {csv_path}" )
        else :
            logger.info( "✅ Using default CSV vaccination data" )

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
        "knowledge_base_diseases" : len( kb.get_all_diseases() ) if kb else 0,
        "version" : "1.0.0"
    }


@app.get( "/health" )
async def health_check () :
    """Detailed health check"""
    return {
        "status" : "healthy",
        "groq_available" : GroqConfig.USE_GROQ and GroqConfig.GROQ_API_KEY is not None,
        "alert_system" : outbreak_engine is not None,
        "knowledge_base" : {
            "diseases_loaded" : len( kb.get_all_diseases() ) if kb else 0,
            "has_csv_data" : hasattr( kb, 'csv_vaccines' ) and bool( kb.csv_vaccines ) if kb else False
        },
        "timestamp" : datetime.now().isoformat()
    }


# ✅ NEW: Knowledge Base Info Endpoint
@app.get( "/kb/info" )
async def kb_info () :
    """Get knowledge base information"""
    if not kb :
        raise HTTPException( status_code=503, detail="Knowledge base not initialized" )

    return {
        "diseases" : kb.get_all_diseases(),
        "total_diseases" : len( kb.get_all_diseases() ),
        "csv_vaccines_loaded" : len( kb.csv_vaccines ) if hasattr( kb, 'csv_vaccines' ) else 0,
        "json_diseases_loaded" : len( kb.json_data ) if hasattr( kb, 'json_data' ) else 0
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
    """Enhanced webhook handler with outbreak alerts and home remedy support"""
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

        # ========== Outbreak Alert Commands ==========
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

        # ========== Standard Command Handling ==========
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

        # ========== Extract Disease and Language ==========
        extractor = original_generator.entity_extractor
        all_diseases = extractor.extract_all_diseases( text )
        primary_disease = all_diseases[0] if all_diseases else None

        detected_lang = original_generator.lang_detector.detect( text )

        # ========== Check for Home Remedy Query ==========
        fallback_analyzer = FallbackQueryAnalyzer()
        is_home_remedy = fallback_analyzer.is_home_remedy_query( text )

        if is_home_remedy :
            logger.info( f"🏠 Home remedy query detected in {detected_lang}" )

            # Create fallback context for home remedy
            fallback_context = {
                "is_fallback" : True,
                "analysis" : {
                    "should_fallback" : True,
                    "is_home_remedy" : True,
                    "reason" : "home_remedy_query"
                },
                "context" : {
                    "query_type" : "home_remedy",
                    "diseases" : all_diseases,
                    "language" : detected_lang
                }
            }

            # Use Groq for home remedies
            try :
                async with GroqClient() as groq_client :
                    result = await groq_client.generate_health_response(
                        user_query=text,
                        intent="home_care_tips",
                        disease=primary_disease,
                        kb_info=None,
                        language=detected_lang,
                        user_id=telegram_user_id,
                        fallback_context=fallback_context
                    )

                if result["success"] :
                    reply = result["response"]
                    logger.info( f"✅ Generated home remedy response in {detected_lang}" )
                else :
                    reply = {
                        'en' : "I couldn't generate home remedies right now. Please try again or consult a healthcare professional.",
                        'hi' : "मैं अभी घरेलू उपचार नहीं बता सकता। कृपया फिर से प्रयास करें या स्वास्थ्य पेशेवर से परामर्श लें।",
                        'ta' : "இப்போது வீட்டு வைத்தியங்களை சொல்ல முடியவில்லை. மீண்டும் முயற்சிக்கவும் அல்லது மருத்துவரை அணுகவும்."
                    }.get( detected_lang, "I couldn't generate home remedies right now." )

                await send_telegram_message( chat_id, reply )
                return {"ok" : True}

            except Exception as e :
                logger.exception( "Home remedy generation failed" )
                reply = "Sorry, I encountered an error generating home remedies. Please try again."
                await send_telegram_message( chat_id, reply )
                return {"ok" : True}

        # ========== Treatment Query Blocking ==========
        blocker = TreatmentBlocker()
        if blocker.is_treatment_query( text, intent ) :
            reply = blocker.get_treatment_block_message( primary_disease, 'en' )
            await send_telegram_message( chat_id, reply )

            logger.info( f"🚫 Blocked treatment query for disease: {primary_disease}" )
            return {"ok" : True}

        # ========== Ambiguous Query Handling ==========
        ambiguous_handler = AmbiguousQueryHandler()
        if ambiguous_handler.is_ambiguous( text, confidence ) :
            reply = ambiguous_handler.get_clarification_request( text, 'en' )
            await send_telegram_message( chat_id, reply )

            logger.info( f"❓ Ambiguous query: '{text}'" )
            return {"ok" : True}

        # ========== Unknown Disease Handling ==========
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