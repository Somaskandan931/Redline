"""
Fallback Handler for Redline Health Bot
Handles cases where queries can't be answered by local KB/model
"""

import logging
from typing import Optional, List, Dict, Any
import re

logger = logging.getLogger( __name__ )


class FallbackQueryAnalyzer :
    """Analyze queries to determine if fallback to LLM is needed"""

    @staticmethod
    def is_home_remedy_query ( text: str ) -> bool :
        """Detect if user is asking for home remedies"""
        text_lower = text.lower()

        home_remedy_keywords = [
            # English
            'home remedy', 'home remedies', 'home treatment', 'home care',
            'natural remedy', 'natural cure', 'household remedy',
            'what can i do at home', 'how to treat at home',
            'kitchen remedy', 'grandma remedy', 'traditional remedy',

            # Hindi
            'घरेलू उपचार', 'घरेलू नुस्खे', 'घर पर इलाज', 'देसी उपाय',
            'प्राकृतिक उपचार', 'दादी माँ के नुस्खे', 'घर में क्या करें',

            # Tamil
            'வீட்டு வைத்தியம்', 'வீட்டு மருந்து', 'இயற்கை வைத்தியம்',
            'பாட்டி வைத்தியம்', 'வீட்டில் என்ன செய்வது',

            # Telugu
            'ఇంటి వైద్యం', 'సహజ చికిత్స', 'ఇంట్లో చికిత్స',
            'అమ్మమ్మ చికిత్స', 'ఇంట్లో ఏం చేయాలి',

            # Kannada
            'ಮನೆ ವೈದ್ಯ', 'ನೈಸರ್ಗಿಕ ಚಿಕಿತ್ಸೆ', 'ಮನೆಯಲ್ಲಿ ಚಿಕಿತ್ಸೆ',
            'ಅಜ್ಜಿ ವೈದ್ಯ',

            # Malayalam
            'വീട്ടുവൈദ്യം', 'പ്രകൃതി ചികിത്സ', 'വീട്ടിൽ ചികിത്സ',

            # Bengali
            'ঘরোয়া প্রতিকার', 'প্রাকৃতিক চিকিৎসা', 'ঘরে চিকিৎসা',

            # Marathi
            'घरगुती उपाय', 'घरगुती उपचार', 'नैसर्गिक उपाय',
            'आजीचे उपाय',

            # Gujarati
            'ઘરગથ્થુ ઉપચાર', 'કુદરતી ઉપાય', 'ઘરે સારવાર',

            # Punjabi
            'ਘਰੇਲੂ ਇਲਾਜ', 'ਕੁਦਰਤੀ ਉਪਚਾਰ', 'ਘਰ ਵਿੱਚ ਇਲਾਜ'
        ]

        return any( keyword in text_lower for keyword in home_remedy_keywords )

    @staticmethod
    def should_fallback_to_llm (
            user_query: str,
            extracted_diseases: List[str],
            kb_has_disease: bool,
            model_confidence: float,
            intent: str
    ) -> Dict[str, Any] :
        """
        Analyze if query should fallback to LLM

        Returns: Dict with decision and reason
        """
        analysis = {
            "should_fallback" : False,
            "reason" : "",
            "confidence" : model_confidence,
            "details" : {},
            "is_home_remedy" : False
        }

        query_lower = user_query.lower()

        # ✅ NEW: Check for home remedy queries
        if FallbackQueryAnalyzer.is_home_remedy_query( user_query ) :
            analysis["should_fallback"] = True
            analysis["is_home_remedy"] = True
            analysis["reason"] = "home_remedy_query"
            analysis["details"]["query_type"] = "home_remedy"
            return analysis

    @staticmethod
    def extract_query_context ( user_query: str, diseases: List[str] ) -> Dict :
        """Extract context from query for LLM prompt"""
        context = {
            "query_type" : "unknown",
            "topics" : [],
            "specificity" : "low",
            "tone" : "neutral",
            "urgency" : "low"
        }

        query_lower = user_query.lower()

        # Determine query type
        if any( word in query_lower for word in ['what', 'क्या', 'என்ன', 'ఏమి'] ) :
            context["query_type"] = "factual"
        elif any( word in query_lower for word in ['how', 'कैसे', 'எப்படி', 'ఎలా'] ) :
            context["query_type"] = "procedural"
        elif any( word in query_lower for word in ['why', 'क्यों', 'ஏன்', 'ఎందుకు'] ) :
            context["query_type"] = "explanatory"
        elif any( word in query_lower for word in ['compare', 'difference', 'अंतर', 'வேறுபாடு', 'తేడా'] ) :
            context["query_type"] = "comparative"
        elif any( word in query_lower for word in ['should', 'can', 'could', 'would', 'क्या मुझे', 'நான்', 'నేను'] ) :
            context["query_type"] = "advice"

        # Extract topics
        health_topics = {
            'symptoms' : [
                'symptom', 'sign', 'feeling', 'experience', 'indication', 'manifestation',
                'लक्षण', 'संकेत', 'अनुभव',
                'அறிகுறி', 'குறி', 'அனுபவம்',
                'లక్షణం', 'సంకేతం', 'అనుభవం'
            ],
            'causes' : [
                'cause', 'reason', 'because', 'due to', 'trigger', 'factor',
                'कारण', 'वजह', 'ट्रिगर',
                'காரணம்', 'தூண்டுதல்',
                'కారణం', 'ప్రేరేపణ'
            ],
            'prevention' : [
                'prevent', 'avoid', 'stop', 'protect', 'precaution', 'measure',
                'रोकथाम', 'बचाव', 'सावधानी',
                'தடுப்பு', 'பாதுகாப்பு', 'முன்னெச்சரிக்கை',
                'నివారణ', 'సంరక్షణ', 'ముందుజాగ్రత్త'
            ],
            'vaccination' : [
                'vaccine', 'vaccination', 'immunize', 'shot', 'dose', 'booster',
                'टीका', 'टीकाकरण', 'रोग प्रतिरोधक',
                'தடுப்பூசி', 'நோயெதிர்ப்பு',
                'వ్యాక్సిన్', 'టీకా', 'రోగనిరోధక'
            ],
            'treatment' : [
                'treat', 'cure', 'medicine', 'therapy', 'management', 'care',
                'इलाज', 'उपचार', 'दवा', 'चिकित्सा',
                'சிகிச்சை', 'மருந்து', 'பராமரிப்பு',
                'చికిత్స', 'మందు', 'సంరక్షణ'
            ],
            'diagnosis' : [
                'diagnose', 'test', 'identify', 'detect', 'confirm',
                'निदान', 'परीक्षण', 'पहचान',
                'நோய் கண்டறிதல்', 'சோதனை', 'அடையாளம் காண்பது',
                'నిర్ధారణ', 'పరీక్ష', 'గుర్తింపు'
            ],
            'complications' : [
                'complication', 'risk', 'danger', 'side effect', 'consequence',
                'जटिलता', 'जोखिम', 'खतरा', 'दुष्प्रभाव',
                'சிக்கல்', 'ஆபத்து', 'பக்க விளைவு',
                'సంక్లిష్టత', 'రిస్క్', 'ప్రమాదం', 'దుష్ప్రభావం'
            ]
        }

        for topic, keywords in health_topics.items() :
            if any( keyword in query_lower for keyword in keywords ) :
                if topic not in context["topics"] :
                    context["topics"].append( topic )

        # Determine specificity
        word_count = len( query_lower.split() )
        if word_count > 25 :
            context["specificity"] = "high"
        elif word_count > 12 :
            context["specificity"] = "medium"

        # Determine tone
        if any( word in query_lower for word in ['urgent', 'emergency', 'immediate', 'quick', 'fast',
                                                 'अति आवश्यक', 'आपातकाल', 'तुरंत',
                                                 'அவசர', 'எக்கசக்க'] ) :
            context["tone"] = "urgent"
            context["urgency"] = "high"
        elif any( word in query_lower for word in ['worried', 'concerned', 'scared', 'afraid',
                                                   'चिंतित', 'डर', 'भय',
                                                   'கவலை', 'பயம்'] ) :
            context["tone"] = "concerned"
            context["urgency"] = "medium"

        # Add diseases
        if diseases :
            context["diseases"] = diseases

        # Add query characteristics
        context["has_question_mark"] = "?" in user_query
        context["word_count"] = word_count

        return context


class LLMFallbackGenerator :
    """Generate prompts for LLM fallback"""

    @staticmethod
    def build_fallback_prompt (
            user_query: str,
            context: Dict,
            kb_info: Optional[str] = None,
            language: str = "en"
    ) -> str :
        """Build prompt for LLM when falling back from local KB"""

        lang_templates = {
            "en" : {
                "system" : """You are Redline, a healthcare awareness assistant for India.

The user asked a question that requires more detailed information than available in our local knowledge base.

Guidelines:
1. Provide helpful, accurate health information
2. Focus on awareness and prevention
3. Never provide medical diagnosis or prescriptions
4. Always recommend consulting healthcare professionals
5. Use simple, clear language""",

                "user" : """User Query: {query}

Query Analysis:
- Type: {query_type}
- Topics: {topics}
- Specificity: {specificity}
{disease_info}
{kb_context}

Please provide a helpful, safe response that:
1. Directly addresses the user's question
2. Provides general health information
3. Includes safety guidance
4. Mentions when to consult a doctor
5. Adds appropriate disclaimers"""
            },

            "hi" : {
                "system" : """आप रेडलाइन हैं, भारत के लिए एक स्वास्थ्य जागरूकता सहायक।

उपयोगकर्ता ने एक प्रश्न पूछा है जिसके लिए हमारे स्थानीय ज्ञान आधार में उपलब्ध जानकारी से अधिक विस्तृत जानकारी की आवश्यकता है।

दिशानिर्देश:
1. सहायक, सटीक स्वास्थ्य जानकारी प्रदान करें
2. जागरूकता और रोकथाम पर ध्यान दें
3. कभी भी चिकित्सा निदान या नुस्खे न दें
4. हमेशा स्वास्थ्य पेशेवरों से परामर्श करने की सलाह दें
5. सरल, स्पष्ट भाषा का प्रयोग करें""",

                "user" : """उपयोगकर्ता प्रश्न: {query}

प्रश्न विश्लेषण:
- प्रकार: {query_type}
- विषय: {topics}
- विशिष्टता: {specificity}
{disease_info}
{kb_context}

कृपया एक सहायक, सुरक्षित प्रतिक्रिया दें जो:
1. सीधे उपयोगकर्ता के प्रश्न का समाधान करे
2. सामान्य स्वास्थ्य जानकारी प्रदान करे
3. सुरक्षा मार्गदर्शन शामिल करे
4. डॉक्टर से कब परामर्श करना है, इसका उल्लेख करे
5. उपयुक्त अस्वीकरण जोड़े"""
            }
        }

        template = lang_templates.get( language, lang_templates["en"] )

        # Build disease info
        disease_info = ""
        if "diseases" in context and context["diseases"] :
            disease_info = f"- Diseases mentioned: {', '.join( context['diseases'] )}\n"

        # Build KB context
        kb_context = ""
        if kb_info :
            kb_context = f"\nAvailable Knowledge Base Information:\n{kb_info}\n\nUse this as reference if relevant."

        user_prompt = template["user"].format(
            query=user_query,
            query_type=context.get( "query_type", "unknown" ),
            topics=", ".join( context.get( "topics", [] ) ),
            specificity=context.get( "specificity", "low" ),
            disease_info=disease_info,
            kb_context=kb_context
        )

        return {
            "system" : template["system"],
            "user" : user_prompt
        }