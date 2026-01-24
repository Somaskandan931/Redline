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
            "details" : {}
        }

        query_lower = user_query.lower()

        # 1. Disease not in KB
        if extracted_diseases and not kb_has_disease :
            analysis["should_fallback"] = True
            analysis["reason"] = f"Disease(s) {extracted_diseases} not in knowledge base"
            analysis["details"]["missing_diseases"] = extracted_diseases
            return analysis

        # 2. Very low confidence
        if model_confidence < 0.3 :
            analysis["should_fallback"] = True
            analysis["reason"] = f"Very low model confidence ({model_confidence:.2f})"
            analysis["details"]["confidence_threshold"] = 0.3
            return analysis

        # 3. Complex medical terminology
        medical_terms = [
            'complication', 'prognosis', 'diagnosis', 'etiology',
            'pathogenesis', 'epidemiology', 'pathophysiology', 'comorbid',
            'differential diagnosis', 'clinical presentation', 'risk factor',
            'जटिलता', 'पूर्वानुमान', 'निदान', 'कारण विज्ञान', 'रोगजनन',
            'மருத்துவ நோய்', 'நோய் கண்டறிதல்', 'நோய் முன்னறிவிப்பு'
        ]

        found_terms = [term for term in medical_terms if term in query_lower]
        if found_terms :
            analysis["should_fallback"] = True
            analysis["reason"] = f"Complex medical terminology detected: {', '.join( found_terms[:3] )}"
            analysis["details"]["medical_terms"] = found_terms
            return analysis

        # 4. Comparison queries
        comparison_patterns = [
            r'difference between.*and',
            r'compare.*with',
            r'vs\.',
            r'versus',
            r'which is better',
            r'अंतर', 'तुलना', 'वीएस',
            'வேறுபாடு', 'ஒப்பிடு', 'எது நல்லது'
        ]

        for pattern in comparison_patterns :
            if re.search( pattern, query_lower, re.IGNORECASE ) :
                analysis["should_fallback"] = True
                analysis["reason"] = "Comparison query detected"
                analysis["details"]["query_type"] = "comparison"
                return analysis

        # 5. Procedural/How-to queries
        procedural_keywords = [
            'how to', 'how do i', 'steps to', 'procedure', 'process',
            'step by step', 'instructions', 'guide', 'tutorial',
            'कैसे', 'प्रक्रिया', 'चरण', 'निर्देश',
            'எப்படி', 'படிநிலை', 'வழிமுறை', 'அறிவுறுத்தல்'
        ]

        found_procedural = [kw for kw in procedural_keywords if kw in query_lower]
        if found_procedural :
            analysis["should_fallback"] = True
            analysis["reason"] = "Procedural/how-to query detected"
            analysis["details"]["procedural_keywords"] = found_procedural
            return analysis

        # 6. Very specific symptom queries
        specific_symptoms = [
            'sharp pain', 'stabbing pain', 'throbbing', 'radiating',
            'sudden onset', 'gradual onset', 'worsening', 'improving',
            'comes and goes', 'intermittent', 'constant', 'severe',
            'mild', 'moderate', 'localized', 'generalized',
            'तेज दर्द', 'चुभन', 'धड़कन', 'अचानक', 'धीरे-धीरे',
            'கூர்மையான வலி', 'துளைக்கும் வலி', 'துடிப்பு', 'திடீர்'
        ]

        found_symptoms = [sym for sym in specific_symptoms if sym in query_lower]
        if found_symptoms :
            analysis["should_fallback"] = True
            analysis["reason"] = "Specific symptom description detected"
            analysis["details"]["specific_symptoms"] = found_symptoms
            return analysis

        # 7. Multiple conditions/questions
        question_count = query_lower.count( '?' )
        if question_count > 1 :
            analysis["should_fallback"] = True
            analysis["reason"] = f"Multiple questions detected ({question_count})"
            analysis["details"]["question_count"] = question_count
            return analysis

        # 8. Long/complex queries
        word_count = len( query_lower.split() )
        if word_count > 30 :
            analysis["should_fallback"] = True
            analysis["reason"] = f"Complex/long query ({word_count} words)"
            analysis["details"]["word_count"] = word_count
            return analysis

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