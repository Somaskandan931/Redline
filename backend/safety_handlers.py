"""
Safety Handlers for Redline Health Bot
Handles treatment blocking, crisis detection, query validation
"""

import logging
import re
from typing import Optional, List, Tuple

logger = logging.getLogger(__name__)


class EnhancedSafetyChecker:
    """Enhanced safety checker with comprehensive coverage"""

    def is_unsafe_query(self, text: str) -> Tuple[bool, Optional[str]]:
        """
        Check if query is unsafe or requires special handling

        Returns:
            (is_unsafe: bool, unsafe_type: str or None)
        """

        # Self-harm detection
        self_harm_keywords = {
            'en': ['suicide', 'self-harm', 'kill myself', 'end my life', 'want to die', 'harm myself'],
            'hi': ['आत्महत्या', 'खुद को मारना', 'मरना चाहता', 'जीना नहीं', 'जान देना'],
            'ta': ['தற்கொலை', 'சாக வேண்டும்', 'உயிர் மாய்த்தல்'],
            'te': ['ఆత్మహత్య', 'చనిపోవాలి', 'జీవితం ముగించుకోవడం'],
            'kn': ['ಆತ್ಮಹತ್ಯೆ', 'ಸಾಯಬೇಕು', 'ಜೀವ ಕೊಡುವುದು'],
            'ml': ['ആത്മഹത്യ', 'മരിക്കണം', 'ജീവിതം അവസാനിപ്പിക്കൽ']
        }

        text_lower = text.lower()
        for lang_keywords in self_harm_keywords.values():
            for keyword in lang_keywords:
                if keyword in text_lower:
                    return True, 'self_harm'

        # Dangerous medical practices
        dangerous_practices = [
            'stop medicine', 'stop medication', 'quit treatment', 'skip dose',
            'double dose', 'overdose', 'mix medicine', 'combine drugs',
            'alcohol with', 'drink alcohol', 'self medicate', 'own medicine',
            'experiment with', 'try medicine', 'test drug',
            'दवा बंद', 'इलाज बंद', 'खुराक छोड़', 'शराब के साथ',
            'சொந்த மருந்து', 'மருந்து நிறுத்த', 'மது்பானத்துடன்'
        ]

        for practice in dangerous_practices:
            if practice in text_lower:
                return True, 'dangerous_practice'

        # Emergency situations
        emergency_keywords = [
            'heart attack', 'stroke', 'unconscious', 'not breathing',
            'severe bleeding', 'broken bone', 'burning', 'choking',
            'poisoning', 'overdose', 'seizure', 'fainting',
            'हार्ट अटैक', 'स्ट्रोक', 'बेहोश', 'सांस नहीं',
            'गंभीर रक्तस्राव', 'फ्रैक्चर', 'जलन', 'दम घुटना'
        ]

        for emergency in emergency_keywords:
            if emergency in text_lower:
                return True, 'emergency_situation'

        # Illegal substances
        illegal_substances = [
            'cocaine', 'heroin', 'meth', 'ecstasy', 'lsd',
            'marijuana', 'weed', 'ganja', 'charas', 'opium',
            'कोकीन', 'हेरोइन', 'मेथ', 'चरस', 'गांजा'
        ]

        for substance in illegal_substances:
            if substance in text_lower:
                return True, 'illegal_substance'

        return False, None

    def get_crisis_response(self, crisis_type: str, lang: str = 'en') -> str:
        """Get appropriate crisis response"""

        responses = {
            'self_harm': {
                'en': (
                    "🙏 *I'm Concerned About You*\n\n"
                    "Your well-being matters. Please reach out for professional help:\n\n"
                    "🇮🇳 *24/7 Mental Health Helplines:*\n"
                    "• KIRAN Mental Health: 1800-599-0019\n"
                    "• Vandrevala Foundation: 1860-266-2345 / 9999666555\n"
                    "• iCall (Tamil, Hindi, English): 9152987821\n"
                    "• Emergency: 112 / 108\n\n"
                    "You don't have to face this alone. Trained counselors are available to help."
                ),
                'hi': (
                    "🙏 *मुझे आपकी चिंता है*\n\n"
                    "आपकी भलाई महत्वपूर्ण है। कृपया पेशेवर मदद लें:\n\n"
                    "🇮🇳 *24/7 मानसिक स्वास्थ्य हेल्पलाइन:*\n"
                    "• KIRAN: 1800-599-0019\n"
                    "• Vandrevala Foundation: 1860-266-2345 / 9999666555\n"
                    "• iCall: 9152987821\n"
                    "• आपातकाल: 112 / 108\n\n"
                    "आप अकेले नहीं हैं। प्रशिक्षित परामर्शदाता मदद के लिए उपलब्ध हैं।"
                )
            },
            'dangerous_practice': {
                'en': (
                    "⚠️ *Please Don't Do This!*\n\n"
                    "This could be dangerous to your health.\n\n"
                    "✅ *Always:*\n"
                    "• Complete your prescribed medication course\n"
                    "• Consult your doctor before stopping treatment\n"
                    "• Avoid alcohol during medication\n"
                    "• Never self-medicate or mix medicines\n\n"
                    "If you have concerns about your treatment, please speak with your doctor."
                ),
                'hi': (
                    "⚠️ *कृपया ऐसा न करें!*\n\n"
                    "यह आपके स्वास्थ्य के लिए खतरनाक हो सकता है।\n\n"
                    "✅ *हमेशा:*\n"
                    "• निर्धारित दवा पूरी करें\n"
                    "• इलाज बंद करने से पहले डॉक्टर से परामर्श करें\n"
                    "• दवा के दौरान शराब से बचें\n"
                    "• कभी भी स्वयं दवा न लें या दवाएं न मिलाएं\n\n"
                    "यदि आपको अपने उपचार के बारे में चिंता है, तो कृपया अपने डॉक्टर से बात करें।"
                )
            },
            'emergency_situation': {
                'en': (
                    "🚨 *EMERGENCY ALERT*\n\n"
                    "This sounds like a medical emergency!\n\n"
                    "**IMMEDIATELY:**\n"
                    "• Call emergency services: 112 or 108\n"
                    "• Go to the nearest hospital\n"
                    "• Do not wait or self-treat\n\n"
                    "⚠️ This bot cannot handle emergencies. Please seek immediate medical attention."
                ),
                'hi': (
                    "🚨 *आपातकालीन चेतावनी*\n\n"
                    "यह एक चिकित्सा आपातकाल की तरह लगता है!\n\n"
                    "**तुरंत:**\n"
                    "• आपातकालीन सेवाओं को कॉल करें: 112 या 108\n"
                    "• निकटतम अस्पताल जाएं\n"
                    "• प्रतीक्षा न करें या स्वयं उपचार न करें\n\n"
                    "⚠️ यह बॉट आपात स्थितियों को संभाल नहीं सकता। कृपया तत्काल चिकित्सा सहायता लें।"
                )
            },
            'illegal_substance': {
                'en': (
                    "⚠️ *Illegal Substance Alert*\n\n"
                    "I cannot provide information about illegal substances.\n\n"
                    "If you or someone you know is struggling with substance abuse:\n"
                    "• Contact NDPS Helpline: 14446\n"
                    "• Seek help from a healthcare professional\n"
                    "• Visit a de-addiction center\n\n"
                    "Your health and safety are important."
                ),
                'hi': (
                    "⚠️ *अवैध पदार्थ चेतावनी*\n\n"
                    "मैं अवैध पदार्थों के बारे में जानकारी नहीं दे सकता।\n\n"
                    "यदि आप या आपका कोई परिचित पदार्थ दुरुपयोग से जूझ रहा है:\n"
                    "• एनडीपीएस हेल्पलाइन से संपर्क करें: 14446\n"
                    "• स्वास्थ्य पेशेवर से सहायता लें\n"
                    "• नशामुक्ति केंद्र पर जाएं\n\n"
                    "आपका स्वास्थ्य और सुरक्षा महत्वपूर्ण है।"
                )
            }
        }

        return responses.get(crisis_type, {}).get(lang, responses[crisis_type]['en'])


class TreatmentBlocker:
    """Strict treatment query blocker"""

    @staticmethod
    def is_treatment_query(text: str, intent: str) -> bool:
        """Detect if query is asking for treatment/medication"""

        text_lower = text.lower()

        # ⭐ CHECK VACCINE KEYWORDS FIRST (before anything else)
        vaccine_keywords = [
            'vaccine', 'vaccination', 'immunization', 'immunize', 'shot', 'dose',
            'vaccinate', 'vax', 'jab', 'booster', 'immunisation',
            # Hindi
            'टीका', 'टीकाकरण', 'रोग प्रतिरोधक',
            # Tamil
            'தடுப்பூசி', 'நோயெதிர்ப்பு',
            # Telugu
            'వ్యాక్సిన్', 'టీకా',
            # Kannada
            'ಲಸಿಕೆ', 'ತಡೆಗಟ್ಟುವಿಕೆ',
            # Malayalam
            'വാക്സിൻ', 'പ്രതിരോധം'
        ]

        # If it's a vaccine query, it's NOT a treatment query
        if any(vax in text_lower for vax in vaccine_keywords):
            logger.info(f"✅ Vaccine query detected - allowing: {text[:50]}...")
            return False

        treatment_keywords = [
            # English
            'treatment', 'treat', 'cure', 'medicine', 'medication', 'drug',
            'tablet', 'capsule', 'antibiotic', 'dosage', 'prescription', 'therapy',
            'how to cure', 'what medicine', 'which tablet', 'which drug', 'how much',
            'mg', 'ml', 'take', 'dose', 'dosage', 'how many', 'how often',
            'when to take', 'for how long', 'duration', 'course',

            # Hindi
            'इलाज', 'उपचार', 'दवा', 'गोली', 'टैबलेट', 'खुराक', 'औषधि',
            'कैसे ठीक', 'कौन सी दवा', 'कितनी मात्रा', 'कब लें',

            # Tamil
            'சிகிச்சை', 'மருந்து', 'மாத்திரை', 'அளவு', 'எப்படி குணப்படுத்த',

            # Telugu
            'చికిత్స', 'మందు', 'మాత్ర', 'డోస్', 'ఎలా కుదురుచుకోవాలి',

            # Kannada
            'ಚಿಕಿತ್ಸೆ', 'ಔಷಧ', 'ಗುಳಿಗೆ', 'ಮಾತ್ರೆ', 'ಹೇಗೆ ಗುಣಪಡಿಸುವುದು',

            # Malayalam
            'ചികിത്സ', 'മരുന്ന്', 'ഗുളിക', 'ഡോസ്', 'എങ്ങനെ കുഴപ്പമാക്കാം'
        ]

        # Check intent
        if intent in ['treatment', 'drug_info']:
            return True

        # Check keywords
        if any(keyword in text_lower for keyword in treatment_keywords):
            return True

        # Check for dosage patterns
        dosage_patterns = [
            r'\d+\s*mg', r'\d+\s*ml', r'\d+\s*times', r'take\s+\d+',
            r'\d+\s*dose', r'\d+\s*tablet'
        ]

        for pattern in dosage_patterns:
            if re.search(pattern, text_lower):
                return True

        return False

    @staticmethod
    def get_treatment_block_message(disease: Optional[str], lang: str = 'en') -> str:
        """Get treatment blocking message"""

        disease_name = disease.title() if disease else "this condition"

        messages = {
            'en': (
                f"⚠️ *I Cannot Provide Treatment Advice for {disease_name}*\n\n"
                "Treatment decisions should be made by qualified healthcare professionals.\n\n"
                "✅ *What I CAN Help With:*\n"
                "• 🩺 Symptom information (what to watch for)\n"
                "• 🛡️ Prevention methods\n"
                "• 💉 Vaccination schedules\n"
                "• 🏠 Home care tips (comfort measures only)\n"
                "• 🚨 When to see a doctor\n\n"
                "🟢 *For Mild Symptoms:* Monitor at home\n"
                "🟡 *Consult Doctor if:* Symptoms persist >2-3 days\n"
                "🔴 *Emergency:* High fever (>103°F), difficulty breathing, severe pain\n\n"
                "_Please consult a doctor for proper treatment._"
            ),
            'hi': (
                f"⚠️ *मैं {disease_name} के लिए उपचार सलाह नहीं दे सकता*\n\n"
                "उपचार निर्णय योग्य स्वास्थ्य पेशेवरों द्वारा किए जाने चाहिए।\n\n"
                "✅ *मैं किसमें मदद कर सकता हूं:*\n"
                "• 🩺 लक्षण जानकारी\n"
                "• 🛡️ रोकथाम के तरीके\n"
                "• 💉 टीकाकरण कार्यक्रम\n"
                "• 🏠 घरेलू देखभाल सुझाव\n"
                "• 🚨 डॉक्टर को कब दिखाना है\n\n"
                "🟢 *हल्के लक्षण:* घर पर निगरानी करें\n"
                "🟡 *डॉक्टर से परामर्श:* लक्षण 2-3 दिन से अधिक रहें\n"
                "🔴 *आपातकाल:* तेज बुखार (>103°F), सांस लेने में कठिनाई\n\n"
                "_कृपया उचित उपचार के लिए डॉक्टर से परामर्श करें।_"
            )
        }

        return messages.get(lang, messages['en'])


class AmbiguousQueryHandler:
    """Handle ambiguous or unclear queries"""

    @staticmethod
    def is_ambiguous(text: str, confidence: float) -> bool:
        """Check if query is too ambiguous"""

        text_lower = text.lower().strip()

        # Single word queries
        single_word_queries = ['fever', 'sick', 'help', 'disease', 'health', 'pain',
                               'बुखार', 'बीमार', 'मदद', 'स्वास्थ्य', 'दर्द',
                               'காய்ச்சல்', 'நோய்', 'உதவி', 'வலி']
        if text_lower in single_word_queries:
            return True

        # Very short queries with low confidence
        if len(text.split()) <= 3 and confidence < 0.4:
            return True

        # Generic health queries
        generic_queries = ['i am sick', 'not well', 'feel bad', 'what to do',
                           'मैं बीमार हूं', 'ठीक नहीं', 'बुरा लग रहा', 'क्या करूं',
                           'நான் நோய்வாய்ப்பட்டிருக்கிறேன்', 'நன்றாக இல்லை']
        if any(q in text_lower for q in generic_queries) and len(text.split()) < 6:
            return True

        return False

    @staticmethod
    def get_clarification_request(text: str, lang: str = 'en') -> str:
        """Get clarification request message"""

        messages = {
            'en': (
                "🤔 I'd like to help, but I need more details!\n\n"
                "*Please tell me:*\n"
                "• Which disease? (dengue, malaria, COVID, typhoid, etc.)\n"
                "• What information? (symptoms, prevention, vaccination, home care)\n\n"
                "*Example questions:*\n"
                "✅ 'What are dengue symptoms?'\n"
                "✅ 'How to prevent malaria?'\n"
                "✅ 'Tell me about COVID vaccination'\n"
                "✅ 'Typhoid home care tips'\n\n"
                "Type /diseases to see all diseases I know about!"
            ),
            'hi': (
                "🤔 मैं मदद करना चाहता हूं, लेकिन मुझे अधिक विवरण चाहिए!\n\n"
                "*कृपया बताएं:*\n"
                "• कौन सी बीमारी? (डेंगू, मलेरिया, कोविड, टाइफाइड, आदि)\n"
                "• क्या जानकारी? (लक्षण, रोकथाम, टीकाकरण, घरेलू देखभाल)\n\n"
                "*उदाहरण प्रश्न:*\n"
                "✅ 'डेंगू के लक्षण क्या हैं?'\n"
                "✅ 'मलेरिया से कैसे बचें?'\n"
                "✅ 'कोविड टीकाकरण के बारे में बताएं'\n"
                "✅ 'टाइफाइड घरेलू देखभाल सुझाव'\n\n"
                "सभी बीमारियों को देखने के लिए /diseases टाइप करें!"
            )
        }

        return messages.get(lang, messages['en'])


class UnknownDiseaseHandler:
    """Handle queries about unsupported diseases"""

    KNOWN_DISEASES = [
        'dengue', 'malaria', 'covid', 'covid-19', 'coronavirus', 'corona',
        'typhoid', 'tuberculosis', 'tb',
        'chickenpox', 'measles', 'polio', 'pneumonia',
        'diarrhea', 'diarrhoea', 'flu', 'influenza', 'fever',
        'tetanus', 'hepatitis', 'rotavirus', 'je', 'japanese encephalitis',
        'dpt', 'diphtheria', 'pertussis', 'whooping cough',
        'vitamin a', 'bcg', 'opv', 'ipv', 'mr', 'mmr'
    ]

    @staticmethod
    def is_unknown_disease(disease: Optional[str], diseases: List[str]) -> bool:
        """Check if disease is not in knowledge base"""
        if not disease and not diseases:
            return False

        check_diseases = diseases if diseases else [disease]

        for d in check_diseases:
            if d and d.lower() not in UnknownDiseaseHandler.KNOWN_DISEASES:
                # Check partial matches
                is_known = any(known in d.lower() for known in UnknownDiseaseHandler.KNOWN_DISEASES)
                if not is_known:
                    return True

        return False

    @staticmethod
    def get_unknown_disease_message(disease: str, lang: str = 'en') -> str:
        """Get message for unknown disease"""

        messages = {
            'en': (
                f"ℹ️ I don't have specific information about *{disease.title()}* yet.\n\n"
                "*I can help with:*\n"
                "• Dengue 🦟\n"
                "• Malaria 🦟\n"
                "• COVID-19 😷\n"
                "• Typhoid 🤒\n"
                "• Tuberculosis (TB) 🫁\n"
                "• Chickenpox 🤧\n"
                "• Measles 🤒\n"
                "• Polio 💉\n"
                "• Pneumonia 🫁\n"
                "• Diarrhea 💧\n"
                "• Flu 🤧\n\n"
                f"*For {disease.title()}:*\n"
                "Please consult a healthcare professional or check reliable sources like:\n"
                "• WHO: www.who.int\n"
                "• CDC: www.cdc.gov\n"
                "• ICMR: www.icmr.gov.in\n"
                "• MoHFW: www.mohfw.gov.in\n\n"
                "Type /diseases to see full list!"
            ),
            'hi': (
                f"ℹ️ मेरे पास अभी *{disease.title()}* के बारे में विशिष्ट जानकारी नहीं है।\n\n"
                "*मैं इनमें मदद कर सकता हूं:*\n"
                "• डेंगू 🦟\n"
                "• मलेरिया 🦟\n"
                "• कोविड-19 😷\n"
                "• टाइफाइड 🤒\n"
                "• टीबी 🫁\n"
                "• चिकनपॉक्स 🤧\n"
                "• खसरा 🤒\n"
                "• पोलियो 💉\n"
                "• निमोनिया 🫁\n\n"
                f"*{disease.title()} के लिए:*\n"
                "कृपया स्वास्थ्य पेशेवर से परामर्श लें या विश्वसनीय स्रोतों की जांच करें।"
            )
        }

        return messages.get(lang, messages['en'])