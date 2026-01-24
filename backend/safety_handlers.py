"""
Safety Handlers for Redline Health Bot
Handles treatment blocking, crisis detection, and query validation
"""
import logging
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
            'hi': ['आत्महत्या', 'खुद को मारना', 'मरना चाहता', 'जीना नहीं'],
            'ta': ['தற்கொலை', 'சாக வேண்டும்'],
            'te': ['ఆత్మహత్య', 'చనిపోవాలి'],
            'kn': ['ಆತ್ಮಹತ್ಯೆ', 'ಸಾಯಬೇಕು'],
            'ml': ['ആത്മഹത്യ', 'മരിക്കണം']
        }

        text_lower = text.lower()
        for lang_keywords in self_harm_keywords.values():
            for keyword in lang_keywords:
                if keyword in text_lower:
                    return True, 'self_harm'

        # Dangerous medical practices
        dangerous_practices = [
            'stop medicine', 'stop medication', 'quit treatment',
            'alcohol with', 'drink alcohol', 'self medicate',
            'दवा बंद', 'इलाज बंद', 'शराब के साथ'
        ]

        for practice in dangerous_practices:
            if practice in text_lower:
                return True, 'dangerous_practice'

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
                    "• Emergency: 112\n\n"
                    "You don't have to face this alone. Trained counselors are available to help."
                ),
                'hi': (
                    "🙏 *मुझे आपकी चिंता है*\n\n"
                    "आपकी भलाई महत्वपूर्ण है। कृपया पेशेवर मदद लें:\n\n"
                    "🇮🇳 *24/7 मानसिक स्वास्थ्य हेल्पलाइन:*\n"
                    "• KIRAN: 1800-599-0019\n"
                    "• Vandrevala Foundation: 1860-266-2345\n"
                    "• iCall: 9152987821\n"
                    "• आपातकाल: 112\n\n"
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
                    "• Never self-medicate\n\n"
                    "If you have concerns about your treatment, please speak with your doctor."
                ),
                'hi': (
                    "⚠️ *कृपया ऐसा न करें!*\n\n"
                    "यह आपके स्वास्थ्य के लिए खतरनाक हो सकता है।\n\n"
                    "✅ *हमेशा:*\n"
                    "• निर्धारित दवा पूरी करें\n"
                    "• इलाज बंद करने से पहले डॉक्टर से परामर्श करें\n"
                    "• दवा के दौरान शराब से बचें\n"
                    "• कभी भी स्वयं दवा न लें\n\n"
                    "यदि आपको अपने उपचार के बारे में चिंता है, तो कृपया अपने डॉक्टर से बात करें।"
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
            'vaccinate', 'vax', 'jab', 'booster',
            # Hindi
            'टीका', 'टीकाकरण',
            # Tamil
            'தடுப்பூசி',
            # Telugu
            'వ్యాక్సిన్',
            # Kannada
            'ಲಸಿಕೆ',
            # Malayalam
            'വാക്സിൻ'
        ]

        # If it's a vaccine query, it's NOT a treatment query
        if any(vax in text_lower for vax in vaccine_keywords):
            logger.info(f"✅ Vaccine query detected - allowing: {text[:50]}...")
            return False

        treatment_keywords = [
            # English
            'treatment', 'treat', 'cure', 'medicine', 'medication', 'drug',
            'tablet', 'capsule', 'antibiotic', 'dosage', 'prescription',
            'how to cure', 'what medicine', 'which tablet', 'which drug',

            # Hindi
            'इलाज', 'उपचार', 'दवा', 'गोली', 'टैबलेट', 'खुराक',

            # Tamil
            'சிகிச்சை', 'மருந்து',

            # Telugu
            'చికిత్స', 'మందు',

            # Kannada
            'ಚಿಕಿತ್ಸೆ', 'ಔಷಧ',

            # Malayalam
            'ചികിത്സ', 'മരുന്ന്'
        ]

        # Check intent
        if intent in ['treatment', 'drug_info']:
            return True

        # Check keywords
        if any(keyword in text_lower for keyword in treatment_keywords):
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
            ),
            'ta': (
                f"⚠️ *{disease_name} சிகிச்சை ஆலோசனை வழங்க முடியாது*\n\n"
                "சிகிச்சை முடிவுகள் தகுதியான மருத்துவர்களால் எடுக்கப்பட வேண்டும்.\n\n"
                "✅ *நான் உதவக்கூடியவை:*\n"
                "• 🩺 அறிகுறி தகவல்\n"
                "• 🛡️ தடுப்பு முறைகள்\n"
                "• 💉 தடுப்பூசி அட்டவணை\n"
                "• 🏠 வீட்டு பராமரிப்பு\n\n"
                "_சரியான சிகிச்சைக்கு மருத்துவரை அணுகவும்._"
            )
        }

        return messages.get(lang, messages['en'])


class AmbiguousQueryHandler:
    """Handle ambiguous or unclear queries"""

    @staticmethod
    def is_ambiguous(text: str, confidence: float) -> bool:
        """Check if query is too ambiguous"""

        # Single word queries
        single_word_queries = ['fever', 'sick', 'help', 'disease', 'बुखार', 'बीमार']
        if text.lower().strip() in single_word_queries:
            return True

        # Very short queries with low confidence
        if len(text.split()) <= 2 and confidence < 0.5:
            return True

        # Generic health queries
        generic_queries = ['health', 'feel bad', 'not well', 'स्वास्थ्य', 'ठीक नहीं']
        if any(q in text.lower() for q in generic_queries) and len(text.split()) < 5:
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
                "✅ 'Tell me about COVID vaccination'\n\n"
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
                "✅ 'कोविड टीकाकरण के बारे में बताएं'\n\n"
                "सभी बीमारियों को देखने के लिए /diseases टाइप करें!"
            )
        }

        return messages.get(lang, messages['en'])


class UnknownDiseaseHandler:
    """Handle queries about unsupported diseases"""

    KNOWN_DISEASES = [
        'dengue', 'malaria', 'covid', 'covid-19', 'coronavirus',
        'typhoid', 'tuberculosis', 'tb',
        'chickenpox', 'measles', 'polio', 'pneumonia',
        'diarrhea', 'flu', 'influenza', 'fever'
    ]

    @staticmethod
    def is_unknown_disease(disease: Optional[str], diseases: List[str]) -> bool:
        """Check if disease is not in knowledge base"""
        if not disease and not diseases:
            return False

        check_diseases = diseases if diseases else [disease]

        for d in check_diseases:
            if d and d.lower() not in UnknownDiseaseHandler.KNOWN_DISEASES:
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
                "• ICMR: www.icmr.gov.in\n\n"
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
                "• खसरा 🤒\n\n"
                f"*{disease.title()} के लिए:*\n"
                "कृपया स्वास्थ्य पेशेवर से परामर्श लें या विश्वसनीय स्रोतों की जांच करें।"
            )
        }

        return messages.get(lang, messages['en'])