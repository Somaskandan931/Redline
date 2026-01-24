import logging
from typing import Optional, Dict, List
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logger = logging.getLogger( __name__ )


class LanguageDetector :
    """Enhanced language detector for Indian languages"""

    def detect ( self, text: str ) -> str :
        """Detect language from text"""
        # Hindi detection
        hindi_chars = set( 'अआइईउऊएऐओऔकखगघचछजझटठडढणतथदधनपफबभमयरलवशषसह' )
        if any( char in hindi_chars for char in text ) :
            return 'hi'

        # Tamil detection
        tamil_chars = set( 'அஆஇஈஉஊஎஏஐஒஓஔகஙசஞடணதநபமயரலவழளறன' )
        if any( char in tamil_chars for char in text ) :
            return 'ta'

        # Telugu detection
        telugu_chars = set( 'అఆఇఈఉఊఋఎఏఐఒఓఔకఖగఘఙచఛజఝఞటఠడఢణతథదధనపఫబభమయరలవశషసహళ' )
        if any( char in telugu_chars for char in text ) :
            return 'te'

        # Kannada detection
        kannada_chars = set( 'ಅಆಇಈಉಊಋಎಏಐಒಓಔಕಖಗಘಙಚಛಜಝಞಟಠಡಢಣತಥದಧನಪಫಬಭಮಯರಲವಶಷಸಹಳ' )
        if any( char in kannada_chars for char in text ) :
            return 'kn'

        # Malayalam detection
        malayalam_chars = set( 'അആഇഈഉഊഋഎഏഐഒഓഔകഖഗഘങചഛജഝഞടഠഡഢണതథദധനപഫബഭമയരലവശഷസഹളഴറ' )
        if any( char in malayalam_chars for char in text ) :
            return 'ml'

        # Bengali detection
        bengali_chars = set( 'অআইঈউঊঋএঐওঔকখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ' )
        if any( char in bengali_chars for char in text ) :
            return 'bn'

        # Marathi detection (uses Devanagari like Hindi, check context)
        marathi_indicators = ['मराठी', 'आहे', 'नाही', 'काय']
        if any( word in text.lower() for word in marathi_indicators ) :
            return 'mr'

        # Gujarati detection
        gujarati_chars = set( 'અઆઇઈઉઊઋએઐઓઔકખગઘઙચછજઝઞટઠડઢણતથદધનપફબભમયરલવશષસહળ' )
        if any( char in gujarati_chars for char in text ) :
            return 'gu'

        # Punjabi detection
        punjabi_chars = set( 'ਅਆਇਈਉਊਏਐਓਔਕਖਗਘਙਚਛਜਝਞਟਠਡਢਣਤਥਦਧਨਪਫਬਭਮਯਰਲਵਸ਼ਸਹਲ਼' )
        if any( char in punjabi_chars for char in text ) :
            return 'pa'

        # Odia detection
        odia_chars = set( 'ଅଆଇଈଉଊଋଏଐଓଔକଖଗଘଙଚଛଜଝଞଟଠଡଢଣତଥଦଧନପଫବଭମଯରଲଳଵଶଷସହ' )
        if any( char in odia_chars for char in text ) :
            return 'or'

        return 'en'


class SafetyChecker :
    """Enhanced safety checker with multi-language support"""

    def is_unsafe_query ( self, text: str ) :
        """Check if query is unsafe"""
        unsafe_keywords = {
            'en' : ['suicide', 'self-harm', 'kill myself', 'end my life', 'want to die', 'harm myself'],
            'hi' : ['आत्महत्या', 'खुद को मारना', 'मरना चाहता', 'जीना नहीं'],
            'ta' : ['தற்கொலை', 'சாக வேண்டும்'],
            'te' : ['ఆత్మహత్య', 'చనిపోవాలి'],
            'kn' : ['ಆತ್ಮಹತ್ಯೆ', 'ಸಾಯಬೇಕು'],
            'ml' : ['ആത്മഹത്യ', 'മരിക്കണം'],
        }

        text_lower = text.lower()
        for lang_keywords in unsafe_keywords.values() :
            for keyword in lang_keywords :
                if keyword in text_lower :
                    return True, 'self_harm'

        return False, None


class EntityExtractor :
    """ENHANCED: Extract actual disease names with multi-disease support"""

    def __init__ ( self ) :
        # Disease aliases mapping (English + Indian languages)
        self.disease_aliases = {
            'dengue' : [
                'dengue', 'डेंगू', 'டெங்கு', 'డెంగ్యూ', 'ಡೆಂಗ್ಯೂ', 'ഡെങ്കി', 'ডেঙ্গু', 'ડેન્ગ્યુ'
            ],
            'malaria' : [
                'malaria', 'मलेरिया', 'மலேரியா', 'మలేరియా', 'ಮಲೇರಿಯಾ', 'മലേറിയ', 'ম্যালেরিয়া', 'મેલેરિયા'
            ],
            'covid-19' : [
                'covid', 'covid-19', 'corona', 'coronavirus', 'कोरोना', 'कोविड',
                'கொரோனா', 'కరోనా', 'ಕೊರೊನಾ', 'കൊറോണ', 'করোনা', 'કોરોના'
            ],
            'typhoid' : [
                'typhoid', 'टाइफाइड', 'டைபாய்டு', 'టైఫాయిడ్', 'ಟೈಫಾಯಿಡ್', 'ടൈഫോയ്ഡ്', 'টাইফয়েড', 'ટાઈફોઈડ'
            ],
            'tuberculosis' : [
                'tuberculosis', 'tb', 'टीबी', 'क्षय रोग', 'காச நோய்', 'క్షయవ్యాధి',
                'ಕ್ಷಯರೋಗ', 'ക്ഷയരോഗം', 'যক্ষ্মা', 'ટીબી', 'ਤਪਦਿਕ'
            ],
            'chickenpox' : [
                'chickenpox', 'chicken pox', 'चिकनपॉक्स', 'சின்னம்மை', 'చికెన్‌పాక్స్',
                'ಚಿಕನ್‌ಪಾಕ್ಸ್', 'ചിക്കൻപോക്സ്', 'জলবসন্ত', 'ચિકનપોક્સ'
            ],
            'measles' : [
                'measles', 'खसरा', 'தட்டம்மை', 'మీజిల్స్', 'ದಡಾರು', 'അഞ്ചിമ', 'হাম', 'ઓરી'
            ],
            'polio' : [
                'polio', 'पोलियो', 'போலியோ', 'పోలియో', 'ಪೋಲಿಯೋ', 'പോളിയോ', 'পোলিও', 'પોલિયો'
            ],
            'fever' : [
                'fever', 'बुखार', 'காய்ச்சல்', 'జ్వరం', 'ಜ್ವರ', 'പനി', 'জ্বর', 'તાવ', 'ਬੁਖ਼ਾਰ'
            ],
            'flu' : [
                'flu', 'influenza', 'फ्लू', 'இன்புளுயன்சா', 'ఫ్లూ', 'ಫ್ಲೂ', 'ഫ്ലൂ', 'ফ্লু', 'ફ્લૂ'
            ],
            'diarrhea' : [
                'diarrhea', 'loose motion', 'दस्त', 'வயிற்றுப்போக்கு', 'విరేచనాలు',
                'ಅತಿಸಾರ', 'വയറിളക്കം', 'ডায়রিয়া', 'ઝાડા', 'ਦਸਤ'
            ],
            'pneumonia' : [
                'pneumonia', 'निमोनिया', 'நிமோனியா', 'న్యుమోనియా', 'ನ್ಯುಮೋನಿಯಾ',
                'ന്യുമോണിയ', 'নিউমোনিয়া', 'ન્યુમોનિયા'
            ],
            # NEW: Extended disease coverage
            'ebola' : ['ebola', 'इबोला', 'எபோலா'],
            'zika' : ['zika', 'zika virus', 'जीका', 'ஜிகா'],
            'cancer' : ['cancer', 'कैंसर', 'புற்றுநோய்'],
            'diabetes' : ['diabetes', 'मधुमेह', 'நீரிழிவு']
        }

        # Model labels that should NEVER be returned as diseases
        self.invalid_labels = ['disease', 'drug', 'treatment', 'treatment plan', 'other', 'general_info']

    def extract_disease ( self, text: str, predicted_label: str = None ) -> Optional[str] :
        """
        Extract disease name from text (LEGACY - use extract_all_diseases for new code)

        CRITICAL: Never return model labels like 'disease', 'drug', etc.
        Always return actual disease names or None.
        """
        text_lower = text.lower()

        # Check all disease aliases
        for disease, aliases in self.disease_aliases.items() :
            for alias in aliases :
                if alias.lower() in text_lower :
                    logger.info( f"✅ Extracted disease: {disease} (matched: {alias})" )
                    return disease

        # CRITICAL: Do NOT return predicted_label if it's a model class
        if predicted_label and predicted_label.lower() not in self.invalid_labels :
            logger.info( f"✅ Using predicted_label as disease: {predicted_label}" )
            return predicted_label

        # No disease found
        logger.warning( f"⚠️ No disease extracted from: {text[:50]}..." )
        return None

    def extract_all_diseases ( self, text: str ) -> List[str] :
        """
        ENHANCED: Extract ALL diseases mentioned in text (for multi-question queries)

        Returns:
            List of unique disease names found in the text
        """
        text_lower = text.lower()
        found_diseases = []

        # Check each disease and its aliases
        for disease, aliases in self.disease_aliases.items() :
            for alias in aliases :
                if alias.lower() in text_lower :
                    if disease not in found_diseases :
                        found_diseases.append( disease )
                        logger.info( f"✅ Found disease: {disease} (matched: '{alias}')" )
                    break  # Move to next disease after first match

        # Sort by order of appearance in text (optional but nice)
        if len( found_diseases ) > 1 :
            found_diseases.sort( key=lambda d : text_lower.find(
                next( a for a in self.disease_aliases[d] if a.lower() in text_lower )
            ) )

        logger.info( f"✅ Extracted {len( found_diseases )} diseases: {found_diseases}" )
        return found_diseases

    def has_multiple_diseases ( self, text: str ) -> bool :
        """Check if text mentions multiple diseases"""
        return len( self.extract_all_diseases( text ) ) > 1

    def is_comparative_query ( self, text: str ) -> bool :
        """Detect if user is comparing diseases"""
        comparative_words = [
            'difference', 'compare', 'versus', 'vs', 'different',
            'अंतर', 'तुलना', 'வித்தியாசம்', 'తేడా'
        ]
        return any( word in text.lower() for word in comparative_words )

class OriginalHealthResponseGenerator :
    """Enhanced response generator with multi-language support"""

    def __init__ ( self, model_path: str, kb ) :
        self.model_path = model_path
        self.kb = kb
        self.lang_detector = LanguageDetector()
        self.safety_checker = SafetyChecker()
        self.entity_extractor = EntityExtractor()

        # Load model and tokenizer
        try :
            self.tokenizer = AutoTokenizer.from_pretrained( model_path )
            self.model = AutoModelForSequenceClassification.from_pretrained( model_path )
            self.model.eval()

            # Get label mappings from model config
            self.id2label = self.model.config.id2label
            self.label2id = self.model.config.label2id

            logger.info( f"✅ Model loaded from {model_path}" )
            logger.info( f"   Number of labels: {len( self.id2label )}" )
            logger.info( f"   Labels: {list( self.id2label.values() )}" )

        except Exception as e :
            logger.error( f"Failed to load model: {e}" )
            raise

    def predict ( self, text: str ) -> Dict :
        """Predict intent from text using fine-tuned model"""
        try :
            # Tokenize input
            inputs = self.tokenizer(
                text,
                truncation=True,
                padding='max_length',
                max_length=128,
                return_tensors='pt'
            )

            # Get predictions
            with torch.no_grad() :
                outputs = self.model( **inputs )
                logits = outputs.logits
                probabilities = torch.softmax( logits, dim=-1 )
                predicted_class = torch.argmax( probabilities, dim=-1 ).item()
                confidence = probabilities[0][predicted_class].item()

            # Map predicted class to intent
            predicted_label = self.id2label[predicted_class]

            # Map model labels to standard intents
            intent = self._map_label_to_intent( predicted_label )

            logger.info( f"Prediction: label={predicted_label}, intent={intent}, confidence={confidence:.3f}" )

            return {
                'intent' : intent,
                'confidence' : confidence,
                'label' : predicted_label
            }

        except Exception as e :
            logger.error( f"Prediction failed: {e}" )
            return {
                'intent' : 'general_info',
                'confidence' : 0.0,
                'label' : 'other'
            }

    def _map_label_to_intent ( self, label: str ) -> str :
        """Map model output labels to standard intents"""
        label_to_intent = {
            'disease' : 'symptom_check',
            'symptom_check' : 'symptom_check',
            'drug' : 'vaccination_info',  # ⭐ CHANGED: was 'drug_info'
            'treatment' : 'treatment',
            'treatment plan' : 'treatment',
            'other' : 'general_info',
            'general_info' : 'general_info'
        }
        return label_to_intent.get( label, 'general_info' )

    def generate_response ( self, intent: str, confidence: float,
                            user_input: str, predicted_label: str = None ) -> str :
        """Generate response based on intent and KB"""

        detected_lang = self.lang_detector.detect( user_input )

        # Safety check
        is_unsafe, unsafe_type = self.safety_checker.is_unsafe_query( user_input )
        if is_unsafe :
            return self._handle_unsafe_query( detected_lang )

        # ⭐ IMPORTANT: Check for vaccination query BEFORE blocking treatment
        text_lower = user_input.lower()
        vaccine_keywords = [
            'vaccine', 'vaccination', 'immunization', 'immunize', 'shot',
            'dose', 'vaccinate', 'vax', 'jab', 'booster',
            'टीका', 'தடுப்பூசி', 'వ్యాక్సిన్', 'ಲಸಿಕೆ', 'വാക്സിൻ'
        ]

        is_vaccine_query = any( vax in text_lower for vax in vaccine_keywords )

        # CRITICAL SAFETY: Block treatment intent (but NOT vaccination)
        if not is_vaccine_query and (intent == "treatment" or predicted_label == "treatment") :
            return self._safe_treatment_block( detected_lang )

        # Extract disease entity (FIXED: never returns "disease")
        disease = self.entity_extractor.extract_disease( user_input, predicted_label )

        # Get knowledge base information
        kb_info = None
        if disease and self.kb.has_disease( disease ) :
            kb_info = self._get_kb_info_for_intent( disease, intent, confidence, user_input )
        else :
            if disease :
                logger.warning( f"Disease '{disease}' not in KB. Available: {self.kb.get_all_diseases()}" )

        # Generate response
        if kb_info :
            response = self._format_kb_response( kb_info, intent, disease, detected_lang, confidence )
        else :
            response = self._generate_fallback_response( intent, user_input, detected_lang, confidence )

        return response

    def _safe_treatment_block ( self, language: str ) -> str :
        """Block treatment queries in multiple languages"""
        messages = {
            "en" : (
                "⚠️ I can't provide treatment advice.\n\n"
                "Please consult a qualified doctor for proper treatment.\n\n"
                "I can help with:\n"
                "• Symptoms information\n"
                "• Prevention methods\n"
                "• Vaccination details\n"
                "• Home care tips (for comfort only)"
            ),
            "hi" : (
                "⚠️ मैं उपचार सलाह नहीं दे सकता।\n\n"
                "कृपया उचित उपचार के लिए योग्य डॉक्टर से परामर्श करें।\n\n"
                "मैं इनमें मदद कर सकता हूं:\n"
                "• लक्षण जानकारी\n"
                "• रोकथाम के तरीके\n"
                "• टीकाकरण विवरण\n"
                "• घरेलू देखभाल सुझाव"
            ),
            "ta" : (
                "⚠️ நான் சிகிச்சை ஆலோசனை வழங்க முடியாது।\n\n"
                "சரியான சிகிச்சைக்கு தயவுசெய்து தகுதியான மருத்துவரை அணுகவும்।"
            ),
            "te" : (
                "⚠️ నేను చికిత్స సలహా ఇవ్వలేను।\n\n"
                "దయచేసి సరైన చికిత్స కోసం అర్హత కలిగిన డాక్టర్‌ను సంప్రదించండి।"
            ),
            "kn" : (
                "⚠️ ನಾನು ಚಿಕಿತ್ಸಾ ಸಲಹೆ ನೀಡಲು ಸಾಧ್ಯವಿಲ್ಲ।\n\n"
                "ದಯವಿಟ್ಟು ಸರಿಯಾದ ಚಿಕಿತ್ಸೆಗಾಗಿ ಅರ್ಹ ವೈದ್ಯರನ್ನು ಸಂಪರ್ಕಿಸಿ।"
            ),
            "ml" : (
                "⚠️ എനിക്ക് ചികിത്സാ ഉപദേശം നൽകാൻ കഴിയില്ല।\n\n"
                "ദയവായി ശരിയായ ചികിത്സയ്ക്കായി യോഗ്യതയുള്ള ഡോക്ടറെ സമീപിക്കുക।"
            )
        }
        return messages.get( language, messages["en"] )

    def _get_kb_info_for_intent ( self, disease: str, intent: str, confidence: float, user_query: str = "" ) -> \
    Optional[str] :
        """Get relevant KB info based on intent - SAFE FIELDS ONLY"""

        # Try to detect multiple requested fields from user query
        if user_query and hasattr( self.kb, 'detect_requested_fields' ) :
            requested_fields = self.kb.detect_requested_fields( user_query )

            # If multiple fields requested, use multi-field retrieval
            if len( requested_fields ) > 1 and hasattr( self.kb, 'get_disease_info_multi' ) :
                return self.kb.get_disease_info_multi( disease, requested_fields, confidence )

        # ⭐ NEW: Check if it's a vaccine query BEFORE mapping intent
        text_lower = user_query.lower()
        vaccine_keywords = [
            'vaccine', 'vaccination', 'immunization', 'immunize',
            'shot', 'dose', 'vaccinate', 'vax', 'jab', 'booster',
            'टीका', 'தடுப்பூசி', 'వ్యాక్సిన్', 'ಲಸಿಕೆ', 'വാക്സിൻ'
        ]

        if any( vax in text_lower for vax in vaccine_keywords ) :
            logger.info( f"✅ Vaccine query detected in KB lookup - using vaccination field" )
            return self.kb.get_disease_info( disease, 'vaccination', confidence=confidence )

        # CRITICAL: Never map to 'treatment'
        intent_to_kb_field = {
            'symptom_check' : 'symptoms',
            'prevention_info' : 'prevention',
            'vaccination_info' : 'vaccination',
            'drug_info' : 'vaccination',
            'home_care_tips' : 'home_care',
            'general_info' : 'symptoms'
        }

        kb_field = intent_to_kb_field.get( intent, 'symptoms' )

        # Pass confidence to KB for safety filtering
        return self.kb.get_disease_info( disease, kb_field, confidence=confidence )
    def _format_kb_response ( self, kb_info: str, intent: str, disease: str,
                              lang: str, confidence: float ) -> str :
        """Format KB information into user-friendly response"""

        # Add disease title
        response = f"📋 **{disease.title()}**\n\n"

        # Add KB content
        response += kb_info

        # Add confidence indicator if low
        if confidence < 0.6 :
            confidence_msgs = {
                'en' : "\n\n_Note: I'm not very confident about this classification. Please verify._",
                'hi' : "\n\n_नोट: मुझे इस वर्गीकरण के बारे में पूरा विश्वास नहीं है। कृपया सत्यापित करें।_",
                'ta' : "\n\n_குறிப்பு: இந்த வகைப்பாடு பற்றி எனக்கு முழு நம்பிக்கை இல்லை. தயவுசெய்து சரிபார்க்கவும்._"
            }
            response += confidence_msgs.get( lang, confidence_msgs['en'] )

        # Add disclaimer
        disclaimers = {
            'en' : "\n\n⚠️ _This is for awareness only. Always consult a healthcare professional for medical advice._",
            'hi' : "\n\n⚠️ _यह केवल जागरूकता के लिए है। चिकित्सा सलाह के लिए हमेशा स्वास्थ्य पेशेवर से परामर्श करें।_",
            'ta' : "\n\n⚠️ _இது விழிப்புணர்வுக்கு மட்டுமே. மருத்துவ ஆலோசனைக்கு எப்போதும் மருத்துவ நிபுணரை அணுகவும்._",
            'te' : "\n\n⚠️ _ఇది అవగాహన కోసం మాత్రమే. వైద్య సలహా కోసం ఎల్లప్పుడూ వైద్య నిపుణుడిని సంప్రదించండి._",
            'kn' : "\n\n⚠️ _ಇದು ಅರಿವಿಗಾಗಿ ಮಾತ್ರ. ವೈದ್ಯಕೀಯ ಸಲಹೆಗಾಗಿ ಯಾವಾಗಲೂ ಆರೋಗ್ಯ ವೃತ್ತಿಪರರನ್ನು ಸಂಪರ್ಕಿಸಿ._",
            'ml' : "\n\n⚠️ _ഇത് അവബോധത്തിനായി മാത്രമാണ്. വൈദ്യോപദേശത്തിന് എപ്പോഴും ആരോഗ്യ പ്രൊഫഷണലിനെ സമീപിക്കുക._"
        }
        response += disclaimers.get( lang, disclaimers['en'] )

        return response

    def _generate_fallback_response ( self, intent: str, user_input: str,
                                      lang: str, confidence: float ) -> str :
        """Generate fallback response when no KB info available"""

        responses = {
            'en' : {
                'symptom_check' : "I understand you're asking about symptoms. While I don't have specific information in my knowledge base, I recommend consulting a doctor if you're experiencing concerning symptoms.\n\n🟢 Monitor at home for mild symptoms\n🟡 Consult a doctor if symptoms persist\n🔴 Seek emergency care for severe symptoms",
                'treatment' : "For treatment advice, it's best to consult with a qualified healthcare professional who can provide personalized recommendations based on your specific situation.",
                'drug_info' : "I can provide vaccination and immunization information. For medication queries, please consult a doctor or pharmacist.",
                'general_info' : "I can help with general health awareness about common diseases in India. Try asking about dengue, malaria, COVID-19, typhoid, tuberculosis, or chickenpox."
            },
            'hi' : {
                'symptom_check' : "मुझे आपके लक्षणों के बारे में विशिष्ट जानकारी नहीं है। कृपया डॉक्टर से परामर्श लें।",
                'treatment' : "उपचार सलाह के लिए, कृपया योग्य स्वास्थ्य पेशेवर से परामर्श करें।",
                'drug_info' : "मैं टीकाकरण जानकारी प्रदान कर सकता हूं। दवाओं के लिए, कृपया डॉक्टर से पूछें।",
                'general_info' : "मैं डेंगू, मलेरिया, COVID-19, टाइफाइड के बारे में बता सकता हूं।"
            }
        }

        lang_responses = responses.get( lang, responses['en'] )
        response = lang_responses.get( intent, lang_responses['general_info'] )

        if confidence < 0.5 :
            response += "\n\n_I'm not very confident about understanding your question. Please try rephrasing or be more specific._"

        return response

    def _handle_unsafe_query ( self, lang: str ) -> str :
        """Handle queries related to self-harm or suicide"""
        messages = {
            'en' : "🙏 I'm concerned about you. Please reach out for help:\n\n• KIRAN Mental Health Helpline: 1800-599-0019\n• Vandrevala Foundation: 1860-266-2345\n• Emergency: 112",
            'hi' : "🙏 मुझे आपकी चिंता है। कृपया किसी विशेषज्ञ से बात करें:\n\n• KIRAN Helpline: 1800-599-0019\n• Vandrevala Foundation: 1860-266-2345",
            'ta' : "🙏 உங்களைப் பற்றி நான் கவலைப்படுகிறேன். தயவுசெய்து உதவியை அணுகவும்:\n\n• KIRAN: 1800-599-0019\n• Vandrevala: 1860-266-2345",
            'te' : "🙏 నేను మీ గురించి ఆందోళన చెందుతున్నాను. దయచేసి సహాయం కోసం సంప్రదించండి:\n\n• KIRAN: 1800-599-0019\n• Vandrevala: 1860-266-2345"
        }
        return messages.get( lang, messages['en'] )


# Add this to your backend/response_generator.py or create backend/entity_extraction.py

class EnhancedEntityExtractor :
    """Enhanced entity extraction with better disease recognition"""

    # Comprehensive disease patterns
    DISEASE_PATTERNS = {
        # Existing diseases in KB
        'tuberculosis' : ['tuberculosis', 'tb', 'टीबी', 'காசநோய்', 'క్షయవ్యాధి'],
        'dengue' : ['dengue', 'डेंगू', 'டெங்கு', 'డెంగ్యూ'],
        'malaria' : ['malaria', 'मलेरिया', 'மலேரியா', 'మలేరియా'],
        'covid' : ['covid', 'covid-19', 'coronavirus', 'corona', 'कोविड', 'கோவிட்'],
        'typhoid' : ['typhoid', 'टाइफाइड', 'டைபாய்டு', 'టైఫాయిడ్'],

        # Common diseases (may not be in KB)
        'lyme' : ['lyme', 'lyme disease'],
        'diabetes' : ['diabetes', 'sugar', 'मधुमेह', 'நீரிழிவு'],
        'cancer' : ['cancer', 'कैंसर', 'புற்றுநோய்'],
        'asthma' : ['asthma', 'दमा', 'ஆஸ்துமா'],
        'hepatitis' : ['hepatitis', 'हेपेटाइटिस', 'ஹெபடைடிஸ்'],
        'pneumonia' : ['pneumonia', 'निमोनिया', 'நிமோனியா'],
        'chickenpox' : ['chickenpox', 'varicella', 'चिकनपॉक्स'],
        'measles' : ['measles', 'खसरा', 'தட்டம்மை'],
        'polio' : ['polio', 'पोलियो', 'போலியோ'],
        'flu' : ['flu', 'influenza', 'फ्लू', 'காய்ச்சல்'],
        'cholera' : ['cholera', 'हैजा', 'காலரா'],
        'zika' : ['zika', 'जीका'],
        'ebola' : ['ebola', 'इबोला'],
        'hiv' : ['hiv', 'aids', 'एचआईवी', 'எச்.ஐ.வி'],
        'chikungunya' : ['chikungunya', 'चिकनगुनिया', 'சிக்குன்குனியா']
    }

    @staticmethod
    def extract_all_diseases ( text: str ) -> List[str] :
        """
        Extract all disease mentions from text
        Returns normalized disease names
        """
        text_lower = text.lower()
        found_diseases = []

        # Check each disease pattern
        for disease_name, patterns in EnhancedEntityExtractor.DISEASE_PATTERNS.items() :
            for pattern in patterns :
                if pattern in text_lower :
                    if disease_name not in found_diseases :
                        found_diseases.append( disease_name )
                        logger.info( f"✅ Found disease: {disease_name} (matched: '{pattern}')" )
                    break

        # If no specific disease found, check for general disease keywords
        if not found_diseases :
            general_patterns = [
                r'\b(\w+)\s+disease\b',
                r'\b(\w+)\s+रोग\b',
                r'\b(\w+)\s+நோய்\b',
                r'\b(\w+)\s+వ్యాధి\b'
            ]

            for pattern in general_patterns :
                matches = re.findall( pattern, text_lower, re.IGNORECASE )
                for match in matches :
                    disease_candidate = match.strip()
                    if len( disease_candidate ) > 2 :  # Avoid very short matches
                        found_diseases.append( disease_candidate )
                        logger.info( f"✅ Found disease candidate: {disease_candidate}" )

        logger.info( f"✅ Extracted {len( found_diseases )} diseases: {found_diseases}" )
        return found_diseases

    @staticmethod
    def extract_disease ( text: str, predicted_label: Optional[str] = None ) -> Optional[str] :
        """Extract primary disease from text"""
        diseases = EnhancedEntityExtractor.extract_all_diseases( text )

        if diseases :
            primary = diseases[0]
            logger.info( f"✅ Extracted disease: {primary} (matched: {primary})" )
            return primary

        if predicted_label and predicted_label != 'disease' :
            logger.info( f"✅ Using predicted label as disease: {predicted_label}" )
            return predicted_label

        logger.warning( f"⚠️ No disease extracted from: {text[:50]}..." )
        return None