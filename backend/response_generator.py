import logging
from typing import Optional, Dict
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logger = logging.getLogger( __name__ )


class LanguageDetector :
    """Simple language detector"""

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

        return 'en'


class SafetyChecker :
    """Check for unsafe queries"""

    def is_unsafe_query ( self, text: str ) :
        """Check if query is unsafe"""
        unsafe_keywords = [
            'suicide', 'self-harm', 'kill myself', 'end my life',
            'want to die', 'harm myself'
        ]
        text_lower = text.lower()

        for keyword in unsafe_keywords :
            if keyword in text_lower :
                return True, 'self_harm'

        return False, None


class EntityExtractor :
    """Extract entities from text"""

    def extract_disease ( self, text: str, predicted_label: str = None ) :
        """Extract disease name from text"""
        diseases = [
            'dengue', 'malaria', 'covid-19', 'covid', 'corona',
            'typhoid', 'tuberculosis', 'tb', 'chickenpox',
            'measles', 'polio', 'fever', 'flu', 'diabetes',
            'hypertension', 'blood pressure', 'cancer'
        ]

        text_lower = text.lower()
        for disease in diseases :
            if disease in text_lower :
                # Map variations to standard names
                if disease == 'tb' :
                    return 'tuberculosis'
                elif disease in ['covid', 'corona'] :
                    return 'covid-19'
                return disease

        return predicted_label if predicted_label else None


class OriginalHealthResponseGenerator :
    """Original response generator using fine-tuned IndicBERT model"""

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
            'drug' : 'drug_info',
            'treatment' : 'treatment',
            'treatment plan' : 'treatment',
            'other' : 'general_info'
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

        # Extract disease entity
        disease = self.entity_extractor.extract_disease( user_input, predicted_label )

        # Get knowledge base information
        kb_info = None
        if disease and disease in self.kb.get_all_diseases() :
            kb_info = self._get_kb_info_for_intent( disease, intent )

        # Generate response
        if kb_info :
            response = self._format_kb_response( kb_info, intent, disease, detected_lang, confidence )
        else :
            response = self._generate_fallback_response( intent, user_input, detected_lang, confidence )

        return response

    def _get_kb_info_for_intent ( self, disease: str, intent: str ) -> Optional[str] :
        """Get relevant KB info based on intent"""
        intent_to_kb_field = {
            'symptom_check' : 'symptoms',
            'prevention_info' : 'prevention',
            'vaccination_info' : 'vaccination',
            'treatment' : 'treatment',
            'drug_info' : 'treatment',
            'home_care_tips' : 'home_care',
            'general_info' : 'symptoms'
        }

        kb_field = intent_to_kb_field.get( intent, 'symptoms' )
        return self.kb.get_disease_info( disease, kb_field )

    def _format_kb_response ( self, kb_info: str, intent: str, disease: str,
                              lang: str, confidence: float ) -> str :
        """Format KB information into user-friendly response"""

        # Add disease title
        response = f"📋 **{disease.title()}**\n\n"

        # Add KB content
        response += kb_info

        # Add confidence indicator if low
        if confidence < 0.6 :
            response += "\n\n_Note: I'm not very confident about this classification. Please verify._"

        # Add disclaimer
        response += "\n\n⚠️ _This is for awareness only. Always consult a healthcare professional for medical advice._"

        return response

    def _generate_fallback_response ( self, intent: str, user_input: str,
                                      lang: str, confidence: float ) -> str :
        """Generate fallback response when no KB info available"""

        responses = {
            'en' : {
                'symptom_check' : "I understand you're asking about symptoms. While I don't have specific information in my knowledge base, I recommend consulting a doctor if you're experiencing concerning symptoms.\n\n🟢 Monitor at home for mild symptoms\n🟡 Consult a doctor if symptoms persist\n🔴 Seek emergency care for severe symptoms",
                'treatment' : "For treatment advice, it's best to consult with a qualified healthcare professional who can provide personalized recommendations based on your specific situation.",
                'drug_info' : "I don't have specific information about this medication. Please consult a doctor or pharmacist for accurate drug information.",
                'general_info' : "I can help with general health awareness about common diseases in India. Try asking about dengue, malaria, COVID-19, typhoid, or tuberculosis."
            },
            'hi' : {
                'symptom_check' : "मुझे आपके लक्षणों के बारे में विशिष्ट जानकारी नहीं है। कृपया डॉक्टर से परामर्श लें।",
                'treatment' : "उपचार सलाह के लिए, कृपया योग्य स्वास्थ्य पेशेवर से परामर्श करें।",
                'drug_info' : "इस दवा के बारे में मुझे जानकारी नहीं है। कृपया डॉक्टर से पूछें।",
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
        if lang == 'hi' :
            return "🙏 मुझे आपकी चिंता है। कृपया किसी विशेषज्ञ से बात करें:\n\n• KIRAN Helpline: 1800-599-0019\n• Vandrevala Foundation: 1860-266-2345"

        return "🙏 I'm concerned about you. Please reach out for help:\n\n• KIRAN Mental Health Helpline: 1800-599-0019\n• Vandrevala Foundation: 1860-266-2345\n• Emergency: 112"