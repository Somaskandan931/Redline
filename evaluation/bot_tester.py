# -*- coding: utf-8 -*-
"""
Interactive Bot Tester for Redline with Indian Home Remedies
Enhanced with traditional mother's wisdom and Groq integration
"""

from dotenv import load_dotenv

load_dotenv()

import os
import json
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datetime import datetime

# Import Groq integration
from backend.main import HybridHealthResponseGenerator, GroqConfig

# ========================
# Indian Home Remedies Database
# ========================
INDIAN_HOME_REMEDIES = {
    "fever": {
        "hindi": "बुखार",
        "tamil": "காய்ச்சல்",
        "remedies": [
            {
                "name": "Tulsi (Holy Basil) Tea",
                "ingredients": ["10-12 tulsi leaves", "1 tsp ginger", "1 cup water", "honey (optional)"],
                "method": "Boil tulsi leaves and ginger in water for 5-7 minutes. Strain and add honey. Drink 2-3 times daily.",
                "emoji": "🌿"
            },
            {
                "name": "Ginger & Honey Tea",
                "ingredients": ["1 inch ginger", "1 tsp honey", "1 cup warm water"],
                "method": "Grate ginger, add to warm water with honey. Drink twice daily.",
                "emoji": "🫚"
            },
            {
                "name": "Cold Compress",
                "ingredients": ["Clean cloth", "Cold water"],
                "method": "Soak cloth in cold water, wring out, place on forehead. Repeat every 15 minutes.",
                "emoji": "💧"
            }
        ]
    },
    "cold_cough": {
        "hindi": "सर्दी-खांसी",
        "tamil": "சளி-இருமல்",
        "remedies": [
            {
                "name": "Haldi Doodh (Turmeric Milk)",
                "ingredients": ["1 cup warm milk", "1/2 tsp turmeric powder", "pinch of black pepper"],
                "method": "Mix turmeric and pepper in warm milk. Drink before bedtime.",
                "emoji": "🥛"
            },
            {
                "name": "Honey & Ginger Paste",
                "ingredients": ["1 tsp honey", "1/2 tsp grated ginger", "pinch of black pepper"],
                "method": "Mix all ingredients. Take 1/2 tsp three times daily.",
                "emoji": "🍯"
            },
            {
                "name": "Kadha (Herbal Decoction)",
                "ingredients": ["2-3 tulsi leaves", "1 inch ginger", "4-5 black pepper", "1 tsp honey",
                                "2 cups water"],
                "method": "Boil all ingredients (except honey) till reduced to 1 cup. Strain, add honey when warm.",
                "emoji": "☕"
            },
            {
                "name": "Steam with Ajwain",
                "ingredients": ["1 tbsp ajwain (carom seeds)", "Hot water"],
                "method": "Add ajwain to hot water. Cover head with towel and inhale steam for 5-10 minutes.",
                "emoji": "♨️"
            }
        ]
    },
    "headache": {
        "hindi": "सिरदर्द",
        "tamil": "தலைவலி",
        "remedies": [
            {
                "name": "Ginger Tea",
                "ingredients": ["1 inch ginger", "1 cup water", "honey to taste"],
                "method": "Boil grated ginger in water for 5 minutes. Strain and add honey.",
                "emoji": "🫚"
            },
            {
                "name": "Clove & Salt",
                "ingredients": ["2-3 cloves", "Pinch of salt"],
                "method": "Crush cloves with salt, mix with warm water and drink.",
                "emoji": "🌰"
            }
        ]
    },
    "stomach_ache": {
        "hindi": "पेट दर्द",
        "tamil": "வயிற்று வலி",
        "remedies": [
            {
                "name": "Ajwain Water",
                "ingredients": ["1 tsp ajwain (carom seeds)", "1 cup warm water"],
                "method": "Soak ajwain in warm water for 10 minutes. Strain and drink.",
                "emoji": "💧"
            },
            {
                "name": "Jeera (Cumin) Water",
                "ingredients": ["1 tsp jeera", "1 cup water"],
                "method": "Boil jeera in water for 5 minutes. Strain and drink warm.",
                "emoji": "🌾"
            },
            {
                "name": "Pudina (Mint) Tea",
                "ingredients": ["8-10 fresh mint leaves", "1 cup water"],
                "method": "Boil mint leaves in water. Strain and drink.",
                "emoji": "🌿"
            }
        ]
    },
    "sore_throat": {
        "hindi": "गले में खराश",
        "tamil": "தொண்டை வலி",
        "remedies": [
            {
                "name": "Salt Water Gargle",
                "ingredients": ["1/2 tsp salt", "1 cup warm water"],
                "method": "Mix salt in warm water. Gargle 3-4 times daily.",
                "emoji": "🧂"
            },
            {
                "name": "Honey & Tulsi",
                "ingredients": ["1 tsp honey", "5-6 tulsi leaves"],
                "method": "Chew tulsi leaves with honey. Do this 2-3 times daily.",
                "emoji": "🍯"
            }
        ]
    },
    "indigestion": {
        "hindi": "अपच",
        "tamil": "அஜீரணம்",
        "remedies": [
            {
                "name": "Buttermilk with Jeera",
                "ingredients": ["1 cup buttermilk", "1/2 tsp roasted jeera powder", "Salt to taste"],
                "method": "Mix jeera powder and salt in buttermilk. Drink after meals.",
                "emoji": "🥛"
            },
            {
                "name": "Lemon Water",
                "ingredients": ["1/2 lemon", "1 cup warm water", "Pinch of salt"],
                "method": "Squeeze lemon in warm water, add salt. Drink on empty stomach.",
                "emoji": "🍋"
            }
        ]
    },
    "dengue": {
        "hindi": "डेंगू",
        "tamil": "டெங்கு",
        "remedies": [
            {
                "name": "Papaya Leaf Juice",
                "ingredients": ["Fresh papaya leaves", "Water"],
                "method": "Crush papaya leaves and extract juice. Take 2 tbsp twice daily (consult doctor first).",
                "emoji": "🌿"
            },
            {
                "name": "Giloy Juice",
                "ingredients": ["Fresh giloy stems", "Water"],
                "method": "Boil giloy stems in water. Drink 1/4 cup twice daily.",
                "emoji": "🌱"
            }
        ]
    }
}


class RedlineBotTester:
    def __init__(self, model_path, kb_path, use_groq=True):
        self.model_path = model_path
        self.kb_path = kb_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_groq = use_groq and GroqConfig.USE_GROQ
        self.home_remedies = INDIAN_HOME_REMEDIES

        # Load model
        print("Loading model...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

        self.id2label = self.model.config.id2label

        # Load knowledge base
        print("Loading knowledge base...")
        with open(kb_path, 'r', encoding='utf-8') as f:
            self.kb = json.load(f)

        print(f"✅ Bot loaded. Available diseases: {list(self.kb.keys())}")
        print(f"✅ Intents: {list(self.id2label.values())}")
        print(f"✅ Indian Home Remedies loaded for: {list(INDIAN_HOME_REMEDIES.keys())}")

        # Initialize Groq integration
        if self.use_groq:
            if not GroqConfig.GROQ_API_KEY:
                print("⚠️ GROQ_API_KEY not found. Groq will be disabled.")
                print("   Set GROQ_API_KEY in your .env file")
                self.use_groq = False
            else:
                print(f"✅ Groq Enhancement: ENABLED (Threshold: {GroqConfig.CONFIDENCE_THRESHOLD})")
                print(f"   Model: {GroqConfig.GROQ_MODEL}")
                self._init_groq()
        else:
            print("ℹ️ Groq Enhancement: DISABLED (using local only)")
        print()

    def _init_groq(self):
        """Initialize Groq hybrid generator"""

        class SimpleKB:
            def __init__(self, kb_data, remedies_data):
                self.kb_data = kb_data
                self.remedies_data = remedies_data

            def get_disease_info(self, disease, field):
                disease_data = self.kb_data.get(disease, {})
                return disease_data.get(field, None)

            def get_home_remedies(self, condition):
                """Get traditional Indian home remedies"""
                return self.remedies_data.get(condition, None)

        class SimpleLangDetector:
            def detect(self, text):
                if any(ord(char) >= 0x0900 and ord(char) <= 0x097F for char in text):
                    return 'hi'
                elif any(ord(char) >= 0x0B80 and ord(char) <= 0x0BFF for char in text):
                    return 'ta'
                elif any(ord(char) >= 0x0C00 and ord(char) <= 0x0C7F for char in text):
                    return 'te'
                elif any(ord(char) >= 0x0C80 and ord(char) <= 0x0CFF for char in text):
                    return 'kn'
                elif any(ord(char) >= 0x0D00 and ord(char) <= 0x0D7F for char in text):
                    return 'ml'
                return 'en'

        class SimpleSafetyChecker:
            def is_unsafe_query(self, text):
                text_lower = text.lower()
                unsafe_keywords = [
                    'prescribe', 'diagnose', 'dosage', 'medication',
                    'prescription', 'drug dose', 'medicine dose', 'recommend medicine'
                ]
                is_unsafe = any(word in text_lower for word in unsafe_keywords)
                return (is_unsafe, 'medical_advice' if is_unsafe else None)

        class SimpleEntityExtractor:
            def __init__(self, kb_data):
                self.diseases = list(kb_data.keys())
                self.disease_variants = {
                    'polio': ['पोलियो', 'போலியோ', 'పోలియో', 'ಪೋಲಿಯೋ', 'പോളിയോ'],
                    'dengue': ['डेंगू', 'டெங்கு', 'డెంగ్యూ', 'ಡೆಂಗ್ಯೂ', 'ഡെങ്കി'],
                    'malaria': ['मलेरिया', 'மலேரியா', 'మలేరియా', 'ಮಲೇರಿಯಾ', 'മലേറിയ'],
                    'covid-19': ['कोविड', 'கோவிட்', 'కోవిడ్', 'ಕೋವಿಡ್', 'കോവിഡ്'],
                    'typhoid': ['टाइफाइड', 'டைபாய்டு', 'టైఫాయిడ్', 'ಟೈಫಾಯಿಡ್', 'ടൈഫോയ്ഡ്']
                }

            def extract_disease(self, text, predicted_label=None):
                text_lower = text.lower()
                for disease in self.diseases:
                    if disease in text_lower:
                        return disease
                for disease, variants in self.disease_variants.items():
                    if any(variant in text for variant in variants):
                        return disease
                return predicted_label

        class SimpleResponseGenerator:
            def __init__(self, kb_data, remedies_data, tester):
                self.kb_data = kb_data
                self.remedies_data = remedies_data
                self.tester = tester
                self.lang_detector = SimpleLangDetector()
                self.safety_checker = SimpleSafetyChecker()
                self.entity_extractor = SimpleEntityExtractor(kb_data)

            def generate_response(self, intent, confidence, user_input, predicted_label=None):
                return self.tester.generate_local_response(
                    user_input, intent, confidence, predicted_label
                )

            def _handle_unsafe_query(self, language='en'):
                messages = {
                    'hi': (
                        "⚠️ मैं चिकित्सा निदान या दवाएं नहीं दे सकता।\n\n"
                        "कृपया योग्य स्वास्थ्य पेशेवर से परामर्श करें।"
                    ),
                    'en': (
                        "⚠️ I cannot provide medical diagnosis or prescribe medications.\n\n"
                        "Please consult a qualified healthcare professional."
                    )
                }
                return messages.get(language, messages['en'])

        # Initialize components
        self.kb_wrapper = SimpleKB(self.kb, self.home_remedies)
        self.simple_generator = SimpleResponseGenerator(self.kb, self.home_remedies, self)

        # Create hybrid generator
        self.hybrid_generator = HybridHealthResponseGenerator(
            self.kb_wrapper,
            self.simple_generator
        )

    def predict(self, text):
        """Get intent prediction"""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=128
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            pred_class = torch.argmax(probs, dim=-1).item()
            confidence = probs[0][pred_class].item()

        intent = self.id2label[pred_class]

        return {
            "intent": intent,
            "confidence": confidence,
            "predicted_label": self.extract_disease(text),
            "all_probs": {
                self.id2label[i]: float(probs[0][i])
                for i in range(len(self.id2label))
            }
        }

    def extract_disease(self, text):
        """Extract disease from text"""
        text_lower = text.lower()
        for disease in self.kb.keys():
            if disease in text_lower:
                return disease

        # Check home remedy conditions
        remedy_keywords = {
            'fever': ['fever', 'bukhar', 'बुखार', 'காய்ச்சல்'],
            'cold_cough': ['cold', 'cough', 'sardi', 'khasi', 'सर्दी', 'खांसी'],
            'headache': ['headache', 'सिरदर्द', 'தலைவலி'],
            'stomach_ache': ['stomach', 'pet dard', 'पेट दर्द'],
            'sore_throat': ['throat', 'gala', 'गला']
        }

        for condition, keywords in remedy_keywords.items():
            if any(kw in text_lower for kw in keywords):
                return condition

        return None

    def format_home_remedy(self, remedy):
        """Format a single home remedy nicely"""
        formatted = f"\n{remedy['emoji']} **{remedy['name']}**\n"
        formatted += f"   📝 Ingredients: {', '.join(remedy['ingredients'])}\n"
        formatted += f"   👩‍🍳 Method: {remedy['method']}\n"
        return formatted

    def get_home_remedies_response(self, condition, language='en'):
        """Get home remedies for a condition"""
        remedies_data = self.home_remedies.get(condition)

        if not remedies_data:
            return None

        response = f"🌿 **Traditional Indian Home Remedies for {condition.replace('_', ' ').title()}**\n"
        response += f"_(As recommended by Indian mothers for generations)_\n"

        for remedy in remedies_data['remedies']:
            response += self.format_home_remedy(remedy)

        response += "\n⚠️ **Important:**\n"
        response += "• These are traditional remedies for mild symptoms only\n"
        response += "• If symptoms persist for more than 2-3 days, consult a doctor\n"
        response += "• For severe symptoms, seek immediate medical attention\n"
        response += "• Always inform your doctor about home remedies you're using\n"

        return response

    def generate_local_response(self, text, intent, confidence, disease=None):
        """Generate response using local KB with home remedies"""

        # Low confidence handling
        if confidence < 0.3:
            return (
                "⚠️ I'm not quite sure what you're asking.\n"
                "Could you please rephrase?\n\n"
                "💡 You can ask about:\n"
                "• Disease symptoms\n"
                "• Prevention methods\n"
                "• Home remedies (e.g., 'home remedy for fever')\n"
                "• Vaccination information"
            )

        if not disease:
            disease = self.extract_disease(text)

        # Check if asking for home remedies
        text_lower = text.lower()
        asking_for_home_remedy = any(word in text_lower for word in [
            'home remedy', 'घरेलू उपाय', 'home treatment', 'natural remedy',
            'gharelu upay', 'dadi maa', 'grandmother', 'traditional'
        ])

        # If asking for home remedies and we have them
        if asking_for_home_remedy or intent == 'home_care_tips':
            remedy_response = self.get_home_remedies_response(disease)
            if remedy_response:
                return remedy_response

        # Regular KB response
        if not disease:
            return (
                f"I understood you're asking about '{intent}', "
                f"but couldn't identify the specific condition.\n\n"
                f"💡 Try asking:\n"
                "• 'What are dengue symptoms?'\n"
                "• 'Home remedy for fever'\n"
                "• 'How to prevent malaria?'\n"
                "• 'Natural treatment for cough'"
            )

        # Map intent to KB field
        intent_map = {
            'symptom_check': 'symptoms',
            'prevention_info': 'prevention',
            'vaccination_info': 'vaccination',
            'treatment': 'treatment',
            'home_care_tips': 'home_care',
            'drug_info': 'vaccination'
        }

        kb_field = intent_map.get(intent.lower(), 'symptoms')
        info = self.kb.get(disease, {}).get(kb_field)

        if not info and disease in self.home_remedies:
            return self.get_home_remedies_response(disease)

        if not info:
            return f"I don't have {kb_field} information for {disease}."

        # Format response
        response = f"📋 **{disease.title()} - {kb_field.replace('_', ' ').title()}:**\n\n{info}"

        # Add home remedies suggestion if available
        if disease in self.home_remedies and kb_field != 'home_care':
            response += f"\n\n🌿 _Ask me about 'home remedies for {disease}' for traditional treatments!_"

        # Add disclaimer
        response += (
            "\n\n⚠️ **Disclaimer:** This information is for awareness only. "
            "Always consult a healthcare professional for medical advice."
        )

        return response

    def generate_response(self, text, user_id=1):
        """Generate response (with Groq if enabled)"""
        # Predict intent
        prediction = self.predict(text)
        intent = prediction['intent']
        confidence = prediction['confidence']

        print(f"\n{'=' * 60}")
        print(f"User Query: {text}")
        print(f"Predicted Intent: {intent}")
        print(f"Confidence: {confidence:.3f}")
        print(f"{'=' * 60}\n")

        if self.use_groq:
            try:
                import asyncio
                response = asyncio.run(
                    self.hybrid_generator.generate_response(
                        intent=intent,
                        confidence=confidence,
                        user_input=text,
                        predicted_label=prediction.get('predicted_label'),
                        user_id=user_id
                    )
                )
            except Exception as e:
                print(f"⚠️ Hybrid generator error: {e}")
                print("Falling back to local response...")
                response = self.generate_local_response(
                    text, intent, confidence, prediction.get('predicted_label')
                )
        else:
            response = self.generate_local_response(
                text, intent, confidence, prediction.get('predicted_label')
            )

        return response

    def test_batch(self, queries):
        """Test multiple queries"""
        results = []

        for i, query in enumerate(queries, 1):
            response = self.generate_response(query, user_id=i)
            print(f"\n🤖 Bot Response:\n{response}\n")
            print("=" * 60)

            results.append({
                'query': query,
                'response': response,
                'timestamp': datetime.now().isoformat()
            })

        return results

    def interactive_mode(self):
        """Interactive testing"""
        print("\n" + "=" * 60)
        print("🏥 REDLINE BOT - INTERACTIVE TEST MODE")
        print("🌿 Now with Traditional Indian Home Remedies!")
        if self.use_groq:
            print("🚀 Groq AI Enhancement: ENABLED")
        else:
            print("📚 Local Mode: Knowledge Base + Home Remedies")
        print("=" * 60)
        print("Type 'quit' to exit")
        print("Type 'remedies' to see all available home remedies\n")

        user_id = 1

        while True:
            query = input("You: ").strip()

            if query.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye! Stay healthy!")
                break

            if query.lower() == 'remedies':
                print("\n🌿 Available Home Remedies:")
                for condition in self.home_remedies.keys():
                    print(f"  • {condition.replace('_', ' ').title()}")
                print("\nAsk: 'home remedy for [condition]'\n")
                continue

            if not query:
                continue

            response = self.generate_response(query, user_id=user_id)
            print(f"\n🤖 Bot:\n{response}\n")


def main():
    # Paths
    MODEL_PATH = "C:/Users/somas/PycharmProjects/Redline/model/fine_tuned_indicbert"
    KB_PATH = "C:/Users/somas/PycharmProjects/Redline/data/health_kb.json"

    # Check if paths exist
    if not Path(MODEL_PATH).exists():
        print(f"❌ Model not found at: {MODEL_PATH}")
        return

    if not Path(KB_PATH).exists():
        print(f"❌ Knowledge base not found at: {KB_PATH}")
        return

    # Check Groq API status
    groq_api_key = os.getenv('GROQ_API_KEY')
    print(f"🔑 GROQ_API_KEY loaded: {'Yes' if groq_api_key else 'No'}")

    if not groq_api_key:
        print("\n💡 TIP: Add GROQ_API_KEY to your .env file for AI enhancement\n")

    # Initialize tester with Groq and Home Remedies
    tester = RedlineBotTester(
        MODEL_PATH,
        KB_PATH,
        use_groq=True
    )

    # Sample test queries with home remedies
    sample_queries = [
        "What are dengue symptoms?",
        "Home remedy for fever",
        "बुखार के लिए घरेलू उपाय",
        "How to treat cold and cough at home?",
        "Natural remedy for headache",
        "पेट दर्द के लिए देसी इलाज",
        "Tell me about COVID vaccination",
        "Grandmother's remedy for sore throat"
    ]

    print("\n" + "=" * 60)
    print("🧪 Running Sample Tests with Home Remedies")
    print("=" * 60)

    # Test batch
    results = tester.test_batch(sample_queries)

    # Save results
    with open('test_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n✅ Test results saved to test_results.json")

    # Interactive mode
    print("\n🎯 Starting interactive mode...\n")
    tester.interactive_mode()


if __name__ == "__main__":
    main()