"""
Command Handler for Redline Health Bot
Handles bot commands and basic greetings
"""
from typing import Optional


class CommandHandler :
    """Handle bot commands and basic queries"""

    @staticmethod
    def is_command ( text: str ) -> bool :
        """Check if text is a bot command"""
        return text.startswith( '/' )

    @staticmethod
    def get_command_response ( command: str, lang: str = 'en' ) -> Optional[str] :
        """Get response for bot commands"""
        command = command.lower().strip()

        responses = {
            'en' : {
                '/start' : (
                    "🏥 *Welcome to Redline Health Bot!*\n\n"
                    "I'm your preventive healthcare awareness assistant for India.\n\n"
                    "*What I can help with:*\n"
                    "• 🩺 Symptom information\n"
                    "• 🛡️ Prevention methods\n"
                    "• 💉 Vaccination schedules\n"
                    "• 🏠 Home care tips\n\n"
                    "*Supported diseases:*\n"
                    "Dengue, Malaria, COVID-19, Typhoid, Tuberculosis, Chickenpox, Measles, Polio, and more.\n\n"
                    "*Try asking:*\n"
                    "• 'What are dengue symptoms?'\n"
                    "• 'How to prevent malaria?'\n"
                    "• 'Tell me about COVID vaccination'\n\n"
                    "⚠️ _I provide awareness only, not medical diagnosis or treatment._\n\n"
                    "Type /help for more information."
                ),
                '/help' : (
                    "📖 *How to Use Redline Health Bot*\n\n"
                    "*Example Questions:*\n\n"
                    "🩺 *Symptoms:*\n"
                    "• What are dengue symptoms?\n"
                    "• Tell me about malaria signs\n\n"
                    "🛡️ *Prevention:*\n"
                    "• How to prevent COVID-19?\n"
                    "• Dengue prevention tips\n\n"
                    "💉 *Vaccination:*\n"
                    "• Typhoid vaccine schedule\n"
                    "• Tell me about BCG vaccine\n\n"
                    "🏠 *Home Care:*\n"
                    "• COVID home care tips\n"
                    "• How to care for dengue patient?\n\n"
                    "*Multi-language Support:*\n"
                    "You can ask in Hindi, Tamil, Telugu, Kannada, Malayalam, and more!\n\n"
                    "*Commands:*\n"
                    "/start - Start the bot\n"
                    "/help - Show this help\n"
                    "/diseases - List all diseases\n"
                    "/clear - Clear conversation history\n\n"
                    "⚠️ *Important:*\n"
                    "• I don't provide treatment or medication advice\n"
                    "• Always consult a doctor for medical decisions\n"
                    "• For emergencies, call 112"
                ),
                '/diseases' : (
                    "📋 *Diseases I Know About:*\n\n"
                    "• Dengue (डेंगू)\n"
                    "• Malaria (मलेरिया)\n"
                    "• COVID-19 (कोरोना)\n"
                    "• Typhoid (टाइफाइड)\n"
                    "• Tuberculosis/TB (टीबी)\n"
                    "• Chickenpox (चिकनपॉक्स)\n"
                    "• Measles (खसरा)\n"
                    "• Polio (पोलियो)\n"
                    "• Pneumonia (निमोनिया)\n"
                    "• Diarrhea (दस्त)\n"
                    "• Influenza/Flu (फ्लू)\n\n"
                    "Ask me about symptoms, prevention, vaccination, or home care for any of these!"
                ),
                '/clear' : "✅ Conversation history cleared! Start fresh with your questions.",
                'hello' : "👋 Hello! How can I help you with health information today?",
                'hi' : "👋 Hi there! Ask me about symptoms, prevention, or vaccination for common diseases.",
                'help' : "Type /help to see all available commands and examples."
            },
            'hi' : {
                '/start' : (
                    "🏥 *रेडलाइन हेल्थ बॉट में आपका स्वागत है!*\n\n"
                    "मैं भारत के लिए आपका निवारक स्वास्थ्य जागरूकता सहायक हूं।\n\n"
                    "*मैं किसमें मदद कर सकता हूं:*\n"
                    "• 🩺 लक्षण जानकारी\n"
                    "• 🛡️ रोकथाम के तरीके\n"
                    "• 💉 टीकाकरण कार्यक्रम\n"
                    "• 🏠 घरेलू देखभाल टिप्स\n\n"
                    "*समर्थित बीमारियां:*\n"
                    "डेंगू, मलेरिया, कोविड-19, टाइफाइड, टीबी, चिकनपॉक्स, खसरा, पोलियो\n\n"
                    "⚠️ _मैं केवल जागरूकता प्रदान करता हूं, निदान या उपचार नहीं।_"
                ),
                '/help' : (
                    "📖 *रेडलाइन हेल्थ बॉट का उपयोग कैसे करें*\n\n"
                    "*उदाहरण प्रश्न:*\n"
                    "• डेंगू के लक्षण क्या हैं?\n"
                    "• मलेरिया से कैसे बचें?\n"
                    "• टाइफाइड का टीका बताओ\n\n"
                    "/start - बॉट शुरू करें\n"
                    "/diseases - सभी बीमारियां देखें\n"
                    "/clear - इतिहास साफ़ करें"
                ),
                '/diseases' : (
                    "📋 *बीमारियों की सूची:*\n\n"
                    "• डेंगू (Dengue)\n"
                    "• मलेरिया (Malaria)\n"
                    "• कोविड-19 (COVID-19)\n"
                    "• टाइफाइड (Typhoid)\n"
                    "• टीबी (TB)\n"
                    "• चिकनपॉक्स (Chickenpox)\n"
                    "• खसरा (Measles)\n"
                    "• पोलियो (Polio)\n\n"
                    "इनमें से किसी के बारे में पूछें!"
                ),
                '/clear' : "✅ बातचीत का इतिहास साफ़ हो गया!"
            }
        }

        lang_responses = responses.get( lang, responses['en'] )
        return lang_responses.get( command )

    @staticmethod
    def handle_basic_greeting ( text: str, lang: str = 'en' ) -> Optional[str] :
        """Handle basic greetings and common phrases"""
        text_lower = text.lower().strip()

        greetings = {
            'en' : {
                'hello' : "👋 Hello! How can I help you with health information today?",
                'hi' : "👋 Hi there! Ask me about symptoms, prevention, or vaccination.",
                'hey' : "👋 Hey! What health information can I help you with?",
                'good morning' : "🌅 Good morning! How can I assist you today?",
                'good afternoon' : "☀️ Good afternoon! What can I help you with?",
                'good evening' : "🌆 Good evening! How may I help you?",
                'thanks' : "😊 You're welcome! Let me know if you have more questions.",
                'thank you' : "😊 Happy to help! Feel free to ask anything else.",
                'bye' : "👋 Take care! Remember to stay healthy. Come back anytime!",
                'goodbye' : "👋 Goodbye! Stay safe and healthy!"
            },
            'hi' : {
                'नमस्ते' : "🙏 नमस्ते! मैं आपकी कैसे मदद कर सकता हूं?",
                'हैलो' : "👋 हैलो! कैसे मदद करूं?",
                'धन्यवाद' : "😊 आपका स्वागत है! कुछ और पूछें।",
                'शुक्रिया' : "😊 खुशी हुई मदद करके!"
            }
        }

        lang_greetings = greetings.get( lang, greetings['en'] )

        for key, response in lang_greetings.items() :
            if key in text_lower :
                return response

        return None