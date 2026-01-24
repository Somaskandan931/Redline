"""
Dynamic Advisory Generator for Redline Health Bot
Generates advisories based on real-time health signals
"""

import logging
from typing import Dict, List, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# SIGNAL → CATEGORY ENGINE (NOT DISEASE INFERENCE)
# ------------------------------------------------------------------

class SignalCategoryEngine:
    """
    Maps raw health signals to risk categories
    (No disease inference - only categories)
    """

    @staticmethod
    def infer_categories(state_signals: Dict) -> List[str]:
        """
        Infer health risk categories from signals

        Returns categories like:
        - reported_outbreak (official disease mentions)
        - mosquito_borne (environmental risk)
        - respiratory (trend-based)
        - waterborne (trend-based)
        """
        categories = []

        # 🔴 PRIORITY: Official outbreak mentions
        if state_signals.get("reported_diseases"):
            categories.append("reported_outbreak")

        # Weather-based vector risk
        weather = state_signals.get("weather", {})
        if weather.get("humidity", 0) > 70 and weather.get("rain_7d", 0) > 50:
            categories.append("mosquito_borne")

        # Check official alerts for keywords
        alerts = state_signals.get("official_health_alerts", [])
        announcements = state_signals.get("govt_announcements", [])
        all_text = " ".join(alerts + announcements).lower()

        if any(word in all_text for word in ["respiratory", "flu", "covid", "pneumonia"]):
            categories.append("respiratory")

        if any(word in all_text for word in ["water", "cholera", "diarrhea", "typhoid"]):
            categories.append("waterborne")

        return categories or ["general_health"]

    @staticmethod
    def calculate_risk_level(state_signals: Dict) -> str:
        """
        Calculate overall risk level from signals

        Returns: "low", "moderate", "elevated", or "high"
        """
        score = 0

        # Official disease reports (highest weight)
        if state_signals.get("reported_diseases"):
            score += 3

        # Weather signals
        weather = state_signals.get("weather", {})
        humidity = weather.get("humidity", 0)
        rain_7d = weather.get("rain_7d", 0)

        if humidity > 80:
            score += 1
        if rain_7d > 100:
            score += 2

        # Media mentions (weak signal)
        media_count = state_signals.get("media_health_mentions", 0)
        if media_count > 15:
            score += 1

        # Official alerts
        if len(state_signals.get("official_health_alerts", [])) > 3:
            score += 2

        # Map score to risk level
        if score >= 6:
            return "high"
        elif score >= 4:
            return "elevated"
        elif score >= 2:
            return "moderate"
        return "low"


# ------------------------------------------------------------------
# ADVISORY TEMPLATES (CATEGORY-BASED)
# ------------------------------------------------------------------

class AdvisoryTemplates:
    """Template-based advisory content generator"""

    CATEGORY_TEMPLATES = {
        "reported_outbreak": {
            "en": {
                "title": "Reported Disease Outbreak",
                "message": "Official public health sources have reported disease outbreaks in your region.",
                "preventive_steps": [
                    "Follow guidance issued by local health authorities",
                    "Maintain strict hygiene practices",
                    "Avoid crowded or high-risk areas if advised",
                    "Monitor symptoms closely"
                ],
                "when_to_consult": (
                    "Seek medical care if symptoms related to the reported disease appear."
                )
            },
            "hi": {
                "title": "रिपोर्ट किया गया रोग प्रकोप",
                "message": "आधिकारिक सार्वजनिक स्वास्थ्य स्रोतों ने आपके क्षेत्र में रोग प्रकोप की रिपोर्ट की है।",
                "preventive_steps": [
                    "स्थानीय स्वास्थ्य अधिकारियों द्वारा जारी मार्गदर्शन का पालन करें",
                    "सख्त स्वच्छता प्रथाओं को बनाए रखें",
                    "सलाह दिए जाने पर भीड़भाड़ वाले या उच्च जोखिम वाले क्षेत्रों से बचें",
                    "लक्षणों की बारीकी से निगरानी करें"
                ],
                "when_to_consult": "यदि रिपोर्ट की गई बीमारी से संबंधित लक्षण दिखाई दें तो चिकित्सा सहायता लें।"
            },
            "ta": {
                "title": "அறிவிக்கப்பட்ட நோய் பரவல்",
                "message": "அதிகாரப்பூர்வ பொது சுகாதார ஆதாரங்கள் உங்கள் பகுதியில் நோய் பரவல்களை அறிவித்துள்ளன.",
                "preventive_steps": [
                    "உள்ளூர் சுகாதார அதிகாரிகளின் வழிகாட்டுதலைப் பின்பற்றவும்",
                    "கடுமையான சுகாதார நடைமுறைகளை பின்பற்றவும்",
                    "அறிவுறுத்தப்பட்டால் கூட்டமான அல்லது அதிக ஆபத்துள்ள பகுதிகளைத் தவிர்க்கவும்",
                    "அறிகுறிகளை உன்னிப்பாகக் கண்காணிக்கவும்"
                ],
                "when_to_consult": "அறிவிக்கப்பட்ட நோயுடன் தொடர்புடைய அறிகுறிகள் தோன்றினால் மருத்துவ உதவியை நாடவும்."
            }
        },

        "mosquito_borne": {
            "en": {
                "title": "Mosquito-Borne Illness Risk",
                "message": "Health surveillance indicators suggest increased mosquito-related risk.",
                "preventive_steps": [
                    "Eliminate stagnant water around your home",
                    "Use mosquito repellents during dawn and dusk",
                    "Wear full-sleeve clothing outdoors",
                    "Keep water containers tightly covered",
                    "Use mosquito nets while sleeping"
                ],
                "when_to_consult": "Consult a healthcare professional if fever or body aches persist."
            },
            "hi": {
                "title": "मच्छर जनित बीमारी का जोखिम",
                "message": "स्वास्थ्य निगरानी संकेतक मच्छर से संबंधित बढ़े हुए जोखिम का सुझाव देते हैं।",
                "preventive_steps": [
                    "अपने घर के आसपास जमा पानी को खत्म करें",
                    "सुबह और शाम के समय मच्छर भगाने वाली क्रीम का उपयोग करें",
                    "बाहर पूरी बाजू के कपड़े पहनें",
                    "पानी के कंटेनरों को कसकर ढक कर रखें",
                    "सोते समय मच्छरदानी का उपयोग करें"
                ],
                "when_to_consult": "यदि बुखार या शरीर में दर्द बना रहे तो स्वास्थ्य पेशेवर से परामर्श करें।"
            },
            "ta": {
                "title": "கொசு பரவும் நோய் ஆபத்து",
                "message": "சுகாதார கண்காணிப்பு குறிகாட்டிகள் அதிகரித்த கொசு தொடர்பான ஆபத்தை குறிக்கின்றன.",
                "preventive_steps": [
                    "உங்கள் வீட்டைச் சுற்றி தேங்கி நிற்கும் நீரை அகற்றவும்",
                    "விடியல் மற்றும் மாலை நேரங்களில் கொசு விரட்டிகளைப் பயன்படுத்தவும்",
                    "வெளியே முழு கை சட்டை அணியவும்",
                    "நீர் கொள்கலன்களை இறுக்கமாக மூடி வையுங்கள்",
                    "தூங்கும்போது கொசுவலை பயன்படுத்தவும்"
                ],
                "when_to_consult": "காய்ச்சல் அல்லது உடல் வலி நீடித்தால் மருத்துவரை அணுகவும்."
            }
        },

        "respiratory": {
            "en": {
                "title": "Respiratory Health Advisory",
                "message": "Respiratory illness indicators are elevated in some areas.",
                "preventive_steps": [
                    "Maintain hand hygiene",
                    "Wear masks in crowded places",
                    "Ensure good indoor ventilation",
                    "Avoid close contact with sick individuals"
                ],
                "when_to_consult": "Seek care if breathing difficulty or chest pain occurs."
            },
            "hi": {
                "title": "श्वसन स्वास्थ्य सलाहकार",
                "message": "कुछ क्षेत्रों में श्वसन बीमारी के संकेतक ऊंचे हैं।",
                "preventive_steps": [
                    "हाथों की स्वच्छता बनाए रखें",
                    "भीड़भाड़ वाली जगहों पर मास्क पहनें",
                    "घर के अंदर अच्छी हवादारी सुनिश्चित करें",
                    "बीमार व्यक्तियों के निकट संपर्क से बचें"
                ],
                "when_to_consult": "यदि सांस लेने में कठिनाई या सीने में दर्द हो तो देखभाल लें।"
            }
        },

        "waterborne": {
            "en": {
                "title": "Waterborne Disease Risk",
                "message": "Indicators suggest potential waterborne disease risk.",
                "preventive_steps": [
                    "Drink only boiled or purified water",
                    "Wash hands before eating",
                    "Eat freshly cooked food",
                    "Avoid street food during outbreaks",
                    "Practice good food hygiene"
                ],
                "when_to_consult": "Seek care if diarrhea or vomiting persists beyond 24 hours."
            }
        },

        "general_health": {
            "en": {
                "title": "General Health Advisory",
                "message": "Continue following healthy practices to stay safe.",
                "preventive_steps": [
                    "Drink clean water",
                    "Eat freshly prepared food",
                    "Maintain personal hygiene",
                    "Get adequate rest"
                ],
                "when_to_consult": "Consult a doctor if symptoms persist."
            }
        }
    }

    @staticmethod
    def get_template(category: str, language: str = "en") -> Dict:
        """Get advisory template for category and language"""
        base = AdvisoryTemplates.CATEGORY_TEMPLATES.get(
            category,
            AdvisoryTemplates.CATEGORY_TEMPLATES["general_health"]
        )
        return base.get(language, base["en"])


# ------------------------------------------------------------------
# DYNAMIC ADVISORY GENERATOR
# ------------------------------------------------------------------

class DynamicAdvisoryGenerator:
    """Generate advisories dynamically from signals"""

    def __init__(self):
        self.signal_engine = SignalCategoryEngine()
        self.templates = AdvisoryTemplates()

    def generate_advisory(
        self,
        state: str,
        state_signals: Dict,
        language: str = "en"
    ) -> Optional[Dict]:
        """
        Generate advisory for a state based on its signals

        Returns None if risk is too low
        """
        categories = self.signal_engine.infer_categories(state_signals)
        risk_level = self.signal_engine.calculate_risk_level(state_signals)

        # Don't send advisory for low risk general health
        if risk_level == "low" and categories == ["general_health"]:
            return None

        # Use primary category for template
        primary_category = categories[0]
        template = self.templates.get_template(primary_category, language)

        # Build advisory with signal context
        advisory = {
            "state": state,
            "risk_level": risk_level,
            "inferred_categories": categories,
            "issued_date": datetime.utcnow().isoformat(),
            "content": template,
            "signals": {
                "reported_diseases": state_signals.get("reported_diseases", []),
                "weather": state_signals.get("weather", {}),
                "official_alerts": state_signals.get("official_health_alerts", []),
                "last_updated": state_signals.get("last_updated")
            },
            "sources": state_signals.get("__sources__", [])
        }

        logger.info(
            f"✅ Advisory generated: {state} | risk={risk_level} | "
            f"categories={categories} | diseases={state_signals.get('reported_diseases', [])}"
        )

        return advisory

    def format_alert_message(self, advisory: Dict, language: str = "en") -> str:
        """Format advisory into user-friendly message"""
        content = advisory["content"]

        # Risk level emoji
        emoji_map = {
            "low": "🟢",
            "moderate": "🟡",
            "elevated": "🟠",
            "high": "🔴"
        }
        emoji = emoji_map.get(advisory["risk_level"], "⚠️")

        msg_parts = [
            f"{emoji} *Public Health Advisory — {advisory['state']}*",
            "",
            f"*{content['title']}*",
            "",
            content["message"]
        ]

        # Add reported diseases if available
        reported_diseases = advisory["signals"].get("reported_diseases", [])
        if reported_diseases:
            diseases_str = ", ".join([d.title() for d in reported_diseases])
            msg_parts.append(f"\n📋 *Mentioned diseases:* {diseases_str}")

        msg_parts.extend(["", "*Preventive Steps:*"])
        for i, step in enumerate(content["preventive_steps"], 1):
            msg_parts.append(f"{i}. {step}")

        msg_parts.extend([
            "",
            "*When to Consult:*",
            content["when_to_consult"]
        ])

        # Add sources
        sources = advisory.get("sources", [])
        if sources:
            msg_parts.append(f"\n📊 *Sources:* {', '.join(sources)}")

        msg_parts.append(
            "\n⚠️ _This advisory is informational and not a medical diagnosis._"
        )

        return "\n".join(msg_parts)