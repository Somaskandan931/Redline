"""
Alert Dispatcher for Redline Health Bot
Manages user alert preferences and dispatching
"""
import json
import logging
from typing import Optional, Dict, List
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class AlertDispatcher:
    """
    Manages user alert preferences and dispatching
    
    Features:
    - User opt-in/opt-out
    - State preference storage
    - Alert tracking (prevent spam)
    - Multi-language support
    """
    
    def __init__(self, preferences_file: str = "data/user_alert_preferences.json"):
        """
        Initialize alert dispatcher
        
        Args:
            preferences_file: Path to user preferences JSON file
        """
        self.preferences_file = preferences_file
        self.preferences = {}
        self._load_preferences()
        
        # Valid Indian states
        self.valid_states = [
            "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar",
            "Chhattisgarh", "Goa", "Gujarat", "Haryana",
            "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala",
            "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya",
            "Mizoram", "Nagaland", "Odisha", "Punjab",
            "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana",
            "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
            "Delhi", "Jammu and Kashmir", "Ladakh", "Puducherry",
            "Chandigarh", "Dadra and Nagar Haveli", "Daman and Diu",
            "Lakshadweep", "Andaman and Nicobar Islands"
        ]
        
        logger.info("✅ Alert Dispatcher initialized")
        logger.info(f"   Active users: {len(self.preferences)}")
    
    def _load_preferences(self):
        """Load user preferences from file"""
        try:
            preferences_path = Path(self.preferences_file)
            
            # Create file if doesn't exist
            if not preferences_path.exists():
                preferences_path.parent.mkdir(parents=True, exist_ok=True)
                with open(preferences_path, 'w', encoding='utf-8') as f:
                    json.dump({}, f)
                logger.info(f"✅ Created new preferences file: {self.preferences_file}")
                self.preferences = {}
                return
            
            with open(preferences_path, 'r', encoding='utf-8') as f:
                self.preferences = json.load(f)
            
            logger.info(f"✅ Loaded preferences for {len(self.preferences)} users")
            
        except Exception as e:
            logger.error(f"❌ Failed to load preferences: {e}")
            self.preferences = {}
    
    def _save_preferences(self):
        """Save user preferences to file"""
        try:
            with open(self.preferences_file, 'w', encoding='utf-8') as f:
                json.dump(self.preferences, f, indent=2, ensure_ascii=False)
            logger.info("✅ Preferences saved")
        except Exception as e:
            logger.error(f"❌ Failed to save preferences: {e}")
    
    def enable_alerts(
        self, 
        user_id: int, 
        state: str,
        language: str = 'en'
    ) -> Dict:
        """
        Enable outbreak alerts for a user
        
        Args:
            user_id: Telegram user ID
            state: User's state (India only)
            language: Preferred language
        
        Returns:
            Result dict with success status and message
        """
        # Validate state
        state_normalized = state.strip().title()
        
        if state_normalized not in self.valid_states:
            return {
                'success': False,
                'message': self._get_invalid_state_message(language),
                'suggested_states': self._suggest_states(state)
            }
        
        # Create/update user preferences
        user_id_str = str(user_id)
        
        self.preferences[user_id_str] = {
            'user_id': user_id,
            'state': state_normalized,
            'alerts_enabled': True,
            'language': language,
            'enabled_date': datetime.now().isoformat(),
            'last_alert_sent': None
        }
        
        self._save_preferences()
        
        logger.info(f"✅ Alerts enabled for user {user_id} - State: {state_normalized}")
        
        return {
            'success': True,
            'message': self._get_enable_success_message(state_normalized, language),
            'state': state_normalized
        }
    
    def disable_alerts(self, user_id: int, language: str = 'en') -> Dict:
        """
        Disable outbreak alerts for a user
        
        Args:
            user_id: Telegram user ID
            language: Preferred language
        
        Returns:
            Result dict with success status and message
        """
        user_id_str = str(user_id)
        
        if user_id_str in self.preferences:
            self.preferences[user_id_str]['alerts_enabled'] = False
            self._save_preferences()
            
            logger.info(f"✅ Alerts disabled for user {user_id}")
            
            return {
                'success': True,
                'message': self._get_disable_success_message(language)
            }
        else:
            return {
                'success': False,
                'message': self._get_not_subscribed_message(language)
            }
    
    def get_user_preferences(self, user_id: int) -> Optional[Dict]:
        """Get user's alert preferences"""
        user_id_str = str(user_id)
        return self.preferences.get(user_id_str)
    
    def update_last_alert(self, user_id: int):
        """Update timestamp of last alert sent to user"""
        user_id_str = str(user_id)
        
        if user_id_str in self.preferences:
            self.preferences[user_id_str]['last_alert_sent'] = datetime.now().isoformat()
            self._save_preferences()
            logger.info(f"✅ Updated last_alert_sent for user {user_id}")
    
    def get_users_for_state(self, state: str) -> List[Dict]:
        """
        Get all users subscribed to alerts for a specific state
        
        Args:
            state: State name
        
        Returns:
            List of user preference dicts
        """
        state_normalized = state.strip().title()
        
        users = [
            pref for pref in self.preferences.values()
            if pref['state'] == state_normalized and pref['alerts_enabled']
        ]
        
        return users
    
    def get_all_subscribed_users(self) -> List[Dict]:
        """Get all users with alerts enabled"""
        return [
            pref for pref in self.preferences.values()
            if pref['alerts_enabled']
        ]
    
    def get_stats(self) -> Dict:
        """Get dispatcher statistics"""
        total_users = len(self.preferences)
        active_users = sum(
            1 for pref in self.preferences.values()
            if pref['alerts_enabled']
        )
        
        states_coverage = {}
        for pref in self.preferences.values():
            if pref['alerts_enabled']:
                state = pref['state']
                states_coverage[state] = states_coverage.get(state, 0) + 1
        
        return {
            'total_users': total_users,
            'active_users': active_users,
            'inactive_users': total_users - active_users,
            'states_coverage': states_coverage,
            'top_states': sorted(
                states_coverage.items(), 
                key=lambda x: x[1], 
                reverse=True
            )[:5]
        }
    
    def _suggest_states(self, query: str) -> List[str]:
        """Suggest valid states based on partial input"""
        query_lower = query.lower()
        suggestions = [
            state for state in self.valid_states
            if query_lower in state.lower()
        ]
        return suggestions[:5]  # Return top 5 matches
    
    # ========== Localized Messages ==========
    
    def _get_enable_success_message(self, state: str, lang: str) -> str:
        """Get success message for enabling alerts"""
        messages = {
            'en': (
                f"✅ *Outbreak Alerts Enabled!*\n\n"
                f"You will now receive public health advisories for *{state}*.\n\n"
                f"*What you'll get:*\n"
                f"• Disease outbreak notifications\n"
                f"• Prevention tips\n"
                f"• When to seek medical care\n"
                f"• Official source information\n\n"
                f"⚠️ _You'll only receive alerts when there's important health information for your state._\n\n"
                f"To disable: Send `/stopalerts`"
            ),
            'hi': (
                f"✅ *आउटब्रेक अलर्ट सक्षम!*\n\n"
                f"आपको अब *{state}* के लिए सार्वजनिक स्वास्थ्य सलाह मिलेगी।\n\n"
                f"*आपको क्या मिलेगा:*\n"
                f"• रोग प्रकोप सूचनाएं\n"
                f"• रोकथाम सुझाव\n"
                f"• डॉक्टर को कब दिखाना है\n"
                f"• आधिकारिक स्रोत जानकारी\n\n"
                f"⚠️ _आपको केवल तभी अलर्ट मिलेगा जब आपके राज्य के लिए महत्वपूर्ण स्वास्थ्य जानकारी हो।_\n\n"
                f"बंद करने के लिए: `/stopalerts` भेजें"
            ),
            'ta': (
                f"✅ *நோய் பரவல் எச்சரிக்கைகள் இயக்கப்பட்டன!*\n\n"
                f"இனி *{state}* க்கான பொது சுகாதார அறிவுரைகளைப் பெறுவீர்கள்.\n\n"
                f"*நீங்கள் பெறுவது:*\n"
                f"• நோய் பரவல் அறிவிப்புகள்\n"
                f"• தடுப்பு குறிப்புகள்\n"
                f"• மருத்துவரை எப்போது அணுகுவது\n"
                f"• அதிகாரப்பூர்வ ஆதார தகவல்\n\n"
                f"⚠️ _உங்கள் மாநிலத்திற்கு முக்கியமான சுகாதார தகவல் இருக்கும்போது மட்டுமே எச்சரிக்கை பெறுவீர்கள்._\n\n"
                f"நிறுத்த: `/stopalerts` அனுப்பவும்"
            )
        }
        return messages.get(lang, messages['en'])
    
    def _get_disable_success_message(self, lang: str) -> str:
        """Get success message for disabling alerts"""
        messages = {
            'en': (
                "❌ *Outbreak Alerts Disabled*\n\n"
                "You will no longer receive health advisories.\n\n"
                "You can re-enable anytime by sending `/enablealerts`"
            ),
            'hi': (
                "❌ *आउटब्रेक अलर्ट बंद*\n\n"
                "आपको अब स्वास्थ्य सलाह नहीं मिलेगी।\n\n"
                "आप `/enablealerts` भेजकर कभी भी फिर से सक्षम कर सकते हैं"
            ),
            'ta': (
                "❌ *நோய் பரவல் எச்சரிக்கைகள் முடக்கப்பட்டன*\n\n"
                "இனி சுகாதார அறிவுரைகளைப் பெற மாட்டீர்கள்.\n\n"
                "`/enablealerts` அனுப்பி எப்போது வேண்டுமானாலும் மீண்டும் இயக்கலாம்"
            )
        }
        return messages.get(lang, messages['en'])
    
    def _get_invalid_state_message(self, lang: str) -> str:
        """Get message for invalid state"""
        messages = {
            'en': (
                "❌ *Invalid State*\n\n"
                "Please provide a valid Indian state name.\n\n"
                "*Example:*\n"
                "`/enablealerts Tamil Nadu`\n\n"
                "Common states: Tamil Nadu, Karnataka, Maharashtra, Delhi, Kerala"
            ),
            'hi': (
                "❌ *अमान्य राज्य*\n\n"
                "कृपया एक मान्य भारतीय राज्य का नाम दें।\n\n"
                "*उदाहरण:*\n"
                "`/enablealerts Tamil Nadu`\n\n"
                "सामान्य राज्य: तमिलनाडु, कर्नाटक, महाराष्ट्र, दिल्ली, केरल"
            ),
            'ta': (
                "❌ *தவறான மாநிலம்*\n\n"
                "தயவுசெய்து சரியான இந்திய மாநிலப் பெயரை வழங்கவும்.\n\n"
                "*எடுத்துக்காட்டு:*\n"
                "`/enablealerts Tamil Nadu`\n\n"
                "பொதுவான மாநிலங்கள்: தமிழ்நாடு, கர்நாடகா, மகாராஷ்டிரா, டெல்லி, கேரளா"
            )
        }
        return messages.get(lang, messages['en'])
    
    def _get_not_subscribed_message(self, lang: str) -> str:
        """Get message when user is not subscribed"""
        messages = {
            'en': (
                "ℹ️ You don't have outbreak alerts enabled.\n\n"
                "To enable: `/enablealerts [Your State]`\n"
                "Example: `/enablealerts Tamil Nadu`"
            ),
            'hi': (
                "ℹ️ आपके पास आउटब्रेक अलर्ट सक्षम नहीं है।\n\n"
                "सक्षम करने के लिए: `/enablealerts [आपका राज्य]`\n"
                "उदाहरण: `/enablealerts Tamil Nadu`"
            ),
            'ta': (
                "ℹ️ உங்களிடம் நோய் பரவல் எச்சரிக்கைகள் இயக்கப்படவில்லை.\n\n"
                "இயக்க: `/enablealerts [உங்கள் மாநிலம்]`\n"
                "எடுத்துக்காட்டு: `/enablealerts Tamil Nadu`"
            )
        }
        return messages.get(lang, messages['en'])