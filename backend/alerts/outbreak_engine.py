"""
Outbreak Alert Engine for Redline Health Bot
Manages region-based health advisories with opt-in alerts
"""
import json
import logging
from typing import Optional, Dict, List, Tuple
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)


class OutbreakAlertEngine:
    """
    Core engine for outbreak alerts
    
    Principles:
    - Informational only (no panic messaging)
    - India-specific
    - Opt-in & opt-out
    - Source-backed
    - No case numbers or predictions
    """
    
    def __init__(self, advisory_store_path: str):
        """
        Initialize outbreak alert engine
        
        Args:
            advisory_store_path: Path to advisory_store.json
        """
        self.advisory_store_path = advisory_store_path
        self.advisories = []
        self.metadata = {}
        self._load_advisories()
        
        # Cooldown period (days) between alerts for same state/disease
        self.alert_cooldown_days = 7
        
        logger.info(f"✅ Outbreak Alert Engine initialized")
        logger.info(f"   Active advisories: {len(self.advisories)}")
        logger.info(f"   States covered: {self.metadata.get('active_states', [])}")
    
    def _load_advisories(self):
        """Load advisories from JSON file"""
        try:
            with open(self.advisory_store_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.advisories = data.get('advisories', [])
            self.metadata = data.get('metadata', {})
            
            # Filter out expired advisories
            active_advisories = []
            today = datetime.now().date()
            
            for advisory in self.advisories:
                valid_until = datetime.fromisoformat(
                    advisory['valid_until']
                ).date()
                
                if valid_until >= today:
                    active_advisories.append(advisory)
                else:
                    logger.info(f"Skipping expired advisory: {advisory['id']}")
            
            self.advisories = active_advisories
            logger.info(f"✅ Loaded {len(self.advisories)} active advisories")
            
        except FileNotFoundError:
            logger.error(f"❌ Advisory store not found: {self.advisory_store_path}")
            self.advisories = []
            self.metadata = {}
        except json.JSONDecodeError as e:
            logger.error(f"❌ Invalid JSON in advisory store: {e}")
            self.advisories = []
            self.metadata = {}
        except Exception as e:
            logger.error(f"❌ Failed to load advisories: {e}")
            self.advisories = []
            self.metadata = {}
    
    def get_advisory_for_state(
        self, 
        state: str, 
        language: str = 'en'
    ) -> Optional[Dict]:
        """
        Get active advisory for a state
        
        Args:
            state: State name (e.g., "Tamil Nadu")
            language: Language code (en, hi, ta, etc.)
        
        Returns:
            Advisory dict or None
        """
        # Normalize state name
        state_normalized = state.strip().title()
        
        # Find most recent advisory for state
        matching_advisories = [
            adv for adv in self.advisories 
            if adv['state'] == state_normalized
        ]
        
        if not matching_advisories:
            logger.info(f"No advisories found for state: {state_normalized}")
            return None
        
        # Sort by issued date (most recent first)
        matching_advisories.sort(
            key=lambda x: x['issued_date'], 
            reverse=True
        )
        
        latest_advisory = matching_advisories[0]
        
        # Get language-specific content
        advisory_content = latest_advisory['advisory'].get(
            language, 
            latest_advisory['advisory']['en']
        )
        
        return {
            'id': latest_advisory['id'],
            'state': latest_advisory['state'],
            'disease': latest_advisory['disease'],
            'risk_level': latest_advisory['risk_level'],
            'issued_date': latest_advisory['issued_date'],
            'valid_until': latest_advisory['valid_until'],
            'content': advisory_content,
            'source': latest_advisory['source'],
            'source_url': latest_advisory.get('source_url')
        }
    
    def format_alert_message(
        self, 
        advisory: Dict, 
        language: str = 'en'
    ) -> str:
        """
        Format advisory into user-friendly alert message
        
        Args:
            advisory: Advisory dict from get_advisory_for_state()
            language: Language code
        
        Returns:
            Formatted alert message
        """
        content = advisory['content']
        state = advisory['state']
        disease = advisory['disease'].title()
        source = advisory['source']
        
        # Risk level emoji
        risk_emoji = {
            'low': '🟢',
            'moderate': '🟡',
            'elevated': '🟠',
            'high': '🔴'
        }
        emoji = risk_emoji.get(advisory['risk_level'], '⚠️')
        
        # Build message
        message_parts = [
            f"{emoji} *Public Health Advisory – {state}*",
            "",
            f"*{content['title']}*",
            "",
            content['message'],
            "",
            "*Preventive Steps:*"
        ]
        
        # Add preventive steps
        for i, step in enumerate(content['preventive_steps'], 1):
            message_parts.append(f"{i}. {step}")
        
        # Add consultation guidance
        message_parts.extend([
            "",
            f"*When to Consult:*",
            content['when_to_consult'],
            "",
            f"_Source: {source}_"
        ])
        
        # Add disclaimer
        disclaimers = {
            'en': "\n\n⚠️ _This is an informational advisory only. For medical concerns, please consult a healthcare professional._",
            'hi': "\n\n⚠️ _यह केवल सूचनात्मक सलाह है। चिकित्सा संबंधी चिंताओं के लिए, कृपया स्वास्थ्य पेशेवर से परामर्श करें।_",
            'ta': "\n\n⚠️ _இது தகவல் அறிவிப்பு மட்டுமே. மருத்துவ கவலைகளுக்கு, தயவுசெய்து சுகாதார நிபுணரை அணுகவும்._",
            'te': "\n\n⚠️ _ఇది సమాచార సలహా మాత్రమే. వైద్య సమస్యల కోసం, దయచేసి ఆరోగ్య నిపుణుడిని సంప్రదించండి._",
            'kn': "\n\n⚠️ _ಇದು ಮಾಹಿತಿ ಸಲಹೆ ಮಾತ್ರ. ವೈದ್ಯಕೀಯ ಕಾಳಜಿಗಳಿಗಾಗಿ, ದಯವಿಟ್ಟು ಆರೋಗ್ಯ ವೃತ್ತಿಪರರನ್ನು ಸಂಪರ್ಕಿಸಿ._",
            'ml': "\n\n⚠️ _ഇത് വിവരദായക ഉപദേശം മാത്രമാണ്. വൈദ്യപരമായ ആശങ്കകൾക്ക്, ദയവായി ആരോഗ്യ പ്രൊഫഷണലിനെ സമീപിക്കുക._"
        }
        
        message_parts.append(disclaimers.get(language, disclaimers['en']))
        
        return "\n".join(message_parts)
    
    def should_send_alert(
        self, 
        user_state: str,
        last_alert_date: Optional[str],
        user_alerts_enabled: bool = True
    ) -> Tuple[bool, Optional[str]]:
        """
        Decide if alert should be sent to user
        
        Args:
            user_state: User's state
            last_alert_date: ISO date string of last alert sent
            user_alerts_enabled: Whether user has alerts enabled
        
        Returns:
            (should_send: bool, reason: str)
        """
        # Check if alerts enabled
        if not user_alerts_enabled:
            return False, "alerts_disabled"
        
        # Check if there's an advisory for user's state
        advisory = self.get_advisory_for_state(user_state)
        if not advisory:
            return False, "no_advisory_for_state"
        
        # Check cooldown period
        if last_alert_date:
            try:
                last_sent = datetime.fromisoformat(last_alert_date).date()
                today = datetime.now().date()
                days_since = (today - last_sent).days
                
                if days_since < self.alert_cooldown_days:
                    return False, f"cooldown_active_{days_since}_days"
            except ValueError:
                logger.warning(f"Invalid last_alert_date: {last_alert_date}")
        
        # Check if advisory is new
        if last_alert_date:
            try:
                last_sent = datetime.fromisoformat(last_alert_date).date()
                advisory_date = datetime.fromisoformat(
                    advisory['issued_date']
                ).date()
                
                if advisory_date <= last_sent:
                    return False, "advisory_not_new"
            except ValueError:
                pass
        
        return True, "send_alert"
    
    def get_available_states(self) -> List[str]:
        """Get list of states with active advisories"""
        states = set(adv['state'] for adv in self.advisories)
        return sorted(list(states))
    
    def get_advisory_stats(self) -> Dict:
        """Get statistics about current advisories"""
        stats = {
            'total_advisories': len(self.advisories),
            'states_covered': len(self.get_available_states()),
            'by_risk_level': {},
            'by_disease': {},
            'last_updated': self.metadata.get('last_updated', 'Unknown')
        }
        
        # Count by risk level
        for advisory in self.advisories:
            risk = advisory['risk_level']
            stats['by_risk_level'][risk] = stats['by_risk_level'].get(risk, 0) + 1
        
        # Count by disease
        for advisory in self.advisories:
            disease = advisory['disease']
            stats['by_disease'][disease] = stats['by_disease'].get(disease, 0) + 1
        
        return stats
    
    def reload_advisories(self):
        """Reload advisories from file (for updates)"""
        logger.info("🔄 Reloading advisories...")
        self._load_advisories()
        logger.info(f"✅ Reload complete: {len(self.advisories)} active advisories")