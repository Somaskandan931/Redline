"""
Signal-Based Outbreak Alert Engine for Redline Health Bot
Generates advisories dynamically from health surveillance signals
"""

import json
import logging
from typing import Optional, Dict, List, Tuple
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class SignalBasedOutbreakEngine:
    """
    Signal-driven outbreak alert engine

    Principles:
    - State signals → Risk category → Advisory generation
    - No hardcoded disease content
    - Transparent signal usage
    - Fully dynamic & updateable
    """

    def __init__(self, signals_path: str):
        self.signals_path = Path(signals_path)
        self.state_signals: Dict[str, Dict] = {}
        self.metadata: Dict = {}

        self._load_signals()

        from backend.alerts.advisory_generator import DynamicAdvisoryGenerator
        self.advisory_generator = DynamicAdvisoryGenerator()

        # Cooldown period (days)
        self.alert_cooldown_days = 7

        logger.info("✅ Signal-Based Outbreak Engine initialized")
        logger.info(f"   States loaded: {len(self.state_signals)}")

    # ------------------------------------------------------------------
    # SIGNAL LOADING
    # ------------------------------------------------------------------

    def _load_signals(self) -> None:
        """Load state health signals from JSON"""
        try:
            with self.signals_path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            self.state_signals = data.get("states", {})
            self.metadata = data.get("metadata", {})

            logger.info(f"✅ Loaded signals for {len(self.state_signals)} states")

        except FileNotFoundError:
            logger.error(f"❌ Signals file not found: {self.signals_path}")
            self.state_signals = {}
            self.metadata = {}

        except json.JSONDecodeError as e:
            logger.error(f"❌ Invalid JSON format: {e}")
            self.state_signals = {}
            self.metadata = {}

        except Exception as e:
            logger.exception("❌ Failed to load signals")
            self.state_signals = {}
            self.metadata = {}

    # ------------------------------------------------------------------
    # ADVISORY GENERATION
    # ------------------------------------------------------------------

    def get_advisory_for_state(
        self,
        state: str,
        language: str = "en"
    ) -> Optional[Dict]:
        """
        Generate advisory for a given state based on signals
        """
        state_key = state.strip()

        if state_key not in self.state_signals:
            logger.debug(f"No signals for state: {state_key}")
            return None

        signals = self.state_signals[state_key]

        advisory = self.advisory_generator.generate_advisory(
            state=state_key,
            state_signals=signals,
            language=language
        )

        return advisory or None

    def format_alert_message(
        self,
        advisory: Dict,
        language: str = "en"
    ) -> str:
        """Format advisory for user delivery"""
        return self.advisory_generator.format_alert_message(
            advisory=advisory,
            language=language
        )

    # ------------------------------------------------------------------
    # ALERT DECISION LOGIC
    # ------------------------------------------------------------------

    def should_send_alert(
        self,
        user_state: str,
        last_alert_date: Optional[str],
        user_alerts_enabled: bool = True
    ) -> Tuple[bool, Optional[str]]:
        """
        Decide whether an alert should be sent
        """
        if not user_alerts_enabled:
            return False, "alerts_disabled"

        advisory = self.get_advisory_for_state(user_state)
        if not advisory:
            return False, "no_advisory"

        risk_level = advisory.get("risk_level", "low")
        if risk_level == "low":
            return False, "risk_low"

        if last_alert_date:
            try:
                last_sent = datetime.fromisoformat(last_alert_date).date()
                today = datetime.utcnow().date()
                if (today - last_sent).days < self.alert_cooldown_days:
                    return False, "cooldown_active"
            except ValueError:
                logger.warning("Invalid last_alert_date format")

        return True, "send"

    # ------------------------------------------------------------------
    # INSPECTION & TRANSPARENCY
    # ------------------------------------------------------------------

    def get_available_states(self) -> List[str]:
        """States with loaded signals"""
        return sorted(self.state_signals.keys())

    def get_advisory_stats(self) -> Dict:
        """System-wide advisory statistics"""
        stats = {
            "total_states": len(self.state_signals),
            "by_risk_level": {},
            "last_updated": self.metadata.get("last_updated", "unknown")
        }

        for state in self.state_signals:
            advisory = self.get_advisory_for_state(state)
            if not advisory:
                continue

            risk = advisory.get("risk_level", "unknown")
            stats["by_risk_level"][risk] = stats["by_risk_level"].get(risk, 0) + 1

        return stats

    def reload_signals(self) -> None:
        """Reload signals from disk"""
        logger.info("🔄 Reloading health signals")
        self._load_signals()

    def get_signal_transparency_report(
        self,
        state: str
    ) -> Optional[Dict]:
        """
        Transparency report for debugging & audits
        """
        if state not in self.state_signals:
            return None

        signals = self.state_signals[state]
        advisory = self.get_advisory_for_state(state)

        return {
            "state": state,
            "signals_used": signals,
            "inferred_categories": advisory.get("inferred_categories", []) if advisory else [],
            "risk_level": advisory.get("risk_level", "none") if advisory else "none",
            "sources": signals.get("__sources__", []),
            "signals_last_updated": signals.get("last_updated"),
            "engine_last_updated": self.metadata.get("last_updated")
        }
