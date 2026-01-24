"""
Real-Time Data Collectors for Redline Health Bot
Signal-only, non-diagnostic, preventive surveillance
"""

import logging
import requests
from typing import Dict, Optional
from datetime import datetime, timedelta
import feedparser
from bs4 import BeautifulSoup

from meteostat import Point, Daily

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# WEATHER SIGNALS (REAL-TIME)
# ---------------------------------------------------------------------

class WeatherDataCollector:
    """Real-time weather signals using Open-Meteo"""

    STATE_COORDINATES = {
        "Tamil Nadu": {"lat": 13.0827, "lon": 80.2707},
        "Karnataka": {"lat": 12.9716, "lon": 77.5946},
        "Maharashtra": {"lat": 19.0760, "lon": 72.8777},
        "Delhi": {"lat": 28.6139, "lon": 77.2090},
        "Kerala": {"lat": 8.5241, "lon": 76.9366},
        "West Bengal": {"lat": 22.5726, "lon": 88.3639},
        "Gujarat": {"lat": 23.0225, "lon": 72.5714},
        "Rajasthan": {"lat": 26.9124, "lon": 75.7873},
        "Uttar Pradesh": {"lat": 26.8467, "lon": 80.9462},
        "Andhra Pradesh": {"lat": 16.5062, "lon": 80.6480},
        "Telangana": {"lat": 17.3850, "lon": 78.4867},
        "Punjab": {"lat": 31.6340, "lon": 74.8723},
        "Haryana": {"lat": 28.4595, "lon": 77.0266},
        "Madhya Pradesh": {"lat": 23.2599, "lon": 77.4126},
        "Bihar": {"lat": 25.5941, "lon": 85.1376},
        "Odisha": {"lat": 20.2961, "lon": 85.8245},
    }

    def collect(self, state: str) -> Optional[Dict]:
        if state not in self.STATE_COORDINATES:
            return None

        coords = self.STATE_COORDINATES[state]

        try:
            response = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": coords["lat"],
                    "longitude": coords["lon"],
                    "current": "temperature_2m,relative_humidity_2m,precipitation",
                    "daily": "precipitation_sum",
                    "past_days": 7,
                    "timezone": "Asia/Kolkata"
                },
                timeout=10
            )
            response.raise_for_status()
            data = response.json()

            rain_7d = sum(data.get("daily", {}).get("precipitation_sum", [])[:7])

            return {
                "weather": {
                    "temperature": data["current"]["temperature_2m"],
                    "humidity": data["current"]["relative_humidity_2m"],
                    "rain_7d": rain_7d
                },
                "__sources__": ["open-meteo"]
            }

        except Exception as e:
            logger.error(f"Weather fetch failed for {state}: {e}")
            return None


# ---------------------------------------------------------------------
# OFFICIAL PUBLIC HEALTH SIGNALS
# ---------------------------------------------------------------------

class ReliefWebCollector:
    """WHO / UN-backed health & disaster alerts"""

    BASE_URL = "https://api.reliefweb.int/v1/reports"

    def collect(self) -> Dict:
        try:
            r = requests.get(
                self.BASE_URL,
                params={
                    "appname": "redline",
                    "query[value]": "health India",
                    "filter[field]": "country",
                    "filter[value]": "India",
                    "limit": 10
                },
                timeout=10
            )
            data = r.json()

            alerts = [i["fields"]["title"] for i in data.get("data", [])]

            return {
                "official_health_alerts": alerts,
                "__sources__": ["reliefweb"]
            }

        except Exception as e:
            logger.error(f"ReliefWeb fetch failed: {e}")
            return {}


class WHODONCollector:
    """WHO Disease Outbreak News"""

    FEED_URL = "https://www.who.int/feeds/entity/csr/don/en/rss.xml"

    def collect(self) -> Dict:
        try:
            feed = feedparser.parse(self.FEED_URL)
            return {
                "global_outbreak_mentions": [e.title for e in feed.entries[:5]],
                "__sources__": ["who-don"]
            }
        except Exception as e:
            logger.error(f"WHO DON fetch failed: {e}")
            return {}


class PIBCollector:
    """Press Information Bureau - Government announcements"""

    FEED_URL = "https://pib.gov.in/RssMain.aspx?ModId=6&Lang=1"

    def collect(self) -> Dict:
        try:
            feed = feedparser.parse(self.FEED_URL)
            return {
                "govt_announcements": [e.title for e in feed.entries[:5]],
                "__sources__": ["pib"]
            }
        except Exception as e:
            logger.error(f"PIB fetch failed: {e}")
            return {}


class GDELTCollector:
    """GDELT - Media-based early warning signals"""

    BASE_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

    def collect(self) -> Dict:
        try:
            r = requests.get(
                self.BASE_URL,
                params={
                    "query": "fever OR outbreak OR illness India",
                    "mode": "ArtList",
                    "maxrecords": 20,
                    "format": "json"
                },
                timeout=10
            )
            data = r.json()

            return {
                "media_health_mentions": len(data.get("articles", [])),
                "__sources__": ["gdelt"]
            }

        except Exception as e:
            logger.error(f"GDELT fetch failed: {e}")
            return {}


# ---------------------------------------------------------------------
# ✅ ENHANCED: Disease Mention Extractor
# ---------------------------------------------------------------------

class DiseaseMentionExtractor:
    """
    Extract disease names from official text signals
    (attribution, NOT diagnosis)
    """

    KNOWN_DISEASES = [
        "dengue", "malaria", "chikungunya", "zika",
        "cholera", "typhoid", "covid", "influenza",
        "measles", "nipah", "japanese encephalitis",
        "tuberculosis", "hepatitis", "diarrhea"
    ]

    @staticmethod
    def extract(texts: list) -> list:
        """Extract mentioned diseases from text list"""
        found = set()
        for text in texts:
            t = text.lower()
            for d in DiseaseMentionExtractor.KNOWN_DISEASES:
                if d in t:
                    found.add(d)
        return list(found)


# ---------------------------------------------------------------------
# SIGNAL AGGREGATOR
# ---------------------------------------------------------------------

class RealTimeSignalAggregator:
    """
    Aggregates all signal sources into state-level signals
    """

    def __init__(self):
        self.weather = WeatherDataCollector()
        self.reliefweb = ReliefWebCollector()
        self.who = WHODONCollector()
        self.pib = PIBCollector()
        self.gdelt = GDELTCollector()

    def collect_state_signals(self, state: str) -> Dict:
        """Collect all signals for a specific state"""
        signals = {}
        sources = set()

        # Weather data (state-specific)
        weather_data = self.weather.collect(state)
        if weather_data:
            sources.update(weather_data.get("__sources__", []))
            weather_data.pop("__sources__", None)
            signals.update(weather_data)

        signals["__sources__"] = list(sources)
        signals["last_updated"] = datetime.utcnow().isoformat()

        return signals

    def collect_global_signals(self) -> Dict:
        """Collect global health signals"""
        signals = {}
        sources = set()

        for collector in [self.reliefweb, self.who, self.pib, self.gdelt]:
            data = collector.collect()
            if data:
                sources.update(data.get("__sources__", []))
                data.pop("__sources__", None)
                signals.update(data)

        # Extract disease mentions from official alerts
        all_texts = []
        all_texts.extend(signals.get("official_health_alerts", []))
        all_texts.extend(signals.get("govt_announcements", []))
        all_texts.extend(signals.get("global_outbreak_mentions", []))

        reported_diseases = DiseaseMentionExtractor.extract(all_texts)
        if reported_diseases:
            signals["reported_diseases"] = reported_diseases

        signals["__sources__"] = list(sources)
        signals["last_updated"] = datetime.utcnow().isoformat()

        return signals

    def collect_all_states(self) -> Dict:
        """Collect signals for all states"""
        global_signals = self.collect_global_signals()

        states_data = {}
        for state in WeatherDataCollector.STATE_COORDINATES.keys():
            state_signals = self.collect_state_signals(state)

            # Merge global signals into state signals
            state_signals.update({
                "reported_diseases": global_signals.get("reported_diseases", []),
                "official_health_alerts": global_signals.get("official_health_alerts", []),
                "govt_announcements": global_signals.get("govt_announcements", [])
            })

            states_data[state] = state_signals

        return {
            "states": states_data,
            "global": global_signals,
            "metadata": {
                "version": "3.0-signal-only",
                "last_updated": datetime.utcnow().isoformat(),
                "design": "signal → category → advisory"
            }
        }