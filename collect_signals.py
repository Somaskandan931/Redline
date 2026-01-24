#!/usr/bin/env python3
"""
Standalone script to collect health signals and update JSON
Run this via cron every hour: 0 * * * * python collect_signals.py
"""

import sys
import json
import logging
from pathlib import Path
from datetime import datetime

# --------------------------------------------------
# Ensure directories exist BEFORE logging
# --------------------------------------------------
Path("logs").mkdir(exist_ok=True)

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from backend.alerts.real_data_collectors import RealTimeSignalAggregator

# --------------------------------------------------
# Configure logging (ONLY ONCE)
# --------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/signal_collection.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


def main():
    """Main collection routine"""
    logger.info("=" * 60)
    logger.info("🔄 Starting health signal collection")
    logger.info("=" * 60)

    try:
        # Initialize aggregator
        aggregator = RealTimeSignalAggregator()
        logger.info("✅ Aggregator initialized")

        # Collect all data
        logger.info("📡 Fetching data from all sources...")
        all_data = aggregator.collect_all_states()

        # Log statistics
        states_count = len(all_data.get("states", {}))
        global_sources = all_data.get("global", {}).get("__sources__", [])

        logger.info(f"✅ Collected signals for {states_count} states")
        logger.info(f"✅ Global sources: {', '.join(global_sources)}")

        # Check for reported diseases
        reported_diseases = all_data.get("global", {}).get("reported_diseases", [])
        if reported_diseases:
            logger.info(f"🔴 Reported diseases: {', '.join(reported_diseases)}")

        # Save to file
        output_path = Path("backend/alerts/state_health_signals.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_data, f, indent=2, ensure_ascii=False)

        logger.info(f"✅ Signals saved to {output_path}")

        # Summary
        logger.info("=" * 60)
        logger.info("📊 COLLECTION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"States updated: {states_count}")
        logger.info(f"Timestamp: {all_data['metadata']['last_updated']}")
        logger.info(f"Version: {all_data['metadata']['version']}")

        # Sample state
        sample_state = list(all_data["states"].keys())[0]
        sample_data = all_data["states"][sample_state]

        logger.info(f"\nSample ({sample_state}):")
        logger.info(f"  Sources: {sample_data.get('__sources__', [])}")
        logger.info(f"  Weather: {sample_data.get('weather', {})}")
        logger.info(f"  Diseases: {sample_data.get('reported_diseases', [])}")

        logger.info("=" * 60)
        logger.info("✅ Collection completed successfully")
        logger.info("=" * 60)

        return 0

    except Exception:
        logger.exception("❌ Collection failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
