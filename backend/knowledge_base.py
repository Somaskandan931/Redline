import json
import logging
from typing import Optional, List, Dict
import csv
from collections import defaultdict

logger = logging.getLogger(__name__)


class HealthKnowledgeBase:
    """Knowledge Base for health information loaded from JSON"""

    def __init__(self, kb_path: str):
        self.kb_path = kb_path
        self.data = self._load_kb()

        # ✅ NEW: Setup disease aliases for multi-language support
        self._setup_disease_aliases()

        # Load CSV vaccination data (supplementary only)
        csv_path = "C:/Users/somas/PycharmProjects/Redline/data/245453521061489663873_raw_lines.csv"
        csv_vaccines = self._load_vaccination_csv(csv_path)

        # Merge CSV data as supplementary information
        for disease, csv_text in csv_vaccines.items():
            if disease not in self.data:
                self.data[disease] = {}

            # Store separately - never override JSON
            self.data[disease]["vaccination_csv"] = csv_text

        logger.info(f"✅ Knowledge Base loaded: {len(self.data)} diseases")
        logger.info(f"   Available diseases: {', '.join(self.data.keys())}")
        logger.info("✅ JSON + CSV vaccination knowledge loaded safely")

    def _load_kb(self) -> Dict:
        """Load knowledge base from JSON file"""
        try:
            with open(self.kb_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Validate structure
            if not isinstance(data, dict):
                raise ValueError("KB must be a dictionary")

            # Log available fields for first disease
            if data:
                first_disease = list(data.keys())[0]
                fields = list(data[first_disease].keys())
                logger.info(f"   Available fields: {', '.join(fields)}")

            return data

        except FileNotFoundError:
            logger.error(f"❌ KB file not found: {self.kb_path}")
            return {}
        except json.JSONDecodeError as e:
            logger.error(f"❌ Invalid JSON in KB file: {e}")
            return {}
        except Exception as e:
            logger.error(f"❌ Failed to load KB: {e}")
            return {}

    def _load_vaccination_csv(self, csv_path: str) -> Dict:
        """
        Load vaccination knowledge from CSV and organize by disease
        CSV is SUPPLEMENTARY only - never overrides JSON
        """
        vaccination_data = defaultdict(list)

        try:
            with open(csv_path, encoding="utf-8") as f:
                reader = csv.reader(f)
                for row in reader:
                    if not row or len(row) < 2:
                        continue

                    disease = row[0].lower().strip()
                    info = row[1].strip()

                    if disease and info:
                        vaccination_data[disease].append(info)

            # Convert lists to formatted strings
            return {
                disease: "\n• " + "\n• ".join(items)
                for disease, items in vaccination_data.items()
            }

        except Exception as e:
            logger.error(f"❌ Failed to load vaccination CSV: {e}")
            return {}

    # ✅ NEW METHOD
    def _setup_disease_aliases(self):
        """Setup multi-language aliases for disease matching"""
        self.disease_aliases = {
            'dengue': [
                'dengue', 'डेंगू', 'டெங்கு', 'డెంగ్యూ', 'ಡೆಂಗ್ಯೂ', 'ഡെങ്കി',
                'ডেঙ্গু', 'ડેન્ગ્યુ', 'ਡੈਂਗੂ'
            ],
            'malaria': [
                'malaria', 'मलेरिया', 'மலேரியா', 'మలేరియా', 'ಮಲೇರಿಯಾ', 'മലേറിയ',
                'ম্যালেরিয়া', 'મેલેરિયા', 'ਮਲੇਰੀਆ'
            ],
            'covid-19': [
                'covid', 'covid-19', 'corona', 'coronavirus', 'कोरोना', 'कोविड',
                'கொரோனா', 'కరోనా', 'ಕೊರೊನಾ', 'കൊറോണ', 'করোনা', 'કોરોના', 'ਕੋਰੋਨਾ'
            ],
            'typhoid': [
                'typhoid', 'टाइफाइड', 'டைபாய்டு', 'టైఫాయిడ్', 'ಟೈಫಾಯಿಡ್',
                'ടൈഫോയ്ഡ്', 'টাইফয়েড', 'ટાઈફોઈડ', 'ਟਾਈਫਾਈਡ'
            ],
            'tuberculosis': [
                'tuberculosis', 'tb', 'टीबी', 'क्षय रोग', 'காச நோய்', 'క్షయవ్యాధి',
                'ಕ್ಷಯರೋಗ', 'ക്ഷയരോഗം', 'যক্ষ্মা', 'ટીબી', 'ਤਪਦਿਕ', 'ଯକ୍ଷ୍ମା'
            ],
            'chickenpox': [
                'chickenpox', 'chicken pox', 'चिकनपॉक्स', 'சின்னம்மை', 'చికెన్‌పాక్స్',
                'ಚಿಕನ್‌ಪಾಕ್ಸ್', 'ചിക്കൻപോക്സ്', 'জলবসন্ত', 'ચિકનપોક્સ', 'ਚਿਕਨਪੌਕਸ'
            ],
            'measles': [
                'measles', 'खसरा', 'தட்டம்மை', 'మీజిల్స్', 'ದಡಾರು', 'അഞ്ചിമ',
                'হাম', 'ઓરી', 'ਖਸਰਾ'
            ],
            'polio': [
                'polio', 'पोलियो', 'போலியோ', 'పోలియో', 'ಪೋಲಿಯೋ', 'പോളിയോ',
                'পোলিও', 'પોલિયો', 'ਪੋਲੀਓ'
            ]
        }
        logger.info("✅ Disease aliases configured for multi-language support")

    # ✅ NEW METHOD
    def _normalize_disease_name(self, disease: str) -> Optional[str]:
        """
        Normalize disease name using aliases
        Returns canonical disease name or None if not found
        """
        disease_lower = disease.lower().strip()

        # Direct match
        if disease_lower in self.data:
            return disease_lower

        # Check aliases
        for canonical_name, aliases in self.disease_aliases.items():
            for alias in aliases:
                if alias.lower() == disease_lower:
                    logger.info(f"✅ Normalized '{disease}' → '{canonical_name}' (alias match)")
                    return canonical_name

        return None

    # ✅ MODIFIED METHOD (enhanced with alias support)
    def get_disease_info(self, disease: str, field: str = None, confidence: float = 1.0) -> Optional[str]:
        """
        Get information about a disease (ENHANCED with alias support)

        Args:
            disease: Disease name (e.g., 'dengue', 'डेंगू', 'malaria')
            field: Specific field to retrieve (e.g., 'symptoms', 'prevention')
            confidence: Model confidence (restricts info for low confidence)

        Returns:
            Requested information or None if not found
        """
        if not disease:
            return None

        # ⭐ ENHANCED: Normalize disease name using aliases
        normalized_disease = self._normalize_disease_name(disease)

        # Check if disease exists
        if not normalized_disease:
            logger.warning(f"Disease '{disease}' not found in KB (tried aliases too)")
            logger.info(f"Available diseases: {list(self.data.keys())}")
            return None

        disease_data = self.data[normalized_disease]

        # SAFETY: For low confidence, only allow safe fields
        if confidence < 0.5 and field not in ["symptoms", "vaccination", "prevention"]:
            logger.warning(f"Low confidence ({confidence:.2f}) - blocking field '{field}'")
            return None

        # Return specific field or all data
        if field:
            # Get JSON info (primary source)
            json_info = disease_data.get(field, "")

            # Get CSV info (supplementary source)
            csv_info = disease_data.get(f"{field}_csv", "")

            # Combine if both exist (JSON first, CSV as reference)
            if json_info and csv_info:
                return (
                    "📘 Official medical guidance:\n"
                    f"{json_info}\n\n"
                    "📄 Additional reference information:\n"
                    f"{csv_info}"
                )

            # Return whichever exists
            info = json_info or csv_info

            if not info:
                logger.warning(f"Field '{field}' not found for disease '{normalized_disease}'")

            return info

        # Return all fields formatted
        return self._format_all_fields(disease_data)

    def _format_all_fields(self, disease_data: Dict) -> str:
        """Format all disease fields into readable text"""
        sections = []

        field_order = ['symptoms', 'prevention', 'vaccination', 'treatment', 'home_care']
        field_titles = {
            'symptoms': '🩺 Symptoms',
            'prevention': '🛡️ Prevention',
            'vaccination': '💉 Vaccination',
            'treatment': '💊 Treatment',
            'home_care': '🏠 Home Care'
        }

        for field in field_order:
            if field in disease_data and disease_data[field]:
                title = field_titles.get(field, field.title())
                sections.append(f"{title}\n{disease_data[field]}")

        return "\n\n".join(sections)

    def get_all_diseases(self) -> List[str]:
        """Get list of all diseases in the knowledge base"""
        return list(self.data.keys())

    def search_diseases(self, query: str) -> List[str]:
        """
        Search for diseases matching the query

        Args:
            query: Search term

        Returns:
            List of matching disease names
        """
        query = query.lower().strip()
        matches = []

        for disease in self.data.keys():
            if query in disease:
                matches.append(disease)

        return matches

    # ✅ MODIFIED METHOD (enhanced with alias support)
    def has_disease(self, disease: str) -> bool:
        """Check if disease exists in KB (ENHANCED with alias support)"""
        normalized = self._normalize_disease_name(disease)
        return normalized is not None

    def get_available_fields(self, disease: str) -> List[str]:
        """Get available information fields for a disease"""
        normalized_disease = self._normalize_disease_name(disease)
        if not normalized_disease:
            return []
        return list(self.data[normalized_disease].keys())

    # ✅ MODIFIED METHOD (enhanced with alias support)
    def get_disease_info_multi(self, disease: str, fields: List[str], confidence: float = 1.0) -> Optional[str]:
        """
        Get multiple fields for a disease (ENHANCED with alias support)

        Args:
            disease: Disease name
            fields: List of fields to retrieve (e.g., ['symptoms', 'prevention'])
            confidence: Model confidence for safety filtering

        Returns:
            Combined information from all requested fields
        """
        if not disease or not fields:
            return None

        # ⭐ ENHANCED: Normalize disease name using aliases
        normalized_disease = self._normalize_disease_name(disease)

        if not normalized_disease:
            logger.warning(f"Disease '{disease}' not found in KB")
            return None

        sections = []
        field_titles = {
            'symptoms': '🩺 Symptoms',
            'prevention': '🛡️ Prevention',
            'vaccination': '💉 Vaccination',
            'treatment': '💊 Treatment',
            'home_care': '🏠 Home Care'
        }

        for field in fields:
            # Safety check for low confidence
            if confidence < 0.5 and field not in ["symptoms", "vaccination", "prevention"]:
                logger.warning(f"Low confidence ({confidence:.2f}) - skipping field '{field}'")
                continue

            # Get info for this field (using normalized disease name)
            info = self.get_disease_info(normalized_disease, field, confidence)

            if info:
                title = field_titles.get(field, field.title())
                sections.append(f"{title}\n{info}")

        if not sections:
            return None

        return "\n\n".join(sections)

    def detect_requested_fields(self, user_query: str) -> List[str]:
        """
        Detect which KB fields the user is asking about

        Args:
            user_query: User's question

        Returns:
            List of KB fields to retrieve
        """
        query_lower = user_query.lower()
        requested_fields = []

        # Keyword mapping (English + Hindi)
        field_keywords = {
            'symptoms': [
                'symptom', 'sign', 'feel', 'experience', 'indication',
                'लक्षण', 'அறிகுறி', 'లక్షణ', 'ಲಕ್ಷಣ', 'ലക്ഷണം'
            ],
            'prevention': [
                'prevent', 'avoid', 'protect', 'stop', 'precaution',
                'रोकथाम', 'தடுப்பு', 'నివారణ', 'ತಡೆಗಟ್ಟುವಿಕೆ', 'പ്രതിരോധം', 'बचाव'
            ],
            'vaccination': [
                'vaccine', 'vaccination', 'immunize', 'shot', 'dose',
                'टीका', 'தடுப்பூசி', 'టీకా', 'ಲಸಿಕೆ', 'വാക്സിൻ'
            ],
            'treatment': [
                'treat', 'cure', 'medicine', 'therapy',
                'इलाज', 'उपचार', 'சிகிச்சை', 'చికిత్స', 'ಚಿಕಿತ್ಸೆ', 'ചികിത്സ'
            ],
            'home_care': [
                'home care', 'home remedy', 'self care', 'at home',
                'घरेलू', 'வீட்டு பராமரிப்பு', 'ఇంటి సంరక్షణ'
            ]
        }

        for field, keywords in field_keywords.items():
            if any(keyword in query_lower for keyword in keywords):
                requested_fields.append(field)

        # If no specific fields detected, default to symptoms
        if not requested_fields:
            requested_fields = ['symptoms']

        return requested_fields