import json
import logging
from typing import Optional, List, Dict
import csv
from collections import defaultdict
import os

logger = logging.getLogger( __name__ )


class HealthKnowledgeBase :
    """Knowledge Base for health information loaded from JSON and CSV"""

    def __init__ ( self, kb_path: str, csv_path: Optional[str] = None ) :
        """
        Initialize knowledge base with JSON and CSV sources

        Args:
            kb_path: Path to JSON knowledge base file
            csv_path: Optional path to CSV vaccination data
        """
        self.kb_path = kb_path
        self.csv_path = csv_path or os.path.join(
            os.path.dirname( os.path.dirname( os.path.abspath( __file__ ) ) ),
            "data",
            "245453521061489663873_raw_lines.csv"
        )

        # Load data from both sources
        self.json_data = self._load_json_kb()
        self.csv_vaccines = self._load_vaccination_csv()

        # Merge data
        self.data = self._merge_data_sources()

        # Setup disease aliases
        self._setup_disease_aliases()

        logger.info( f"✅ Knowledge Base loaded successfully" )
        logger.info( f"   JSON diseases: {len( self.json_data )}" )
        logger.info( f"   CSV vaccines: {len( self.csv_vaccines )}" )
        logger.info( f"   Total diseases: {len( self.data )}" )

    def _load_json_kb ( self ) -> Dict :
        """Load knowledge base from JSON file"""
        try :
            with open( self.kb_path, 'r', encoding='utf-8' ) as f :
                data = json.load( f )

            # Validate structure
            if not isinstance( data, dict ) :
                raise ValueError( "KB must be a dictionary" )

            logger.info( f"✅ JSON KB loaded from {self.kb_path}" )
            return data

        except FileNotFoundError :
            logger.error( f"❌ JSON KB file not found: {self.kb_path}" )
            return {}
        except json.JSONDecodeError as e :
            logger.error( f"❌ Invalid JSON in KB file: {e}" )
            return {}
        except Exception as e :
            logger.error( f"❌ Failed to load JSON KB: {e}" )
            return {}

    def _load_vaccination_csv ( self ) -> Dict :
        """
        Load vaccination knowledge from CSV

        Returns: Dictionary mapping disease names to vaccination info
        """
        vaccination_data = defaultdict( str )

        if not os.path.exists( self.csv_path ) :
            logger.warning( f"⚠️ CSV file not found: {self.csv_path}" )
            return {}

        try :
            with open( self.csv_path, encoding="utf-8" ) as f :
                # Read all lines
                lines = f.readlines()

                # Process each line
                current_disease = None
                vaccine_info = []

                for line in lines :
                    line = line.strip()
                    if not line :
                        continue

                    # Check if line contains a disease/vaccine name
                    # This is a simplified parser - you may need to adjust based on actual CSV structure
                    if 'TT-' in line or 'BCG' in line or 'Hepatitis' in line or 'OPV' in line :
                        # Save previous disease info if exists
                        if current_disease and vaccine_info :
                            vaccination_data[current_disease] = "\n".join( vaccine_info )

                        # Start new disease
                        current_disease = self._extract_disease_from_line( line )
                        vaccine_info = [line]
                    elif current_disease :
                        # Continue adding to current disease
                        vaccine_info.append( line )

                # Save last disease
                if current_disease and vaccine_info :
                    vaccination_data[current_disease] = "\n".join( vaccine_info )

            logger.info( f"✅ CSV vaccination data loaded from {self.csv_path}" )
            logger.info( f"   Found vaccines for: {list( vaccination_data.keys() )}" )

            return dict( vaccination_data )

        except Exception as e :
            logger.error( f"❌ Failed to load vaccination CSV: {e}" )
            return {}

    def _extract_disease_from_line ( self, line: str ) -> str :
        """Extract disease name from CSV line"""
        line_lower = line.lower()

        if 'tt' in line_lower :
            return 'tetanus'
        elif 'bcg' in line_lower :
            return 'tuberculosis'
        elif 'hepatitis' in line_lower :
            return 'hepatitis'
        elif 'opv' in line_lower or 'polio' in line_lower :
            return 'polio'
        elif 'pentavalent' in line_lower :
            return 'pentavalent'  # Combination vaccine
        elif 'rotavirus' in line_lower :
            return 'rotavirus'
        elif 'measles' in line_lower or 'mr' in line_lower :
            return 'measles'
        elif 'je' in line_lower :
            return 'japanese_encephalitis'
        elif 'dpt' in line_lower :
            return 'diphtheria_pertussis_tetanus'
        elif 'vitamin a' in line_lower :
            return 'vitamin_a'
        else :
            # Extract first word as disease name
            return line.split()[0].lower()

    def _merge_data_sources ( self ) -> Dict :
        """Merge JSON and CSV data"""
        merged_data = {}

        # Start with JSON data
        for disease, info in self.json_data.items() :
            merged_data[disease] = info.copy()

            # Add CSV vaccination info if available
            csv_disease_name = self._find_matching_csv_disease( disease )
            if csv_disease_name and csv_disease_name in self.csv_vaccines :
                # Add CSV info as supplementary vaccination data
                if 'vaccination' in merged_data[disease] :
                    merged_data[disease][
                        'vaccination'] += f"\n\n📋 **Additional Vaccination Schedule:**\n{self.csv_vaccines[csv_disease_name]}"
                else :
                    merged_data[disease][
                        'vaccination'] = f"📋 **Vaccination Schedule:**\n{self.csv_vaccines[csv_disease_name]}"

        # Add diseases only in CSV but not in JSON
        for csv_disease, csv_info in self.csv_vaccines.items() :
            if not any( csv_disease in d.lower() for d in merged_data.keys() ) :
                # Create minimal entry for CSV-only diseases
                merged_data[csv_disease] = {
                    'vaccination' : f"📋 **Vaccination Schedule:**\n{csv_info}",
                    'symptoms' : 'Information available from healthcare provider.',
                    'prevention' : 'Vaccination is the primary prevention method.',
                    'treatment' : 'Consult healthcare provider for treatment.',
                    'home_care' : 'Follow medical advice for home care.'
                }

        return merged_data

    def _find_matching_csv_disease ( self, json_disease: str ) -> Optional[str] :
        """Find matching disease name in CSV data"""
        json_disease_lower = json_disease.lower()

        # Map JSON diseases to CSV disease names
        disease_mapping = {
            'dengue' : None,  # Not in CSV
            'malaria' : None,  # Not in CSV
            'covid-19' : None,  # Not in CSV
            'typhoid' : 'typhoid',
            'tuberculosis' : 'tuberculosis',
            'chickenpox' : None,  # Not in CSV
            'measles' : 'measles',
            'polio' : 'polio'
        }

        if json_disease_lower in disease_mapping :
            return disease_mapping[json_disease_lower]

        # Try direct match
        for csv_disease in self.csv_vaccines.keys() :
            if csv_disease.lower() in json_disease_lower or json_disease_lower in csv_disease.lower() :
                return csv_disease

        return None

    # ✅ NEW METHOD: Setup disease aliases for multi-language support
    def _setup_disease_aliases ( self ) :
        """Setup multi-language aliases for disease matching"""
        self.disease_aliases = {
            'dengue' : [
                'dengue', 'डेंगू', 'டெங்கு', 'డెంగ్యూ', 'ಡೆಂಗ್ಯೂ', 'ഡെങ്കി',
                'ডেঙ্গু', 'ડેન્ગ્યુ', 'ਡੈਂਗੂ'
            ],
            'malaria' : [
                'malaria', 'मलेरिया', 'மலேரியா', 'మలేరియా', 'ಮಲೇರಿಯಾ', 'മലേറിയ',
                'ম্যালেরিয়া', 'મેલેરિયા', 'ਮਲੇਰੀਆ'
            ],
            'covid-19' : [
                'covid', 'covid-19', 'corona', 'coronavirus', 'कोरोना', 'कोविड',
                'கொரோனா', 'కరోనా', 'ಕೊರೊನಾ', 'കൊറോണ', 'করোনা', 'કોરોના', 'ਕੋਰੋਨਾ'
            ],
            'typhoid' : [
                'typhoid', 'टाइफाइड', 'டைபாய்டு', 'టైఫాయిడ్', 'ಟೈಫಾಯಿಡ್',
                'ടൈഫോയ്ഡ്', 'টাইফয়েড', 'ટાઈફોઈડ', 'ਟਾਈਫਾਈਡ'
            ],
            'tuberculosis' : [
                'tuberculosis', 'tb', 'टीबी', 'क्षय रोग', 'காச நோய்', 'క్షయవ్యాధి',
                'ಕ್ಷಯರೋಗ', 'ക്ഷയരോഗം', 'যক্ষ্মা', 'ટીબી', 'ਤਪਦਿਕ', 'ଯକ୍ଷ୍ମା'
            ],
            'chickenpox' : [
                'chickenpox', 'chicken pox', 'चिकनपॉक्स', 'சின்னம்மை', 'చికెన్‌పాక్స్',
                'ಚಿಕನ್‌పಾಕ್ಸ್', 'ചിക്കൻപോക്സ്', 'জলবসন্ত', 'ચિકનપોક્સ', 'ਚਿਕਨਪੌਕਸ'
            ],
            'measles' : [
                'measles', 'खसरा', 'தட்டம்மை', 'మీజిల్స్', 'ದಡಾರು', 'അഞ്ചിമ',
                'হাম', 'ઓરી', 'ਖਸਰਾ'
            ],
            'polio' : [
                'polio', 'पोलियो', 'போலியோ', 'పోలియో', 'ಪೋಲಿಯೋ', 'പോളിയോ',
                'পোলিও', 'પોલિયો', 'ਪੋਲੀਓ'
            ],
            'tetanus' : [
                'tetanus', 'टिटनेस', 'டிடனஸ்', 'టిటనస్', 'ಟಿಟನಸ್',
                'ধনুষ্টঙ্কার', 'ધનુર', 'ਤਾਨਾ'
            ],
            'hepatitis' : [
                'hepatitis', 'हेपेटाइटिस', 'ஹெபடைட்டிஸ்', 'హెపటైటిస్',
                'ಹೆಪಟೈಟಿಸ್', 'ഹെപ്പറ്റൈറ്റിസ്', 'হেপাটাইটিস'
            ]
        }
        logger.info( "✅ Disease aliases configured for multi-language support" )

    # ✅ NEW METHOD: Normalize disease name using aliases
    def _normalize_disease_name ( self, disease: str ) -> Optional[str] :
        """
        Normalize disease name using aliases
        Returns canonical disease name or None if not found
        """
        disease_lower = disease.lower().strip()

        # Direct match
        if disease_lower in self.data :
            return disease_lower

        # Check aliases
        for canonical_name, aliases in self.disease_aliases.items() :
            for alias in aliases :
                if alias.lower() == disease_lower :
                    logger.info( f"✅ Normalized '{disease}' → '{canonical_name}' (alias match)" )
                    return canonical_name

        # Try partial match
        for canonical_name in self.data.keys() :
            if canonical_name.lower() in disease_lower or disease_lower in canonical_name.lower() :
                logger.info( f"✅ Partial match '{disease}' → '{canonical_name}'" )
                return canonical_name

        return None

    # ✅ MODIFIED METHOD: Get disease information with alias support
    def get_disease_info ( self, disease: str, field: str = None, confidence: float = 1.0 ) -> Optional[str] :
        """
        Get information about a disease

        Args:
            disease: Disease name (e.g., 'dengue', 'डेंगू', 'malaria')
            field: Specific field to retrieve (e.g., 'symptoms', 'prevention')
            confidence: Model confidence (restricts info for low confidence)

        Returns:
            Requested information or None if not found
        """
        if not disease :
            return None

        # ⭐ ENHANCED: Normalize disease name using aliases
        normalized_disease = self._normalize_disease_name( disease )

        # Check if disease exists
        if not normalized_disease :
            logger.warning( f"Disease '{disease}' not found in KB" )
            logger.info( f"Available diseases: {list( self.data.keys() )}" )
            return None

        disease_data = self.data[normalized_disease]

        # SAFETY: For low confidence, only allow safe fields
        if confidence < 0.5 and field not in ["symptoms", "vaccination", "prevention"] :
            logger.warning( f"Low confidence ({confidence:.2f}) - blocking field '{field}'" )
            return None

        # Return specific field or all data
        if field :
            info = disease_data.get( field, "" )

            if not info :
                logger.warning( f"Field '{field}' not found for disease '{normalized_disease}'" )

            return info

        # Return all fields formatted
        return self._format_all_fields( disease_data )

    def _format_all_fields ( self, disease_data: Dict ) -> str :
        """Format all disease fields into readable text"""
        sections = []

        field_order = ['symptoms', 'prevention', 'vaccination', 'treatment', 'home_care']
        field_titles = {
            'symptoms' : '🩺 Symptoms',
            'prevention' : '🛡️ Prevention',
            'vaccination' : '💉 Vaccination',
            'treatment' : '💊 Treatment',
            'home_care' : '🏠 Home Care'
        }

        for field in field_order :
            if field in disease_data and disease_data[field] :
                title = field_titles.get( field, field.title() )
                sections.append( f"{title}\n{disease_data[field]}" )

        return "\n\n".join( sections )

    def get_all_diseases ( self ) -> List[str] :
        """Get list of all diseases in the knowledge base"""
        return list( self.data.keys() )

    def search_diseases ( self, query: str ) -> List[str] :
        """Search for diseases matching the query"""
        query = query.lower().strip()
        matches = []

        for disease in self.data.keys() :
            if query in disease.lower() :
                matches.append( disease )
            else :
                # Check aliases
                aliases = self.disease_aliases.get( disease, [] )
                if any( query in alias.lower() for alias in aliases ) :
                    matches.append( disease )

        return matches

    def has_disease ( self, disease: str ) -> bool :
        """Check if disease exists in KB (with alias support)"""
        normalized = self._normalize_disease_name( disease )
        return normalized is not None

    def get_available_fields ( self, disease: str ) -> List[str] :
        """Get available information fields for a disease"""
        normalized_disease = self._normalize_disease_name( disease )
        if not normalized_disease :
            return []
        return list( self.data[normalized_disease].keys() )

    def get_disease_info_multi ( self, disease: str, fields: List[str], confidence: float = 1.0 ) -> Optional[str] :
        """Get multiple fields for a disease"""
        if not disease or not fields :
            return None

        normalized_disease = self._normalize_disease_name( disease )

        if not normalized_disease :
            logger.warning( f"Disease '{disease}' not found in KB" )
            return None

        sections = []
        field_titles = {
            'symptoms' : '🩺 Symptoms',
            'prevention' : '🛡️ Prevention',
            'vaccination' : '💉 Vaccination',
            'treatment' : '💊 Treatment',
            'home_care' : '🏠 Home Care'
        }

        for field in fields :
            # Safety check for low confidence
            if confidence < 0.5 and field not in ["symptoms", "vaccination", "prevention"] :
                logger.warning( f"Low confidence ({confidence:.2f}) - skipping field '{field}'" )
                continue

            info = self.get_disease_info( normalized_disease, field, confidence )

            if info :
                title = field_titles.get( field, field.title() )
                sections.append( f"{title}\n{info}" )

        if not sections :
            return None

        return "\n\n".join( sections )

    def detect_requested_fields ( self, user_query: str ) -> List[str] :
        """Detect which KB fields the user is asking about"""
        query_lower = user_query.lower()
        requested_fields = []

        field_keywords = {
            'symptoms' : [
                'symptom', 'sign', 'feel', 'experience', 'indication',
                'लक्षण', 'அறிகுறி', 'లక్షణ', 'ಲಕ್ಷಣ', 'ലക്ഷണം'
            ],
            'prevention' : [
                'prevent', 'avoid', 'protect', 'stop', 'precaution',
                'रोकथाम', 'தடுப்பு', 'నివారణ', 'ತಡೆಗಟ್ಟುವಿಕೆ', 'പ്രതിരോധം', 'बचाव'
            ],
            'vaccination' : [
                'vaccine', 'vaccination', 'immunize', 'shot', 'dose',
                'टीका', 'தடுப்பூசி', 'టీకా', 'ಲಸಿಕೆ', 'വാക്സിൻ'
            ],
            'treatment' : [
                'treat', 'cure', 'medicine', 'therapy',
                'इलाज', 'उपचार', 'சிகிச்சை', 'చికిత్స', 'ಚಿಕಿತ್ಸೆ', 'ചികിത്സ'
            ],
            'home_care' : [
                'home care', 'home remedy', 'self care', 'at home',
                'घरेलू', 'வீட்டு பராமரிப்பு', 'ఇంటి సంరక్షణ'
            ]
        }

        for field, keywords in field_keywords.items() :
            if any( keyword in query_lower for keyword in keywords ) :
                requested_fields.append( field )

        if not requested_fields :
            requested_fields = ['symptoms']

        return requested_fields
