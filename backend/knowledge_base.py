import json
import logging
from typing import Optional, List, Dict

logger = logging.getLogger( __name__ )


class HealthKnowledgeBase :
    """Knowledge Base for health information loaded from JSON"""

    def __init__ ( self, kb_path: str ) :
        self.kb_path = kb_path
        self.data = self._load_kb()
        logger.info( f"✅ Knowledge Base loaded: {len( self.data )} diseases" )
        logger.info( f"   Available diseases: {', '.join( self.data.keys() )}" )

    def _load_kb ( self ) -> Dict :
        """Load knowledge base from JSON file"""
        try :
            with open( self.kb_path, 'r', encoding='utf-8' ) as f :
                data = json.load( f )

            # Validate structure
            if not isinstance( data, dict ) :
                raise ValueError( "KB must be a dictionary" )

            # Log available fields for first disease
            if data :
                first_disease = list( data.keys() )[0]
                fields = list( data[first_disease].keys() )
                logger.info( f"   Available fields: {', '.join( fields )}" )

            return data

        except FileNotFoundError :
            logger.error( f"❌ KB file not found: {self.kb_path}" )
            return {}
        except json.JSONDecodeError as e :
            logger.error( f"❌ Invalid JSON in KB file: {e}" )
            return {}
        except Exception as e :
            logger.error( f"❌ Failed to load KB: {e}" )
            return {}

    def get_disease_info ( self, disease: str, field: str = None ) -> Optional[str] :
        """
        Get information about a disease

        Args:
            disease: Disease name (e.g., 'dengue', 'malaria')
            field: Specific field to retrieve (e.g., 'symptoms', 'prevention')
                  If None, returns all info

        Returns:
            Requested information or None if not found
        """
        if not disease :
            return None

        # Normalize disease name
        disease = disease.lower().strip()

        # Check if disease exists
        if disease not in self.data :
            logger.warning( f"Disease '{disease}' not found in KB" )
            return None

        disease_data = self.data[disease]

        # Return specific field or all data
        if field :
            info = disease_data.get( field )
            if info is None :
                logger.warning( f"Field '{field}' not found for disease '{disease}'" )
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
        """
        Search for diseases matching the query

        Args:
            query: Search term

        Returns:
            List of matching disease names
        """
        query = query.lower().strip()
        matches = []

        for disease in self.data.keys() :
            if query in disease :
                matches.append( disease )

        return matches

    def has_disease ( self, disease: str ) -> bool :
        """Check if disease exists in KB"""
        return disease.lower().strip() in self.data

    def get_available_fields ( self, disease: str ) -> List[str] :
        """Get available information fields for a disease"""
        disease = disease.lower().strip()
        if disease not in self.data :
            return []
        return list( self.data[disease].keys() )