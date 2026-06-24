import spacy
import openai
import numpy as np
import os
import pickle
from flair.data import Sentence
from flair.models import SequenceTagger
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import process, fuzz
from dotenv import load_dotenv
from openai import OpenAI
import logging
from concurrent.futures import ThreadPoolExecutor

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

# Load NLP models
nlp = spacy.load("en_core_web_lg")
tagger = SequenceTagger.load("flair/ner-english-ontonotes")

class LocationUtils:
    @staticmethod
    def extract_location(query):
        """Extract locations using Flair NER and Spacy noun chunks, preserving original casing."""
        # Process with original casing for Flair
        sentence = Sentence(query)
        tagger.predict(sentence)
        ner_locations = {entity.text for entity in sentence.get_spans("ner") if entity.tag in ["GPE", "LOC"]}

        # Use Spacy with original query for noun chunks
        doc = nlp(query)
        chunk_locations = set()
        for chunk in doc.noun_chunks:
            tokens = [tok for tok in chunk if tok.pos_ in ["PROPN", "NOUN"]]

            if any(tok.ent_type_ in ('GPE', 'LOC') or tok.pos_ == "PROPN" for tok in tokens):
                chunk_locations.add(chunk.text)

        # Merge and filter locations
        all_locations = ner_locations.union(chunk_locations)
        all_locations = sorted(all_locations, key=lambda x: len(x.split()), reverse=True)
        filtered_locations = [
            loc for loc in all_locations
            if not any(loc in bigger_loc and loc != bigger_loc for bigger_loc in all_locations)
            and loc.upper() != "ROI"
        ]

        return filtered_locations

    @staticmethod
    def fuzzy_match_location(query, location_list):
        """Case-insensitive fuzzy matching with normalized query and location list."""
        if not location_list:
            return None, 0.0

        # Normalize to lowercase for matching
        query_normalized = query.lower()
        location_list_normalized = [loc.lower() for loc in location_list]

        # Filter locations based on initial characters
        filtered_indices = [i for i, loc in enumerate(location_list_normalized) if loc.startswith(query_normalized[0])]
        filtered_list = [location_list[i] for i in filtered_indices]

        if not filtered_list:
            filtered_list = location_list  # Fallback to full list

        # Find best match using RapidFuzz on normalized versions
        match = process.extractOne(query_normalized, [loc.lower() for loc in filtered_list], scorer=fuzz.ratio)
        if match:
            best_match_normalized = match[0]
            best_match_index = [loc.lower() for loc in filtered_list].index(best_match_normalized)
            best_match_original = filtered_list[best_match_index]
            return best_match_original, match[1]
        return None, 0.0

    @staticmethod
    def validate_location(raw_location, location_embeddings, embedding_cache, client, user_query):
        """Validate location and ensure it exists in the original query context."""
        # First, check if raw_location is in the query via fuzzy match
        query_score = fuzz.partial_ratio(raw_location.lower(), user_query.lower())
        if query_score < 70:
            return "No location found", None, 0.0  # Skip if not in query

        # Rest of the validation logic remains similar
        if raw_location in location_embeddings:
            emb_data = location_embeddings[raw_location]
            query_embedding = emb_data['embedding'] if isinstance(emb_data, dict) else emb_data
            embedding_cache[raw_location] = query_embedding
        elif raw_location in embedding_cache:
            query_embedding = embedding_cache[raw_location]
        else:
            try:
                response = client.embeddings.create(
                    input=[raw_location],
                    model="text-embedding-ada-002"
                )
                query_embedding = np.array(response.data[0].embedding)
                embedding_cache[raw_location] = query_embedding
            except Exception as e:
                logging.error(f"Error generating embedding: {e}")
                return None, None, 0.0

        location_embeddings_array = np.array([
            emb['embedding'] if isinstance(emb, dict) else emb
            for emb in location_embeddings.values()
        ] )
        location_names = list(location_embeddings.keys())

        similarities = cosine_similarity([query_embedding], location_embeddings_array)[0]
        max_index = np.argmax(similarities)
        max_similarity = similarities[max_index]

        if max_similarity > 0.75:
            best_match = location_names[max_index]
            best_level = list(location_embeddings.values())[max_index].get("level", None)
            return best_match, best_level, max_similarity
        return "No location found", None, 0.0

class LocationProcessor:
    def __init__(self):
        self.client = OpenAI(api_key=openai.api_key)
        self.location_embeddings = self.load_embeddings()
        self.embedding_cache = {}

    def load_embeddings(self):
        """Load precomputed embeddings from file."""
        try:
            with open("location_embeddings.pkl", "rb") as f:
                return pickle.load(f)
        except FileNotFoundError:
            logging.error("Embeddings file not found.")
            return {}

    def process_location(self, user_query):
        """Process query and return validated locations or fallback to extracted."""
        extracted_locations = LocationUtils.extract_location(user_query)
        validated_results = []
        processed_locations = set()

        unique_locations = list(set(extracted_locations))

        for loc in unique_locations:
            fuzzy_match, score = LocationUtils.fuzzy_match_location(
                loc, list(self.location_embeddings.keys())
            )
            final_loc = fuzzy_match if (fuzzy_match and score > 70) else loc

            validated_loc, location_level, confidence = LocationUtils.validate_location(
                final_loc, self.location_embeddings, self.embedding_cache, self.client, user_query
            )

            if (
                validated_loc
                and validated_loc != "No location found"
                and location_level
                and validated_loc not in processed_locations
            ):
                validated_results.append((validated_loc, location_level))
                processed_locations.add(validated_loc)

        # Return validated results or fallback to extracted locations
        if validated_results:
            return validated_results
        else:
            return [(loc, None) for loc in unique_locations]

# Main Execution
if __name__ == "__main__":
    location_processor = LocationProcessor()

    test_queries = [
        ""
    ]

    with ThreadPoolExecutor() as executor:
        results = list(executor.map(location_processor.process_location, test_queries))

    for query, result in zip(test_queries, results):
        print(f"Query: {query}\nExtracted Locations: {result}\n{'-'*50}")