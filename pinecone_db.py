from pinecone import Pinecone, ServerlessSpec
import openai
import os
from dotenv import load_dotenv
import logging
import time

load_dotenv()

class PineconeDB:
    def __init__(self):
        self.api_key = os.getenv("PINECONE_API_KEY")
        self.index_name = "user-queries"
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.pc = None
        self.index = None
        self.initialize_pinecone()

        # Initialize OpenAI client
        self.client = openai.OpenAI(api_key=self.openai_api_key)

    def initialize_pinecone(self):
        """Initialize Pinecone with AWS free-tier compatible configuration"""
        try:
            self.pc = Pinecone(api_key=self.api_key)

            # Free-tier compatible configuration
            serverless_config = ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )

            # Clean up existing index if in wrong region
            if self.index_name in self.pc.list_indexes().names():
                index_info = self.pc.describe_index(self.index_name)
                if index_info.spec.serverless.cloud != "aws":
                    self.pc.delete_index(self.index_name)
                    time.sleep(10)  # Wait for deletion

            # Create new index if needed
            if self.index_name not in self.pc.list_indexes().names():
                self.pc.create_index(
                    name=self.index_name,
                    dimension=1536,
                    metric="cosine",
                    spec=serverless_config
                )
                self.wait_for_index_ready()

            self.index = self.pc.Index(self.index_name)

        except Exception as e:
            logging.error(f"Pinecone initialization failed: {e}")
            raise

    def wait_for_index_ready(self, check_interval=2):
        """Wait until index is fully initialized"""
        try:
            while True:
                status = self.pc.describe_index(self.index_name).status
                if status["ready"]:
                    break
                time.sleep(check_interval)
        except Exception as e:
            logging.error(f"Index status check failed: {e}")
            raise

    def find_similar_query(self, user_query):
        """
        Find a similar query in the Pinecone vector database.
        Returns the most similar query if found, otherwise None.
        """
        try:
            embedding = self._generate_vector(user_query)
            if not embedding:
                return None

            response = self.index.query(
                vector=embedding,
                top_k=1,
                include_metadata=True
            )

            if response.matches:
                return response.matches[0].id  # Return the ID of the most similar query
            return None

        except Exception as e:
            logging.error(f"Query failed: {e}")
            return None

    def upsert_query(self, user_query, sql_query):
        """Store query with its vector representation"""
        try:
            embedding = self._generate_vector(user_query)
            if not embedding:
                return False

            self.index.upsert(
                vectors=[{
                    "id": user_query,
                    "values": embedding,
                    "metadata": {"sql_query": sql_query}
                }]
            )
            logging.info(f"Stored query: {user_query}")
            return True

        except Exception as e:
            logging.error(f"Upsert failed: {e}")
            return False

    def get_sql_query(self, user_query):
        """Retrieve most similar SQL query"""
        try:
            embedding = self._generate_vector(user_query)
            if not embedding:
                return None

            response = self.index.query(
                vector=embedding,
                top_k=1,
                include_metadata=True
            )

            if response.matches:
                return response.matches[0].metadata["sql_query"]
            return None

        except Exception as e:
            logging.error(f"Query failed: {e}")
            return None


    def _generate_vector(self, text):
        """Generate text embedding using OpenAI (updated API)"""
        try:
            response = self.client.embeddings.create(
                input=[text],  # Input is a list as before
                model="text-embedding-ada-002"
            )
            embedding = response.data[0].embedding  # Exactly as you provided
            return embedding
        except Exception as e:
            logging.error(f"Embedding generation failed: {e}")
            return None
