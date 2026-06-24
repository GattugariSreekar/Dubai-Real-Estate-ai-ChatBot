import logging
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
import mysql.connector

load_dotenv()
DATABASE_URI = os.getenv("DATABASE_URI")

if not DATABASE_URI:
    raise ValueError("DATABASE_URI environment variable is missing.")

engine = create_engine(DATABASE_URI, pool_size=5, max_overflow=10, pool_timeout=30)

db_config = {
    "host": os.getenv("DB_HOST"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "database": os.getenv("DB_NAME"),
    "pool_name": "mypool",
    "pool_size": 5
}

connection_pool = mysql.connector.pooling.MySQLConnectionPool(**db_config)

def run_query(query):
    if not query or not query.strip():
        logging.error("Empty query provided for execution.")
        return None

    conn = None
    cursor = None

    try:
        conn = connection_pool.get_connection()
        cursor = conn.cursor()
        logging.info(f"Executing query: {query}")

        cursor.execute(query)
        result = cursor.fetchall()
        return result

    except mysql.connector.Error as e:
        logging.error(f"Database error: {e}")
        return None

    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()
        logging.info("Database connection closed.")

def execute_query(query):
    return run_query(query)