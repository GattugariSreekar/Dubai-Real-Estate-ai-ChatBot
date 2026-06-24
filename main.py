import logging
from database import execute_query
from gpt import SQLGenerator
from pinecone_db import PineconeDB
import pandas as pd
import os

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Define the Excel file to store query results
EXCEL_FILE = "query_results.xlsx"

# Initialize PineconeDB
pinecone_db = PineconeDB()

def save_to_excel(user_query, sql_query, final_result):
    """Save user query and result to an Excel file."""
    data = {
        "User Query": [user_query],
        "Sql Query": [sql_query],
        "Results": [final_result]
    }

    df = pd.DataFrame(data)

    if os.path.exists(EXCEL_FILE):
        existing_df = pd.read_excel(EXCEL_FILE)
        df = pd.concat([existing_df, df], ignore_index=True)

    df.to_excel(EXCEL_FILE, index=False)
    logger.info(f"Query saved to {EXCEL_FILE}")

def process_user_query(user_query):
    """Main processing pipeline using all GPT capabilities"""
    logger.info(f"Processing query: {user_query}")

    # Check PineconeDB for an exact match of the user query
    similar_query = pinecone_db.find_similar_query(user_query)

    if similar_query == user_query:
        sql_query = pinecone_db.get_sql_query(user_query)
        logger.info(f"Found exact match SQL query in PineconeDB for query: {user_query}")
        print("SQL query retrieved from vector database.")
    else:
        # Generate a new SQL query using GPT
        gpt_service = SQLGenerator()
        sql_query = gpt_service.generate_sql(user_query)
        logger.info(f"Generated new SQL Query: {sql_query}")
        print("New SQL query generated.")

        if not sql_query:
            logger.error("No valid SQL query generated")
            return "Could not generate a valid query."

    try:
        results = execute_query(sql_query)
        logger.info(f"Query Execution Results: {results}")

        if not results:
            return "No matching transactions found."

        gpt_service = SQLGenerator()
        formatted_response = gpt_service.format(
            df=results,
            query=sql_query,
            temperature=0.1
        )

        # Save the query and results to Excel
        save_to_excel(user_query, sql_query, formatted_response)

        # Store the successful query in PineconeDB only if it's new and executed without errors
        if similar_query != user_query:
            if pinecone_db.upsert_query(user_query, sql_query):
                print(f"Correct SQL query stored in PineconeDB for user query: '{user_query}'")
                print(f"Stored SQL Query: {sql_query}")

        return formatted_response

    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        return "An error occurred while processing your request."

def main():
    """Main entry point for interactive query processing"""
    print("Real Estate Query System (Type 'exit' to quit)")

    while True:
        try:
            user_input = input("\nEnter your query: ").strip()
            if user_input.lower() in ['exit', 'quit']:
                print("Exiting the system. Goodbye!")
                break

            response = process_user_query(user_input)
            print("\nResponse:")
            print(response)

        except KeyboardInterrupt:
            print("\nExiting...")
            break

if __name__ == "__main__":
    main()
