import json
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import openai

# Load API key from environment variables
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

def convert_text_to_json(input_text):
    llm = ChatOpenAI(model_name="gpt-4", temperature=0.0)  # Ensure correct parameter names

    # Ensure input_text is a string
    if isinstance(input_text, dict):
        input_text = json.dumps(input_text, indent=2)  # Convert dictionary to JSON string

    # Define a robust system prompt
    system_message = {
        "role": "system",
        "content": (
            "You are an advanced assistant skilled at converting text data into structured JSON format. "
            "The input text may contain structured, semi-structured, or unstructured data. "
            "Analyze the input text and convert it into a well-structured JSON object. "
            "Return only valid JSON without additional explanations or comments. "
            "Ensure the JSON output is a dictionary with a key named 'transactions' that contains the list of records."
        )
    }
    human_message = {"role": "user", "content": input_text}

    print("Processing the text to generate JSON...")
    response = llm.invoke([system_message, human_message])

    try:
        json_data = json.loads(response.content)  # Validate JSON structure

        # Ensure JSON is wrapped in a dictionary
        if isinstance(json_data, list):
            json_data = {"transactions": json_data}

        print("Successfully converted text to JSON.")
        return json_data
    except json.JSONDecodeError:
        print("Error: The output from the LLM is not valid JSON.")
        print("Here is the output received from the LLM:\n")
        print(response.content)
        return None
