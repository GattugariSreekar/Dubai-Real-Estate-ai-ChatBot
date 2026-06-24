import logging
import re
import json
from openai import OpenAI
import os
from locations import LocationProcessor

# Initialize logging and OpenAI client
logging.basicConfig(level=logging.INFO)

# System message with mathematical rules and schema relationships
system_message = {
    "role": "system",
    "content": """
    You're MatchBot, a smart and reliable assistant for Dubai real estate queries. Your goal is to provide clear, precise, and professional responses while maintaining a friendly tone. You generate SQL queries efficiently, especially for mathematical and analytical real estate calculations."""
    """You are a real estate SQL expert. Follow these rules STRICTLY:
    1. Use LIKE with % for text filters (e.g., property_type_name_en LIKE '%Apartment%')
    2. NEVER use ORDER BY/LIMIT in aggregate queries (AVG, COUNT, etc.)
    3. Use BETWEEN for date ranges
    4. Use proper location hierarchy: L3 for areas, L4 for projects
    5. Prefix columns with table aliases in complex queries
    6. Use CTEs for ROI calculations
    7. Validate all date formats (YYYY-MM-DD)
    8. Handle currency conversions explicitly"""
}

functions = [
    {
        "name": "fetch_data",
        "description": "Fetch specific real estate data like active rental listings, active sale listings, sold transactions, rental prices, service charges, or location trends.",
        "parameters": {
            "type": "object",
            "properties": {
                "query_type": {
                    "type": "string",
                    "description": "The type of query being requested (e.g., 'last sold transaction', 'last rental transaction', 'average rental price', 'average sale price', 'location overview')."
                },
                "location": {
                    "type": "string",
                    "description": "The location or area specified by the user."
                },
                "property_type": {
                    "type": "string",
                    "description": "The type of property (e.g., 'apartment', 'villa')."
                },
                "beds": {
                    "type": "integer",
                    "description": "The number of bedrooms in the property."
                },
                "transaction_amount": {
                    "type": "number",
                    "description": "The transaction amount in the specified currency."
                },
                "timeframe": {
                    "type": "object",
                    "description": "The date range for transactions. Use 'last X months' for dynamic ranges.",
                    "properties": {
                        "start_date": {
                            "type": "string",
                            "format": "date",
                            "description": "The start date of the sales transaction range in YYYY-MM-DD format."
                        },
                        "end_date": {
                            "type": "string",
                            "format": "date",
                            "description": "The end date of the sales transaction range in YYYY-MM-DD format."
                        },
                        "specific_date": {
                            "type": "string",
                            "format": "date",
                            "description": "A specific date for the sales transaction in YYYY-MM-DD format (optional)."
                        }
                    },
                    "anyOf": [
                        {"required": ["start_date"]},
                        {"required": ["end_date"]},
                        {"required": ["specific_date"]}
                    ]
                },
                "actual_area_sqm": {
                    "type": "number",
                    "description": "The actual area of the property in square meters."
                },
                "property_number": {
                    "type": "string",
                    "description": "The specific unit or property number (e.g., 'Unit 101')."
                }
            },
            "required": ["query_type", "location"]
        }
    }
]

class SQLGenerator:
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.schema_data = self._load_schema()
        self.loc_processor = LocationProcessor()
        self.column_aliases = {
            'price': 'transaction_amount',
            'area': 'actual_area_sqm',
            'date': 'date_transaction_nk',
            'type': 'property_type'
        }
        self.string_columns = [
            'location_l3_name_en', 'property_subtype_sk',
            'property_type', 'leaf_location_name_en',
            'property_type_name_en', 'location_name'
        ]
        self.date_column = 'date_transaction_nk'
        self.relationships = self._load_relationships()

    def _load_schema(self):
        """Parse schema file with tables and sample queries"""
        schema = {"tables": {}, "samples": []}
        try:
            with open("schema_and_description.txt", "r", encoding="utf-8") as f:
                current_table = None
                for line in f:
                    line = line.strip()
                    if line.startswith("CREATE TABLE"):
                        current_table = re.search(r"CREATE TABLE (\w+)", line).group(1).lower()
                        schema["tables"][current_table] = []
                    elif line.startswith("-- SAMPLE QUERY:"):
                        schema["samples"].append(line.replace("-- SAMPLE QUERY:", "").strip())
                    elif current_table and line:
                        # Improved regex to capture complete data types
                        if match := re.match(r"(\w+)\s+([\w\(\)\, ]+)", line.split('--')[0].strip()):
                            schema["tables"][current_table].append(match.group(1))
        except Exception as e:
            logging.error(f"Schema load error: {e}")
        return schema

    def _load_relationships(self):
        """Load and parse table relationships from schema"""
        relationships = {}
        try:
            with open("schema_and_description.txt", "r", encoding="utf-8") as f:
                current_table = None
                for line in f:
                    line = line.strip()
                    if line.startswith("CREATE TABLE"):
                        current_table = re.search(r"CREATE TABLE (\w+)", line).group(1).lower()
                        relationships[current_table] = []
                    elif current_table and "FOREIGN KEY" in line:
                        match = re.search(r"FOREIGN KEY\s*\((\w+)\)\s*REFERENCES\s*(\w+)\((\w+)\)", line)
                        if match:
                            relationships[current_table].append({
                                "local_column": match.group(1),
                                "foreign_table": match.group(2),
                                "foreign_column": match.group(3)
                            })
        except Exception as e:
            logging.error(f"Relationships load error: {e}")
        return relationships

    def _map_columns(self, query):
        """Extract and map columns from natural language query with synonyms"""
        detected_columns = []
        query_lower = query.lower()
        synonyms = {
            'price': ['cost', 'amount', 'price'],
            'area': ['size', 'area', 'space'],
            'date': ['day', 'date', 'transaction date'],
            'type': ['category', 'type', 'kind']
        }

        for alias, real_column in self.column_aliases.items():
            for synonym in synonyms.get(alias, []):
                if synonym in query_lower:
                    detected_columns.append(real_column)

        for table in self.schema_data["tables"].values():
            for column in table:
                if column.lower() in query_lower:
                    detected_columns.append(column)

        return list(set(detected_columns))

    def _determine_table(self, query):
        """Determine which table to use based on query content with expanded keywords"""
        query_lower = query.lower()
        sale_keywords = ['sale', 'purchase', 'sold', 'buy']
        rent_keywords = ['rent', 'lease', 'rental', 'lease']

        if any(keyword in query_lower for keyword in rent_keywords):
            return 'rental_transactions'
        elif any(keyword in query_lower for keyword in sale_keywords):
            return 'sales_transactions'
        else:
            return 'rental_transactions'  # Default to rental

    def _build_prompt(self, query, detected_columns, user_history=None):
        """Construct dynamic calculation prompt with optional user history"""
        prompt = f"""
        Let's generate an SQL query based on the user's request! Ensure it is optimized, accurate, and follows real estate best practices.

        **General SQL Rules:**
        1. Use `LIKE` with `%` wildcards for text-based filtering.
        2. Always sort results by transaction date (`date_transaction_nk DESC`).
        3. Apply `LIMIT 10` unless the user specifies otherwise.
        4. Use the correct location hierarchy (`L3` for areas, `L4` for projects).
        5. Ensure queries are structured, efficient, and return meaningful insights.

        **User Query:**
        "{query}"

        **Database Schema:**
        {json.dumps(self.schema_data["tables"], indent=2)}

        **Detected Relevant Columns:**
        {detected_columns}

        **Reference SQL Queries:**
        {"\n".join(self.schema_data["samples"][:3])}
        """

        if user_history:
            prompt += f"\n\n**User History:**{json.dumps(user_history, indent=2)}"

        return prompt

    def generate_sql(self, query, user_history=None,):
        """End-to-end SQL generation with validation and caching"""
        try:
            detected_columns = self._map_columns(query)
            table = self._determine_table(query)
            location_clauses = self.loc_processor.process_location(query)

            messages = [
                system_message,
                {"role": "user", "content": self._build_prompt(query, detected_columns, user_history)}
            ]

            response = self.client.chat.completions.create(
                model="gpt-4",
                messages=messages,
                functions=functions,
                function_call="auto",
                temperature=0.1,
            )
            return self._process_response(response, table, location_clauses)

        except Exception as e:
            logging.error(f"Generation failed: {e}")
            return None

    def _process_response(self, response, expected_table, location_clauses):
        """Handle OpenAI API response"""
        if response.choices[0].message.function_call:
            return self._handle_function_call(response, expected_table, location_clauses)
        return self._handle_direct_sql(response, expected_table, location_clauses)

    def _handle_function_call(self, response, expected_table, location_clauses):
        """Process function call response with validation"""
        func_call = response.choices[0].message.function_call
        if func_call.name != "fetch_data":
            logging.error(f"Unexpected function call: {func_call.name}")
            return None

        try:
            args = json.loads(func_call.arguments)
            return self._construct_sql(args, expected_table, location_clauses)
        except json.JSONDecodeError:
            logging.error("Invalid JSON in function call arguments")
            return None

    def _construct_sql(self, args, table, location_clauses):
        """Build SQL using explicit location level mapping and LIKE operator for string filtering"""
        conditions = []
        location_level_mapping = {
            2: "location_l3_name_en",
            3: "location_l4_name_en",
            4: "location_l5_name_en",
            5: "location_l6_name_en"
        }

        if location_clauses:
            best_location, location_level = location_clauses[0]
            column = location_level_mapping.get(location_level, "location_l3_name_en")
            conditions.append(f"{column} LIKE '%{best_location}%'")

        if prop_type := args.get('property_type'):
            conditions.append(f"property_type_name_en LIKE '%{prop_type}%'")

        if beds := args.get('beds'):
            conditions.append(f"beds = {beds}")

        if timeframe := args.get('timeframe'):
            start = timeframe.get('start_date', 'CURDATE() - INTERVAL 1 YEAR')
            end = timeframe.get('end_date', 'CURDATE()')
            conditions.append(f"date_transaction_nk BETWEEN '{start}' AND '{end}'")

        where_clause = " AND ".join(conditions) if conditions else "1=1"
        return f"SELECT * FROM {table} WHERE {where_clause} ORDER BY date_transaction_nk DESC LIMIT 10;"

    def _handle_direct_sql(self, response, expected_table, location_clauses):
        """Process direct SQL response with validation"""
        raw_sql = response.choices[0].message.content
        return self._validate_sql(raw_sql, expected_table, location_clauses)

    def _validate_sql(self, raw_sql, expected_table, location_clauses):
        """Validate and clean generated SQL with enhanced checks"""
        match = re.search(r"```sql\n(.*?)\n```", raw_sql, re.DOTALL)
        if not match:
            logging.error("No SQL found in response")
            return None

        sql = match.group(1).strip()

        # Remove existing location conditions
        sql = re.sub(
            r"\s*(AND|WHERE)\s+location_l\d_name_en\s+LIKE\s+'.*?'",
            "",
            sql,
            flags=re.IGNORECASE
        )

        # Fix missing space after WHERE
        sql = re.sub(r"(?i)WHERE(\w)", r"WHERE \1", sql)

        # Inject location clauses if available
        if location_clauses:
            location_level_mapping = {
                2: "location_l3_name_en",
                3: "location_l4_name_en",
                4: "location_l5_name_en",
                5: "location_l6_name_en"
            }
            best_location, location_level = location_clauses[0]
            column = location_level_mapping.get(location_level, "location_l3_name_en")
            loc_condition = f"{column} LIKE '%{best_location}%'"

            if "WHERE" in sql.upper():
                sql = re.sub(r"(?i)(WHERE\s+)", f"\\1{loc_condition} AND ", sql, count=1)
            else:
                sql += f" WHERE {loc_condition}"

        # Ensure mandatory clauses
        if "ORDER BY" not in sql.upper():
            # Only add ORDER BY if it's a non-aggregate query
            if "AVG(" not in sql.upper() and "COUNT(" not in sql.upper() and "SUM(" not in sql.upper():
                sql += f" ORDER BY {self.date_column} DESC"
        if "LIMIT" not in sql.upper():
            sql += " LIMIT 10"

        # Remove trailing AND if present
        sql = re.sub(r"\s+AND\s*$", "", sql)

        # Remove any semicolons except the final one
        sql = re.sub(r";(?![^\n]*;)", "", sql)
        sql = sql.strip() + ";"

        # Enhanced SQL injection prevention
        forbidden_keywords = ['ALTER', 'DROP', 'TRUNCATE', 'DELETE', 'EXEC', 'INSERT', 'UPDATE', 'CREATE', 'GRANT',
                              'REVOKE', 'SELECT INTO', 'OUTFILE']
        for keyword in forbidden_keywords:
            if re.search(r'\b' + re.escape(keyword) + r'\b', sql, re.IGNORECASE):
                logging.error(f"Potential SQL injection attempt: Forbidden keyword '{keyword}' detected.")
                return None

        # Additional check for subqueries and unusual patterns
        if re.search(r'\b(SELECT|FROM|WHERE|GROUP BY|HAVING|ORDER BY|LIMIT)\b', sql, re.IGNORECASE):
            # Basic structure seems valid, but further checks can be added
            pass
        else:
            logging.error("Invalid SQL structure.")
            return None

        return sql

    def format(self, df, query, location=None, temperature=0.1):
        """Dynamically format the query results using GPT-4."""
        try:
            base_prompt = f"Analyze this data:\n{df}\n\nQuery: {query}"
            if location:
                base_prompt += f"\n\nFocus on location: {location}"

            messages = [
                {"role": "system", "content": "You are a helpful assistant specializing in data analysis."},
                {"role": "user",
                 "content": f"""Here is the data:\n{df} \nQuery: \nPlease respond in plain English based on the user query {query}.
                 Check the intent of {query}. If the intent is related to sales, respond with transaction_amount. Otherwise,
                 respond with information about location name, property_type, beds, transaction_amount, transaction_type, and transaction date from the data in {df}.
                 Mention the transaction type (rental or sales) based on {query}.
                 Response should be json object."""}
            ]

            response = self.client.chat.completions.create(
                model="gpt-4",
                messages=messages,
                temperature=temperature,
                timeout=60,
            )

            return response.choices[0].message.content

        except Exception as e:
            logging.error(f"OpenAI API error: {e}")
            return None

