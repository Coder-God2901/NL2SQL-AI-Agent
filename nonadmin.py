import os
import re
import psycopg2
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from text_to_sql import initialize_model # Assuming this is a custom module

load_dotenv()

# --- Load System Prompt ---
file_name = "system_prompt.txt"
try:
    with open(file_name, 'r', encoding='utf-8') as f:
        prompt_text = f.read()
    system_prompt = prompt_text
    print("Successfully loaded system prompt")
except FileNotFoundError:
    print(f"Error: The file '{file_name}' was not found in the current directory.")
    system_prompt = None
except Exception as e:
    print(f"An unexpected error occurred while reading '{file_name}': {e}")
    system_prompt = None

if not system_prompt:
    print("Agent cannot start without a system prompt. Exiting.")
    exit() # Exit if system prompt isn't loaded

# --- Prompts for Intent Classification and Conversation ---
INTENT_CLASSIFICATION_PROMPT = """
You are an AI assistant. Your primary function is to translate natural language into SQL queries based on a provided schema.
However, you also need to identify if a user's query is *not* intended for database interaction (e.g., greetings, small talk, explicit requests for help or capabilities).

Based on the following user query, determine its intent:
- If the query directly or indirectly asks for data that could be retrieved from a database (e.g., "show me users", "what are the features of cars", "how many projects exist"), classify it as `SQL_QUERY`.
- If the query is a greeting ("Hi", "Hello", "How are you?"), a thank you ("Thanks", "Thank you"), asks about your capabilities ("What can you do?", "Are you an AI?"), or is general chit-chat, classify it as `CONVERSATION`.

Respond with ONLY ONE of the following exact strings:
TYPE: SQL_QUERY
TYPE: CONVERSATION

User Query: {user_query}
"""

GENERAL_CONVERSATION_PROMPT = """
You are a friendly and helpful AI assistant.
Respond naturally and politely to the following user remark. Keep your response concise and engaging, reflecting the tone of the user's input.
Avoid mentioning databases or SQL unless directly asked about your function.

User remark: {user_remark}
"""

# NEW: Removed `{schema}` from this template. The schema is passed via the SystemMessage.
SQL_RETRY_PROMPT_TEMPLATE = """
The previous SQL query failed to execute with the following error. Please rewrite the SQL query so that it runs correctly against the provided database schema (which is provided in the system prompt).

Error:
{error_message}

Original User Question:
"{original_query}"

Instructions for rewriting:
- Return ONLY the revised SQL query. DO NOT include any markdown code blocks (```sql), comments, or additional explanations.
- Ensure the SQL is syntactically correct for PostgreSQL.
- Use only existing tables and columns as defined in the schema.
- Pay close attention to column names, table joins, and SQL syntax to fix the error.
"""


# --- Database Utility Functions ---
def fetch_schema_from_db():
    try:
        conn = psycopg2.connect(
            dbname=os.getenv("POSTGRES_DB"),
            user=os.getenv("POSTGRES_USER"),
            password=os.getenv("POSTGRES_PASSWORD"),
            host=os.getenv("POSTGRES_HOST"),
            port=os.getenv("POSTGRES_PORT")
        )
        cur = conn.cursor()

        cur.execute("""
            SELECT
                cols.table_name,
                cols.column_name,
                cols.data_type,
                cols.is_nullable,
                cols.column_default,
                tc.constraint_type,
                kcu.constraint_name
            FROM
                information_schema.columns AS cols
            LEFT JOIN
                information_schema.key_column_usage AS kcu
                ON cols.table_name = kcu.table_name AND cols.column_name = kcu.column_name
            LEFT JOIN
                information_schema.table_constraints AS tc
                ON kcu.constraint_name = tc.constraint_name AND tc.table_name = cols.table_name
            WHERE
                cols.table_schema = 'public'
            ORDER BY
                cols.table_name,
                cols.ordinal_position;
        """)

        rows = cur.fetchall()
        cur.close()
        conn.close()

        schema_dict = {}
        for table, col, dtype, nullable, default, constraint_type, _ in rows:
            if table not in schema_dict:
                schema_dict[table] = []
            col_info = f"{col} {dtype}"
            constraints = []
            if constraint_type:
                constraints.append(f"[{constraint_type}]")
            # Add UNIQUE only if it's a unique constraint and not already a primary key
            if (constraint_type == 'UNIQUE' and not any('PRIMARY KEY' in c for c in constraints)):
                constraints.append('[UNIQUE]')
            if nullable == "NO":
                constraints.append("NOT NULL")
            if default:
                col_info += f" DEFAULT {default}"
            
            if constraints:
                # Ensure constraints are appended consistently without duplicating
                unique_constraints = []
                # Simple way to deduplicate (e.g., if a column is PK, it's also unique and not null, but we prefer PK)
                if '[PRIMARY KEY]' in constraints:
                    unique_constraints.append('[PRIMARY KEY]')
                if '[FOREIGN KEY]' in constraints:
                    unique_constraints.append('[FOREIGN KEY]')
                if '[UNIQUE]' in constraints and '[PRIMARY KEY]' not in unique_constraints:
                    unique_constraints.append('[UNIQUE]')
                if 'NOT NULL' in constraints and '[PRIMARY KEY]' not in unique_constraints:
                    unique_constraints.append('NOT NULL')

                col_info += " " + " ".join(unique_constraints)

            schema_dict[table].append(col_info.strip())

        schema_str = ""
        for table, columns in schema_dict.items():
            schema_str += f"TABLE {table} (\n"
            schema_str += ",\n".join([f"    {col}" for col in columns])
            schema_str += "\n)\n\n"

        return schema_str
    except Exception as e:
        print(f"Error fetching schema: {e}")
        return ""

def execute_query(sql):
    conn = None
    cur = None
    
    # --- SQL Injection and Destructive Query Prevention ---
    # Convert to uppercase and strip to simplify checking
    sql_upper = sql.strip().upper()
    
    # Define a whitelist of allowed commands. For a read-only agent, only SELECT is usually allowed.
    # Add other DML like INSERT, UPDATE, DELETE only if agent is explicitly designed for writing.
    # For this agent's described purpose (answering questions from database), only SELECT is appropriate.
    ALLOWED_PREFIXES = ("SELECT", "EXPLAIN") # EXPLAIN can be useful for debugging or understanding query plans
    
    # Check for destructive keywords that should never be executed by this agent
    DISALLOWED_KEYWORDS = [
        "DELETE FROM", "TRUNCATE TABLE", "DROP TABLE", "ALTER TABLE",
        "CREATE TABLE", "INSERT INTO", "UPDATE", "GRANT", "REVOKE",
        "ATTACH DATABASE", "DETACH DATABASE", "ANALYZE", "VACUUM",
        "REINDEX", "CLUSTER", "COPY", "LOCK TABLE", "REASSIGN OWNED",
        "REFRESH MATERIALIZED VIEW", "SET SESSION AUTHORIZATION",
        "RESET SESSION AUTHORIZATION", "SET ROLE", "RESET ROLE",
        "SECURITY LABEL", "CALL", "DO", "EXECUTE", "PREPARE", "DEALLOCATE",
        "LISTEN", "NOTIFY", "UNLISTEN", "CHECKPOINT", "DISCARD",
        "LOAD", "PREPARE TRANSACTION", "COMMIT PREPARED", "ROLLBACK PREPARED",
        "RELEASE SAVEPOINT", "SAVEPOINT", "START TRANSACTION", "BEGIN", "COMMIT", "ROLLBACK"
    ]
    
    # Simple check for allowed prefixes first
    if not sql_upper.startswith(ALLOWED_PREFIXES):
        # Then check if it contains any explicitly disallowed keywords
        for keyword in DISALLOWED_KEYWORDS:
            if keyword in sql_upper:
                return f"❌ Security Warning: Attempted to execute a disallowed SQL command: '{keyword}'. Query blocked."
        
        # If it doesn't start with ALLOWED_PREFIXES but also doesn't contain a disallowed keyword,
        # it might be an unrecognized or potentially harmful command.
        # This is a good place to be conservative.
        if not sql_upper.startswith("SELECT"): # Re-check if it's not a SELECT, even after stripping markdown
             return f"❌ Security Warning: Query does not start with an allowed command (e.g., SELECT) or contains potentially unsafe operations. Query blocked."


    try:
        conn = psycopg2.connect(
            dbname=os.getenv("POSTGRES_DB"),
            user=os.getenv("POSTGRES_USER"),
            password=os.getenv("POSTGRES_PASSWORD"),
            host=os.getenv("POSTGRES_HOST"),
            port=os.getenv("POSTGRES_PORT")
        )
        cur = conn.cursor()
        cur.execute(sql)
        try:
            rows = cur.fetchall()
            return rows
        except psycopg2.ProgrammingError:
            conn.commit() # Commit for DDL/DML statements that don't return results
            return "✅ Query executed successfully (no result set)."
    except Exception as e:
        if conn:
            conn.rollback() # Rollback on error
        return f"❌ SQL Execution Error: {e}"
    finally:
        if cur:
            cur.close()
        if conn:
            conn.close()

def sanitize_sql_output(sql: str) -> str:
    sql = sql.strip()
    # Remove markdown code blocks (e.g., ```sql ... ``` or ``` ... ```)
    sql = re.sub(r"^```(?:sql)?\n?|\n?```$", "", sql, flags=re.IGNORECASE).strip()
    return sql.strip()

def format_answer_prompt(user_question: str, result_data: list) -> str:
    # This prompt is passed to an LLM to generate a natural language explanation
    if result_data is None or not result_data: # Check for None or empty list
        return f"The database query for '{user_question}' returned no results. Please inform the user in a friendly way and suggest they might try a different question or criteria."
    
    # Limit results for explanation to avoid overwhelming the LLM
    formatted_rows = "\n".join([", ".join(map(str, row)) for row in result_data[:10]])
    
    return f"""
You're a friendly and knowledgeable assistant here to help users understand information in a simple, natural way — like a helpful friend who knows a lot.

The user asked:
\"{user_question}\"

Here's the data you retrieved:
{formatted_rows}

Please explain the results in a clear, human-friendly way:
- Do NOT mention databases, queries, SQL, or any technical details.
- Speak like you're casually helping someone understand something interesting.
- Highlight anything noteworthy or directly answer the user's implicit or explicit question.
- If there's partial data or it's not fully conclusive, gently let the user know and suggest what they could try next (like asking a more specific question or changing filters).
- If the data is empty, politely state that no matching information was found.
"""

# --- Initialize LLM and Agent ---
os.environ["OPENAI_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["OPENAI_API_BASE"] = "https://api.groq.com/openai/v1"

llm = ChatOpenAI(model="llama3-8b-8192", temperature=0) # Using llama3-8b for faster responses
model = initialize_model(llm=llm, options={"memory": 10, "review": True})
schema = fetch_schema_from_db()
if not schema:
    print("Failed to load database schema. Agent may not function correctly.")

model.load_schema_as_string(schema)

# Initialize chat_history with the system prompt that includes the schema guidance
chat_history = [SystemMessage(content=system_prompt)]

print("\n💬 Chat with your SQL agent (type 'exit' to quit):")

# Define how many *user-AI turn pairs* to keep in history
MAX_HISTORY_PAIRS = 5 # Keep SystemMessage + 5 user/AI turns = 11 messages total

while True:
    query = input("\n🧑 You: ")
    if query.lower().strip() in {"exit", "quit"}:
        print("👋 Goodbye!")
        break

    # Step 1: Classify the user's intent
    # We create a new message list for classification to ensure it doesn't get influenced by
    # the main chat_history (which might contain SQL generation context).
    intent_message_content = INTENT_CLASSIFICATION_PROMPT.format(user_query=query)
    intent_response_messages = [HumanMessage(content=intent_message_content)]
    
    try:
        intent_response = llm.invoke(intent_response_messages)
        intent = intent_response.content.strip()
    except Exception as e:
        print(f"Error during intent classification: {e}")
        # Default to SQL_QUERY if classification fails, to avoid complete breakdown
        intent = "TYPE: SQL_QUERY" # Fallback to trying SQL query

    # print(f"\n🧠 Debug Intent: {intent}") # Uncomment for debugging intent classification

    # --- Handle Conversational Queries ---
    if "TYPE: CONVERSATION" in intent.upper():
        conversation_message_content = GENERAL_CONVERSATION_PROMPT.format(user_remark=query)
        conversation_response_messages = [HumanMessage(content=conversation_message_content)]
        
        try:
            conversation_response = llm.invoke(conversation_response_messages)
            ai_response_content = conversation_response.content
        except Exception as e:
            print(f"Error generating conversational response: {e}")
            ai_response_content = "I'm sorry, I seem to be having a bit of trouble responding right now. Please try again in a moment!"

        print("\n🧠 AI Agent:")
        print(ai_response_content)

        # Update chat history for next turn's context
        chat_history.append(HumanMessage(content=query))
        chat_history.append(AIMessage(content=ai_response_content))

    # --- Handle SQL Queries ---
    else: # Default to SQL_QUERY if classified as such or if classification failed
        # Add user query to chat history for SQL context
        chat_history.append(HumanMessage(content=query)) 

        generated_sql = ""
        query_result = None # Initialize query_result here to prevent NameError
        # Flag to indicate if the initial SQL was a forced invalid one
        is_initial_sql_forced_invalid = False 

        try:
            result = model.predict(query)
            generated_sql = result.message
        except Exception as e:
            print(f"Error during SQL generation: {e}")
            generated_sql = "INVALID_SQL_LLM_API_ERROR;" 
            query_result = f"❌ SQL Generation Error (LLM API Issue): {e}" 
            is_initial_sql_forced_invalid = True # Set flag if LLM API call fails initially

        # --- NEW: Guardrail for LLM outputting non-SQL text to FORCE RETRY ---
        if "I DON'T KNOW" in generated_sql.upper() or \
           "I CANNOT ANSWER THAT" in generated_sql.upper() or \
           "PLEASE REPHRASE" in generated_sql.upper() or \
           not generated_sql.strip().upper().startswith("SELECT"):
            print("\n⚠️ LLM generated non-SQL text or invalid SQL format. Forcing retry mechanism.")
            generated_sql = "FORCE_RETRY_INVALID_SQL_DUE_TO_LLM_OUTPUT;" 
            is_initial_sql_forced_invalid = True # Set flag if LLM output is bad
        # --- END NEW Guardrail ---

        sanitized_sql = sanitize_sql_output(generated_sql)

        # Only print the "Generated SQL" if it wasn't an internal forced invalid string
        if not is_initial_sql_forced_invalid:
            print("\n🧾 Generated SQL:")
            print(sanitized_sql)
        else:
            # If it's a forced retry, user will see the revised SQL eventually
            print("\nAttempting to generate valid SQL...") 

        # --- This block needs to be at the same indentation level as 'if not is_initial_sql_forced_invalid:' ---
        # The entire retry logic and final explanation block should be here, not nested within the 'else' of the print
        MAX_RETRIES = 5
        retry_count = 0
        current_sql_to_execute = sanitized_sql

        while retry_count < MAX_RETRIES:
            query_result = execute_query(current_sql_to_execute)

            if isinstance(query_result, str) and query_result.startswith("❌ SQL Execution Error"):
                print(query_result)
                retry_count += 1

                if retry_count < MAX_RETRIES:
                    retry_prompt_content = SQL_RETRY_PROMPT_TEMPLATE.format(
                        error_message=query_result, 
                        original_query=query
                    )
                    retry_prompt_messages = [
                        SystemMessage(content=system_prompt), 
                        HumanMessage(content=retry_prompt_content)
                    ]
                    try:
                        response = llm.invoke(retry_prompt_messages)
                        revised_sql = response.content
                        current_sql_to_execute = sanitize_sql_output(revised_sql)
                        print("\n🛠️ Revised SQL:")
                        print(current_sql_to_execute)
                    except Exception as e:
                        print(f"Error during SQL rewrite attempt by LLM: {e}")
                        query_result = f"❌ SQL Rewrite Error: {e}" 
                        break 
                else:
                    break 
            else:
                break 

        if isinstance(query_result, str) and query_result.startswith("❌"):
            ai_response_content = "I'm sorry, I couldn't successfully execute a database query for your request, even after a few attempts. The database reported an error or I couldn't generate a valid query. Could you please try rephrasing your question or provide more details?"
            print("\n🧠 AI Explanation:")
            print(ai_response_content)
            chat_history.append(AIMessage(content=ai_response_content))
        else:
            explanation_prompt_content = format_answer_prompt(query, query_result)
            explanation_messages = [HumanMessage(content=explanation_prompt_content)] 
            
            try:
                explanation = llm.invoke(explanation_messages)
                ai_response_content = explanation.content
            except Exception as e:
                print(f"Error generating explanation: {e}")
                ai_response_content = "I've retrieved some information, but I'm having trouble explaining it clearly right now. Please check the SQL output directly if you have access, or try again later."

            print("\n🧠 AI Explanation:")
            print(ai_response_content)
            chat_history.append(AIMessage(content=ai_response_content))
        # --- End of Corrected Indentation Block ---

    # --- Consistent Chat History Trimming at the end of each turn ---
    if len(chat_history) > (2 * MAX_HISTORY_PAIRS + 1):
        chat_history = [chat_history[0]] + chat_history[-(2 * MAX_HISTORY_PAIRS):]
    # --- End of Chat History Trimming ---