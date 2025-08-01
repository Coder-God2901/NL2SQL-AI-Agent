import re
import psycopg2
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Import configurations
from config import (
    DB_CONFIG, OPENAI_API_KEY, OPENAI_API_BASE, LLM_MODEL, LLM_TEMPERATURE,
    INTENT_PROMPT, CONVERSATION_PROMPT, SQL_RETRY_PROMPT_TEMPLATE,
    NO_RESULTS_RETRY_PROMPT_TEMPLATE, # Ensure this is imported now!
    SQL_GENERATION_PROMPT, EXPLAIN_RESULTS_PROMPT, DOMAIN_TABLES
)

# --- Setup Chat Model ---
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
os.environ["OPENAI_API_BASE"] = OPENAI_API_BASE
llm = ChatOpenAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE)

# --- Database Schema Extraction ---
def get_db_schema(domain: str) -> str:
    """
    Dynamically extracts and formats the database schema for the given domain.
    """
    schema_string_parts = []
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        with conn:
            with conn.cursor() as cur:
                cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public';")
                all_tables = [row[0] for row in cur.fetchall()]

                tables_to_extract = DOMAIN_TABLES.get(domain, [])

                for table_name in tables_to_extract:
                    if table_name not in all_tables:
                        continue # Skip if table doesn't exist

                    schema_string_parts.append(f"TABLE {table_name} (")

                    # Get column details
                    cur.execute(f"""
                        SELECT column_name, data_type, is_nullable
                        FROM information_schema.columns
                        WHERE table_schema = 'public' AND table_name = '{table_name}'
                        ORDER BY ordinal_position;
                    """)
                    columns = cur.fetchall()

                    # Get primary key
                    cur.execute(f"""
                        SELECT kcu.column_name
                        FROM information_schema.table_constraints AS tc
                        JOIN information_schema.key_column_usage AS kcu
                        ON tc.constraint_name = kcu.constraint_name
                        WHERE tc.table_schema = 'public' AND tc.table_name = '{table_name}' AND tc.constraint_type = 'PRIMARY KEY';
                    """)
                    primary_keys = [row[0] for row in cur.fetchall()]

                    # Get foreign keys
                    cur.execute(f"""
                        SELECT kcu.column_name, ccu.table_name AS foreign_table_name, ccu.column_name AS foreign_column_name
                        FROM information_schema.table_constraints AS tc
                        JOIN information_schema.key_column_usage AS kcu
                        ON tc.constraint_name = kcu.constraint_name
                        JOIN information_schema.constraint_column_usage AS ccu
                        ON ccu.constraint_name = tc.constraint_name
                        WHERE tc.constraint_type = 'FOREIGN KEY' AND tc.table_schema = 'public' AND tc.table_name = '{table_name}';
                    """)
                    foreign_keys = cur.fetchall()
                    # Simplified for schema context, the actual reference is handled by LLM understanding
                    fk_map = {fk[0]: f"FOREIGN KEY REFERENCES {fk[1]}({fk[2]})" for fk in foreign_keys}

                    # Get unique constraints
                    cur.execute(f"""
                        SELECT kcu.column_name
                        FROM information_schema.table_constraints AS tc
                        JOIN information_schema.key_column_usage AS kcu
                        ON tc.constraint_name = kcu.constraint_name
                        WHERE tc.table_schema = 'public' AND tc.table_name = '{table_name}' AND tc.constraint_type = 'UNIQUE';
                    """)
                    unique_columns = [row[0] for row in cur.fetchall()]


                    for col_name, data_type, is_nullable in columns:
                        constraints = []
                        if col_name in primary_keys:
                            constraints.append("PRIMARY KEY")
                        if col_name in unique_columns:
                            constraints.append("UNIQUE")
                        if is_nullable == 'NO' and col_name not in primary_keys: # PKs are implicitly NOT NULL
                            constraints.append("NOT NULL")
                        if col_name in fk_map:
                            constraints.append(f"FOREIGN KEY")

                        constraint_str = f" [{'] ['.join(constraints)}]" if constraints else ""
                        schema_string_parts.append(f"    {col_name} {data_type}{constraint_str},")

                    # Remove the last comma and close the table definition
                    if schema_string_parts and schema_string_parts[-1].endswith(','):
                        schema_string_parts[-1] = schema_string_parts[-1].rstrip(',')
                    schema_string_parts.append(")\n")

    except Exception as e:
        print(f"❌ Error fetching schema: {e}")
        return ""
    return "\n".join(schema_string_parts)


# --- Query Execution & Sanitization ---
def sanitize_sql(sql: str) -> str:
    """Removes markdown backticks from SQL queries."""
    return re.sub(r"^```(?:sql)?\n?|\n?```$", "", sql.strip(), flags=re.IGNORECASE)

def execute_query(sql: str):
    """Executes a SQL query and returns results or an error."""
    sql_upper = sql.strip().upper()
    if not sql_upper.startswith("SELECT"):
        return "❌ Only SELECT queries are allowed.", None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        with conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                try:
                    column_names = [desc[0] for desc in cur.description]
                    rows = cur.fetchall()
                    if not rows:
                        return "✅ Executed (no results)", column_names
                    return rows, column_names
                except psycopg2.ProgrammingError:
                    return "✅ Executed (no results)", None # For DDL/DML, which are restricted anyway
    except Exception as e:
        return f"❌ SQL Error: {e}", None

# --- Main Agent Logic Callable by Flask ---
def get_agent_response(user_input: str, selected_domain: str = None,
                       skip_intent_classification: bool = False,
                       force_schema_explanation: bool = False) -> str:
    """
    Generates a response from the AI agent based on user input.
    Handles intent classification, SQL generation/execution, and conversational replies.

    :param user_input: The user's query.
    :param selected_domain: The currently selected domain (e.g., "Projects", "People", "Advise").
                            If None, a default or initial state is assumed.
    :param skip_intent_classification: If True, bypasses the LLM's intent classification.
                                       Useful for internal prompts like initial greetings or forced actions.
    :param force_schema_explanation: If True, forces the agent to generate a natural language
                                     explanation of the schema for the `selected_domain`,
                                     ignoring `user_input` for this specific action.
    :return: The AI's response as a string.
    """

    # If no domain is selected yet, or if it's an initial prompt for schema explanation
    if not selected_domain:
        # Default to "Advise" for general conversational prompts if no specific domain is active
        # This handles cases like "Chat Groups" which are conversational.
        selected_domain = "Advise" # Or a dedicated "General" domain if you create one

    system_schema = get_db_schema(selected_domain)
    if not system_schema:
        return "Failed to load database schema for the selected domain. Please check configuration and database connection."

    # If force_schema_explanation is true, we immediately generate schema explanation
    if force_schema_explanation:
        schema_explanation_prompt = f"""
        Here is the relevant database schema for the '{selected_domain}' domain:
        {system_schema}

        Explain the available information and categories in a friendly, natural language way,
        without using technical database terms like 'table', 'column', 'primary key', 'foreign key', or 'data type'.
        Focus on what kind of information is stored, as if you are describing the functionalities and data of Oasis related to {selected_domain}.
        """
        reply = llm.invoke([SystemMessage(content=system_schema), HumanMessage(content=schema_explanation_prompt)]).content
        return reply

    # Initialize chat_history_messages for the LLM call.
    # In a real app, this should ideally be passed in or loaded from session for conversational memory.
    chat_history_messages = [SystemMessage(content=system_schema)]

    intent_type = ""
    if skip_intent_classification:
        # If intent classification is skipped, we assume it's a conversation or a specific internal action.
        # This is primarily for the initial greeting or when `app.py` has already determined the action.
        # For actual user queries, `skip_intent_classification` should be False.
        # We set it to "CONVERSATION" as a default fallback here,
        # but in practice, `app.py` will handle explicit domain selections.
        intent_type = "CONVERSATION"
    else:
        # 1. Classify Intent for user-typed messages
        intent_response = llm.invoke([HumanMessage(content=INTENT_PROMPT.format(query=user_input))]).content.strip()
        intent_type = intent_response.split("TYPE: ")[-1].strip()
        print(f"DEBUG: User input: '{user_input}', Classified Intent Type: '{intent_type}'") # Keep for debugging


    if intent_type == "CONVERSATION":
        reply = llm.invoke([HumanMessage(content=CONVERSATION_PROMPT.format(query=user_input))]).content
        return reply
    elif intent_type == "SCHEMA_QUERY":
        schema_explanation_prompt = f"""
        The user asked: "{user_input}"
        Here is the relevant database schema for the '{selected_domain}' domain:
        {system_schema}

        Explain the available information and categories in a friendly, natural language way,
        without using technical database terms like 'table', 'column', 'primary key', 'foreign key', or 'data type'.
        Focus on what kind of information is stored.
        """
        reply = llm.invoke([SystemMessage(content=system_schema), HumanMessage(content=schema_explanation_prompt)]).content
        return reply
    elif intent_type == "SQL_QUERY":
        # SQL Query Flow
        current_sql_query = None
        query_result = None
        column_names = None
        retry_reason = None # 'error' or 'no_results'
        max_retries = 2 # Max retries in total (original + 2 retries)
        attempt_count = 0

        while attempt_count <= max_retries:
            attempt_count += 1

            if attempt_count == 1:
                # Initial SQL generation
                sql_gen_messages = chat_history_messages + [HumanMessage(content=SQL_GENERATION_PROMPT.format(schema=system_schema, question=user_input))]
                current_sql_query = sanitize_sql(llm.invoke(sql_gen_messages).content)
                print(f"\n🧾 Generated SQL (Attempt {attempt_count}):\n", current_sql_query)
            else:
                # Retry SQL generation based on error or no results
                if retry_reason == 'error':
                    retry_prompt_content = SQL_RETRY_PROMPT_TEMPLATE.format(error_message=query_result, original_query=user_input)
                elif retry_reason == 'no_results':
                    # Using the newly defined NO_RESULTS_RETRY_PROMPT_TEMPLATE
                    retry_prompt_content = NO_RESULTS_RETRY_PROMPT_TEMPLATE.format(
                        original_user_query=user_input,
                        last_sql_query=current_sql_query,
                        schema=system_schema # Pass schema for context in no_results retry
                    )
                else:
                    break # Should not happen if retry_reason is correctly set

                print(f"\n🔁 Retrying (Attempt {attempt_count}, Reason: {retry_reason}) with prompt:\n", retry_prompt_content)
                sql_gen_messages = [SystemMessage(content=system_schema), HumanMessage(content=retry_prompt_content)]
                current_sql_query = sanitize_sql(llm.invoke(sql_gen_messages).content)
                print(f"    New SQL: {current_sql_query}")

            query_result, column_names = execute_query(current_sql_query)

            if isinstance(query_result, list) and query_result: # Successfully executed AND found results
                break # Exit retry loop, proceed to explanation
            elif isinstance(query_result, str) and query_result.startswith("❌"):
                # SQL Error
                retry_reason = 'error'
                if attempt_count > max_retries:
                    return f"⚠️ Final Result: Query failed after multiple attempts. Error: {query_result}"
            elif isinstance(query_result, str) and query_result.startswith("✅ Executed (no results)"):
                # No results found
                retry_reason = 'no_results'
                if attempt_count > max_retries:
                    return "🧠 No results found for your query after multiple attempts."
            # If we reach here, it means no results or error, and more retries are allowed, so loop continues

        # After retry loop, explain or state final outcome
        if isinstance(query_result, list) and query_result:
            data_str_lines = [", ".join(map(str, row)) for row in query_result[:10]] # Limit to first 10 for brevity
            formatted_rows_str = "\n".join(data_str_lines)

            explain_prompt = EXPLAIN_RESULTS_PROMPT.format(
                user_question=user_input,
                formatted_rows=formatted_rows_str
            )
            explain = llm.invoke([HumanMessage(content=explain_prompt)]).content
            return explain
        elif isinstance(query_result, str) and query_result.startswith("❌"):
            return query_result # Returns the last error message
        elif isinstance(query_result, str) and query_result.startswith("✅ Executed (no results)"):
            return "No information found matching your request." # Final message if no results after retries
        else:
            return "An unexpected issue occurred during query processing."

    else:
        # Fallback for intent classification if it's not one of the defined types
        return "I'm not sure how to handle that request. Please try again."

# No `if __name__ == "__main__": main()` block here for agent.py
# as it's meant to be imported by app.py