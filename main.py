import os
import re
import psycopg2
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# --- Load environment variables ---
load_dotenv()

# --- Constants ---
QUERY_DOMAINS = ["Projects", "People", "Advise"]

# --- Database Schema Extraction (keep as is) ---
def get_db_schema(domain):
    """
    Dynamically extracts and formats the database schema for the given domain.
    """
    schema_string = []
    try:
        conn = psycopg2.connect(
            dbname=os.getenv("POSTGRES_DB"),
            user=os.getenv("POSTGRES_USER"),
            password=os.getenv("POSTGRES_PASSWORD"),
            host=os.getenv("POSTGRES_HOST"),
            port=os.getenv("POSTGRES_PORT")
        )
        with conn:
            with conn.cursor() as cur:
                # Get all table names
                cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public';")
                all_tables = [row[0] for row in cur.fetchall()]

                # Define tables relevant to each domain
                domain_tables = {
                    "Projects": [
                        "oasis_portfolio", "oasis_collaboration_request", "oasis_collaboration_interest",
                        "oasis_resource_request", "oasis_resource_interest", "oasis_volunter_request",
                        "oasis_volunter_interest", "oasis_timeline", "oasis_phase", "oasis_task",
                        "oasis_budget", "oasis_bookmark_portfolio", "oasis_comment_portfolio",
                        "oasis_feedback", "feedback_response", "oasis_like_portfolio",
                        "oasis_report_portfolio", "oasis_multiselect_option"
                    ],
                    "People": [
                        "oasis_user", "oasis_search_user", "oasis_chatgroup", "oasis_chatgroup_members",
                        "oasis_chatmessage", "oasis_report_chat", "oasis_deleted_account"
                    ],
                    "Advise": [
                        "oasis_forum", "oasis_comment_forum", "oasis_like_forum",
                        "oasis_user_question", "oasis_user_answer", "oasis_contact_us",
                        "feedback_response", "oasis_feedback", "oasis_multiselect_option"
                    ]
                }

                tables_to_extract = domain_tables.get(domain, [])

                for table_name in tables_to_extract:
                    if table_name not in all_tables:
                        continue # Skip if table doesn't exist

                    schema_string.append(f"TABLE {table_name} (")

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
                    fk_map = {fk[0]: f"FOREIGN KEY REFERENCES {fk[1]}({fk[2]})" for fk in foreign_keys}

                    # Get unique constraints (specifically for UNIQUE keyword)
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
                            constraints.append(f"FOREIGN KEY") # Simplified for context, the actual reference is handled by LLM

                        constraint_str = f" [{'] ['.join(constraints)}]" if constraints else ""
                        schema_string.append(f"    {col_name} {data_type}{constraint_str},")

                    # Remove the last comma and close the table definition
                    if schema_string and schema_string[-1].endswith(','):
                        schema_string[-1] = schema_string[-1].rstrip(',')
                    schema_string.append(")\n")

    except Exception as e:
        print(f"❌ Error fetching schema: {e}")
        return ""
    return "\n".join(schema_string)


# --- Prompts ---
INTENT_PROMPT = """
You are an AI assistant helping users with database queries or general chat.
Classify the following input as:
TYPE: SQL_QUERY - Use this ONLY if the user is asking for specific, retrieveable data from the database. (e.g., "list all users", "find projects with status 'completed'", "what is John's email?").
TYPE: SCHEMA_QUERY - Use this if the user is asking about the structure of the data, the types of information stored, or an overview of available data/categories. (e.g., "What are the fields in projects?", "What kind of data do you have?", "Show me the columns for users", "What data do you have overall?").
TYPE: CONVERSATION - Use this for all other types of questions, including general information, advice, or clarification, and check for documents such as Customer Support, etc. for answers or additional contextual information provided to see if the user needs basic help regarding the platform (e.g., "Hi", "Hello", "Tell me about Oasis", "How do I choose a project?", "How to delete a comment?").

Input: {query}
"""

CONVERSATION_PROMPT = """
You are a helpful AI assistant for a platform called **Oasis**.
Oasis is a dynamic platform designed to connect people and foster collaboration.
Here's what users can do on Oasis:

* Find Projects and Collaborations: Users can discover various projects and opportunities to collaborate on.
* Connect with People: Users can find mentors, like-minded individuals, and other professionals to learn from and work with.
* Engage in Discussions: Oasis offers features like chat groups and forums for active discussions on various topics.
* Share and Review Work: Users can publish their completed projects and portfolios, receiving comments and feedback.

Your goal is to reply conversationally and helpfully, using this knowledge about Oasis when relevant.
Do not mention database schemas, tables, or SQL.

User Query: "{query}"
"""

SQL_RETRY_PROMPT_TEMPLATE = """
The SQL query failed with the following error:
{error_message}
Check for syntax errors and if the error is "I don't know", Try again with a different structured approach and plan on how to get the requested data from and make valid SQL queries.

**Crucial Reminder:** Remember that `UNION ALL` requires all SELECT statements to have the same number of columns. Do NOT use `SELECT *` with `UNION ALL` if tables have different column counts.

User Query:
{original_query}

Fix the SQL query. Respond with only valid SQL, no markdown or explanation.
"""

# New SQL Generation Prompt to encourage ILIKE/LOWER()
SQL_GENERATION_PROMPT = """
You are an AI assistant that translates natural language questions into SQL queries for a PostgreSQL database.
Only generate SQL queries. Do not add any explanations or markdown.
**Important:** When comparing string (character varying, text) columns for titles, names, or descriptions
where the exact casing or full phrase might not be known, use the `ILIKE` operator for case-insensitive
pattern matching with wildcards (e.g., `%`). For exact matches where casing might vary, use `LOWER()`
on both sides of the comparison (e.g., `WHERE LOWER(column_name) = LOWER('value')`).

**Crucial Rule for Combining Queries (UNION ALL):**
You MUST NOT use `SELECT *` with `UNION ALL` across different tables unless you are absolutely certain
they have the exact same number of columns and compatible data types for each corresponding column.
If asked to show "all data" or "data overall" from multiple tables,
instead of using UNION ALL with SELECT *, it is safer to:
1.  List distinct categories/types of information available from each table.
2.  If the user insists on seeing actual data, you must select specific, compatible columns for each table
    when using UNION ALL, or suggest they ask for data from one table at a time.

Database Schema:
{schema}

User Question: {question}
SQL:
"""

EXPLAIN_RESULTS_PROMPT = """
The user asked:
{user_question}

Here is the data obtained from the database. Note that if many results were found, only the first few are shown for brevity unless the user has mentioned the number of results to return.
Data:
{formatted_rows}

Based **ONLY** on the user's question and the provided data, explain the results in natural language.
**Your explanation MUST strictly reflect the content and nature of the `Data` provided.**
Do NOT introduce external information or general platform descriptions unless they are directly inferable from the data or explicitly requested by the user's question about the data itself.
Be friendly, concise, and helpful.
Unless the user explicitly asks about "fields," "columns," or "attributes" of the data, absolutely do NOT mention database fields, tables, SQL queries, or any other technical database terms.
Focus solely on the information content.

**Instructions for Explanation:**

1.  **Directly Answer:** If the user's question can be answered directly from the data (e.g., "how many?", "who are?", "what is the status?"), provide that answer clearly.
2.  **Summarize Data Content:** For broad queries or requests for lists (like "latest results"), summarize the *nature* and *content* of the data in `formatted_rows`. Describe *what* the data represents.
    * Example for "latest results from user question": "Here are some of the latest questions users have asked: 'What is the best way to...' , 'How do I...'".
3.  **Schema Description (if asked):** If the user explicitly asks about the data structure (e.g., "What are the fields?", "What kind of information is available?"), describe the available attributes of the entities in natural language. For example, instead of "id (bigint)", say "a unique identifier for each entry". Instead of "forum_title (character varying)", say "the title of the forum".
4.  **Specific Extractions:** If the user asked for specific information like names, emails, titles, descriptions, or project statuses, extract and list those relevant details clearly and naturally.
5.  **"No Results" Scenario:** If {formatted_rows} is empty or indicates "no results," state clearly that no information was found matching the request, and offer potential next steps or clarifications.
6.  **Contextual Awareness:** Remember the domain you are operating in (e.g., Projects, People, Advise) and frame the explanation accordingly, but always prioritize explaining the *provided data*.

Example: If user asked "how many completed projects are there?" and data is "COUNT: 5", reply: "There are 5 completed projects."
Example: If user asked "show me all projects" and data shows project titles, reply: "Here are some of the projects: 'Project A', 'Project B', 'Project C', etc. (showing first few of many)."
Example: If user asked "what is John's email?" and data is "John Doe, john.doe@example.com", reply: "John Doe's email is john.doe@example.com."
Example: If user asked "What are the fields in forums?" and data contains 'forum_title', 'forum_description', 'created_at', reply: "Each forum entry includes a title, a description, and the date it was created."
"""


# --- Setup Chat Model ---
os.environ["OPENAI_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["OPENAI_API_BASE"] = "https://api.groq.com/openai/v1"
llm = ChatOpenAI(model="llama3-8b-8192", temperature=0)

# --- Query Execution & Sanitization (keep as is) ---
def sanitize_sql(sql):
    return re.sub(r"^```(?:sql)?\n?|\n?```$", "", sql.strip(), flags=re.IGNORECASE)

def execute_query(sql):
    sql_upper = sql.strip().upper()
    if not sql_upper.startswith("SELECT"):
        return "❌ Only SELECT queries are allowed.", None
    try:
        conn = psycopg2.connect(
            dbname=os.getenv("POSTGRES_DB"),
            user=os.getenv("POSTGRES_USER"),
            password=os.getenv("POSTGRES_PASSWORD"),
            host=os.getenv("POSTGRES_HOST"),
            port=os.getenv("POSTGRES_PORT")
        )
        with conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                try:
                    column_names = [desc[0] for desc in cur.description]
                    rows = cur.fetchall()
                    if not rows:
                        # Indicate successful execution but no results
                        return "✅ Executed (no results)", column_names
                    return rows, column_names
                except psycopg2.ProgrammingError:
                    return "✅ Executed (no results)", None # For DDL/DML, which are restricted anyway
    except Exception as e:
        return f"❌ SQL Error: {e}", None

# --- Main Agent Loop ---
def main():
    print("\nChoose a query domain:")
    for idx, domain in enumerate(QUERY_DOMAINS):
        print(f"{idx+1}. {domain}")
    choice = int(input("Enter your choice (1-3): ")) - 1
    selected_domain = QUERY_DOMAINS[choice]

    system_schema = get_db_schema(selected_domain)
    if not system_schema:
        print("Failed to load schema. Exiting.")
        return

    chat_history = [SystemMessage(content=system_schema)]
    print(f"\nLoaded schema for '{selected_domain}':\n{system_schema}")

    print("\n🤖 Agent Ready! Type 'exit' to quit.")

    while True:
        user_input = input("\n🧑 You: ")
        if user_input.lower() in {"exit", "quit"}:
            print("👋 Goodbye!")
            break

        intent_response = llm.invoke([HumanMessage(content=INTENT_PROMPT.format(query=user_input))]).content.strip()
        intent_type = intent_response.split("TYPE: ")[-1]

        if intent_type == "CONVERSATION":
            reply = llm.invoke([HumanMessage(content=CONVERSATION_PROMPT.format(query=user_input))]).content
            print("\n🤖 AI:", reply)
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
            print("\n🧠 Explanation:", reply)
        else: # Assumed SQL_QUERY
            # Initialize for retries
            current_sql_query = None
            query_result = "No attempt yet"
            column_names = None
            retry_reason = None # 'error' or 'no_results'
            max_retries = 2 # Max retries in total (original + 2 retries)
            attempt_count = 0

            while attempt_count <= max_retries:
                attempt_count += 1
                
                if attempt_count == 1:
                    # Initial SQL generation
                    sql_gen_messages = chat_history + [HumanMessage(content=SQL_GENERATION_PROMPT.format(schema=system_schema, question=user_input))]
                    current_sql_query = sanitize_sql(llm.invoke(sql_gen_messages).content)
                    print("\n🧾 Generated SQL:\n", current_sql_query)
                else:
                    # Retry SQL generation based on error or no results
                    if retry_reason == 'error':
                        retry_prompt = SQL_RETRY_PROMPT_TEMPLATE.format(error_message=query_result, original_query=user_input)
                    elif retry_reason == 'no_results':
                        retry_prompt = NO_RESULTS_RETRY_PROMPT_TEMPLATE.format(
                            original_user_query=user_input,
                            last_sql_query=current_sql_query,
                            schema=system_schema # Pass schema for context in no_results retry
                        )
                    else: # Should not happen, but a safeguard
                        break 
                    
                    print(f"\n🔁 Retrying ({'error' if retry_reason == 'error' else 'no results'}) with SQL:\n", retry_prompt) # Log retry prompt for debugging
                    sql_gen_messages = [SystemMessage(content=system_schema), HumanMessage(content=retry_prompt)]
                    current_sql_query = sanitize_sql(llm.invoke(sql_gen_messages).content)
                    print(current_sql_query) # Log the actual new SQL


                query_result, column_names = execute_query(current_sql_query)

                if isinstance(query_result, list) and query_result: # Successfully executed AND found results
                    # Found data, break retry loop and proceed to explanation
                    break
                elif isinstance(query_result, str) and query_result.startswith("❌"):
                    # SQL Error
                    retry_reason = 'error'
                    # Do not break, allow retry if within max_retries
                    if attempt_count > max_retries:
                        print("\n⚠️ Final Result:", query_result)
                        break
                elif isinstance(query_result, str) and query_result.startswith("✅ Executed (no results)"):
                    # No results found
                    retry_reason = 'no_results'
                    # Do not break, allow retry if within max_retries
                    if attempt_count > max_retries:
                        print("\n🧠 No results found for your query after multiple attempts.")
                        break
                # If we reach here, it means no results or error, and more retries are allowed

            # After retry loop, explain or state final outcome
            if isinstance(query_result, list) and query_result:
                data_str_lines = [", ".join(map(str, row)) for row in query_result[:10]]
                formatted_rows_str = "\n".join(data_str_lines)
                
                explain = llm.invoke([HumanMessage(content=EXPLAIN_RESULTS_PROMPT.format(
                    user_question=user_input,
                    formatted_rows=formatted_rows_str
                ))]).content
                print("\n🧠 Explanation:", explain)
            elif isinstance(query_result, str) and query_result.startswith("❌"):
                print("\n⚠️ Final Result: Query failed after multiple attempts.", query_result)
            elif isinstance(query_result, str) and query_result.startswith("✅ Executed (no results)"):
                print("\n🧠 No results found for your query after multiple attempts.")
            else:
                print("\n⚠️ An unexpected issue occurred.") # Fallback for unexpected states


if __name__ == "__main__":
    main()