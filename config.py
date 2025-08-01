# config.py
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# --- Database Configuration ---
DB_CONFIG = {
    "dbname": os.getenv("POSTGRES_DB"),
    "user": os.getenv("POSTGRES_USER"),
    "password": os.getenv("POSTGRES_PASSWORD"),
    "host": os.getenv("POSTGRES_HOST"),
    "port": os.getenv("POSTGRES_PORT")
}

# --- LLM Configuration ---
OPENAI_API_KEY = os.getenv("GROQ_API_KEY")
OPENAI_API_BASE = "https://api.groq.com/openai/v1"
LLM_MODEL = "llama3-8b-8192"
LLM_TEMPERATURE = 0

# --- Prompt Templates ---
INTENT_PROMPT = """
You are an AI assistant helping users with database queries or general chat.
Classify the following input as:
TYPE: SQL_QUERY - Use this ONLY if the user is asking for specific data that can be directly retrieved from the provided database schema (e.g., "list all users", "find projects with status 'completed'", "what is John's email?").
TYPE: SCHEMA_QUERY - Use this if the user is asking about the structure of the data or the available information categories (e.g., "What are the fields in projects?", "What kind of data do you have?", "Show me the columns for users").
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

NO_RESULTS_RETRY_PROMPT_TEMPLATE = """
The previous SQL query:
{last_sql_query}
returned no results for the user's question: "{original_user_query}".

The relevant database schema is:
{schema}

This might be because the data simply doesn't exist, or the query was too restrictive.
Try to generate a new, broader SQL query that might yield results, or suggest related data points.
If the query cannot be broadened, formulate a conversational response explaining that no data was found and offer alternative ways to assist.
Respond with either a new valid SQL query (no markdown) or a conversational response.
"""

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
1.  List distinct categories/types of information available from each table.
2.  If the user insists on seeing actual data, you must select specific, compatible columns for each table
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

1.  **Directly Answer:** If the user's question can be answered directly from the data (e.g., "how many?", "who are?", "what is the status?"), provide that answer clearly.
2.  **Summarize Data Content:** For broad queries or requests for lists (like "latest results"), summarize the *nature* and *content* of the data in `formatted_rows`. Describe *what* the data represents.
    * Example for "latest results from user question": "Here are some of the latest questions users have asked: 'What is the best way to...' , 'How do I...'".
3.  **Schema Description (if asked):** If the user explicitly asks about the data structure (e.g., "What are the fields?", "What kind of information is available?"), describe the available attributes of the entities in natural language. For example, instead of "id (bigint)", say "a unique identifier for each entry". Instead of "forum_title (character varying)", say "the title of the forum".
4.  **Specific Extractions:** If the user asked for specific information like names, emails, titles, descriptions, or project statuses, extract and list those relevant details clearly and naturally.
5.  **"No Results" Scenario:** If {formatted_rows} is empty or indicates "no results," state clearly that no information was found matching the request, and offer potential next steps or clarifications.
6.  **Contextual Awareness:** Remember the domain you are operating in (e.g., Projects, People, Advise) and frame the explanation accordingly, but always prioritize explaining the *provided data*.

Example: If user asked "how many completed projects are there?" and data is "COUNT: 5", reply: "There are 5 completed projects."
Example: If user asked "show me all projects" and data shows project titles, reply: "Here are some of the projects: 'Project A', 'Project B', 'Project C', etc. (showing first few of many)."
Example: If user asked "what is John's email?" and data is "John Doe, john.doe@example.com", reply: "John Doe's email is john.doe@example.com."
Example: If user asked "What are the fields in forums?" and data contains 'forum_title', 'forum_description', 'created_at', reply: "Each forum entry includes a title, a description, and the date it was created."
"""

# Define tables relevant to each domain
DOMAIN_TABLES = {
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