import os
import re
import psycopg2
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from text_to_sql import initialize_model

load_dotenv()

file_name="system_prompt.txt"
try:
    # Open the file in read mode with utf-8 encoding
    with open(file_name, 'r', encoding='utf-8') as f:
        prompt_text = f.read() # Read the entire content of the file
    system_prompt=prompt_text
except FileNotFoundError:
    # Handle the case where the file does not exist
    print(f"Error: The file '{file_name}' was not found in the current directory.")
    system_prompt= None
except Exception as e:
    # Handle any other potential exceptions during file reading
    print(f"An unexpected error occurred while reading '{file_name}': {e}")
    system_prompt= None
    
if system_prompt:
    print("Successfully loaded system prompt")
else:
    print("Failed to load system prompt.")


def fetch_schema_from_db():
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

    # Format output
    schema_dict = {}
    for table, col, dtype, nullable, default, constraint_type, _ in rows:
        if table not in schema_dict:
            schema_dict[table] = []
        col_info = f"{col} {dtype}"
        if constraint_type:
            col_info += f" [{constraint_type}]"
        if nullable == "NO":
            col_info += " NOT NULL"
        if default:
            col_info += f" DEFAULT {default}"
        schema_dict[table].append(col_info)

    schema_str = ""
    for table, columns in schema_dict.items():
        schema_str += f"TABLE {table} (\n"
        schema_str += ",\n".join([f"    {col}" for col in columns])
        schema_str += "\n)\n\n"

    return schema_str


def execute_query(sql):
    conn = psycopg2.connect(
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
        host=os.getenv("POSTGRES_HOST"),
        port=os.getenv("POSTGRES_PORT")
    )
    cur = conn.cursor()
    try:
        cur.execute(sql)
        try:
            rows = cur.fetchall()
            return rows
        except psycopg2.ProgrammingError:
            conn.commit()
            return "✅ Query executed successfully (no result set)."
    except Exception as e:
        return f"❌ SQL Execution Error: {e}"
    finally:
        cur.close()
        conn.close()


def sanitize_sql_output(sql: str) -> str:
    sql = sql.strip()
    sql = re.sub(r"^```(?:sql)?|```$", "", sql, flags=re.IGNORECASE).strip("` \n")
    return sql.strip()


def format_answer_prompt(user_question: str, result_data: list) -> str:
    if isinstance(result_data, str):
        return f"The query execution returned a message: '{result_data}'. Please explain this to the user."

    if not result_data:
        return f"The query returned no results. Inform the user accordingly."

    formatted_rows = "\n".join([", ".join(map(str, row)) for row in result_data[:10]])
    return f"""
You're a friendly and knowledgeable assistant here to help users understand results in a simple, natural way — like a helpful friend who knows a lot.

The user asked:
\"{user_question}\"

Here's the information you found:
{formatted_rows}

Now explain the results in a clear, human-friendly way:
- Don’t mention databases, queries, SQL, or technical details.
- Speak like you're casually helping someone understand something.
- Highlight anything interesting or useful.
- If there's nothing to show, gently let the user know and suggest what they could try next (like changing filters or asking a different question).
"""


os.environ["OPENAI_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["OPENAI_API_BASE"] = "https://api.groq.com/openai/v1"

llm = ChatOpenAI(model="llama3-8b-8192", temperature=0)
model = initialize_model(llm=llm, options={"memory": 10, "review": True})
schema = fetch_schema_from_db()
model.load_schema_as_string(schema)

chat_history = [SystemMessage(content=system_prompt)]

print("\n💬 Chat with your SQL agent (type 'exit' to quit):")

while True:
    query = input("\n🧑 You: ")
    if query.lower().strip() in {"exit", "quit"}:
        print("👋 Goodbye!")
        break

    chat_history.append(HumanMessage(content=query))
    # Keep only the latest N messages + system prompt
    MAX_HISTORY = 3
    if len(chat_history) > MAX_HISTORY + 1:
        # Keep the system prompt and the last MAX_HISTORY messages
        chat_history = [chat_history[0]] + chat_history[-MAX_HISTORY:]


    result = model.predict(query)
    generated_sql = result.message
    sanitized_sql = sanitize_sql_output(generated_sql)

    # print("\n🧾 Generated SQL:")
    # print(sanitized_sql)

    MAX_RETRIES = 3
    retry_count = 0
    query_result = None

    while retry_count < MAX_RETRIES:
        # print(f"\n🔁 Attempt #{retry_count + 1}: Executing SQL...")
        query_result = execute_query(sanitized_sql)

        if isinstance(query_result, str) and query_result.startswith("❌ SQL Execution Error"):
            # print(query_result)
            retry_count += 1

            retry_prompt = f"""
The following SQL failed to execute:

Error:
{query_result}

User Question:
"{query}"

Here is the database schema:
{schema}

Please rewrite the SQL so that it runs correctly against the above schema.
- Return ONLY the revised SQL, no code block, no comments.
- Make sure it avoids any columns or features that don’t exist.
- Use proper syntax.
"""
            response = llm.invoke(chat_history + [HumanMessage(content=retry_prompt)])
            revised_sql = response.content
            sanitized_sql = sanitize_sql_output(revised_sql)
            # print("\n🛠️ Revised SQL:")
            # print(sanitized_sql)
        else:
            break

    if isinstance(query_result, str) and query_result.startswith("❌"):
        # print("❌ All attempts failed. Please revise manually.")
        chat_history.append(AIMessage(content="I'm sorry, the query couldn't be resolved. Please try again with more context."))
    else:
        # print("\n✅ Final working SQL executed successfully!")

        if isinstance(query_result, str):
            pass
            # print(query_result)
        else:
            # print("\n📊 Query Result:")
            for row in query_result:
                pass
                # print(row)

            explanation_prompt = format_answer_prompt(query, query_result)
            explanation = llm.invoke(explanation_prompt)

            print("\n🧠 AI Explanation:")
            print(explanation.content)
            chat_history.append(AIMessage(content=explanation.content))