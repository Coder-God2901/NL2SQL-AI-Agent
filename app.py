from flask import Flask, request, jsonify, render_template, session
from agent import get_agent_response # Assuming agent.py contains get_agent_response
import os
from datetime import timedelta

app = Flask(__name__)
# Add a strong secret key for session management
# IMPORTANT: For production, use a more secure method to get this, e.g., environment variable
app.secret_key = os.getenv("FLASK_SECRET_KEY", "your_super_secret_key_here")
app.permanent_session_lifetime = timedelta(minutes=30) # Session lasts 30 minutes

@app.route('/')
def index():
    # Initialize session variables on initial load
    session['selected_domain'] = None
    session['input_enabled'] = False # Input is disabled by default until a domain is selected
    return render_template('index.html')

@app.route('/api/chatbot', methods=['POST'])
def chatbot():
    user_data = request.json
    user_query = user_data.get('query', '').strip()
    action = user_data.get('action', 'chat') # 'chat' for regular queries, 'select_domain' for quick replies

    # Map quick reply text to internal domain names for *explicit domain selection*
    domain_selection_quick_replies = {
        "explore projects": "Projects",
        "find people": "People",
        "advise": "Advise"
    }

    # --- Handle Initial Welcome Message (triggered by 'initial_welcome_trigger' from frontend) ---
    if user_query == "initial_welcome_trigger":
        session.clear() # Clear any previous session data on new session start
        session['selected_domain'] = None
        session['input_enabled'] = False # Input is disabled until a domain is chosen

        response = {
            "response": "Hello there! Welcome to Oasis! I'm thrilled to have you on board. How can I help you get started on our platform? Please select a topic to begin:",
            "quick_replies": ["Explore Projects", "Find People", "Advise", "Chat Groups"],
            "input_enabled": False # Explicitly tell frontend to keep input disabled
        }
        return jsonify(response)

    # --- Handle Quick Reply Domain Selection (Explore Projects, Find People, Advise) ---
    lower_user_query = user_query.lower()
    if lower_user_query in domain_selection_quick_replies and action == 'select_domain':
        selected_domain_name = domain_selection_quick_replies[lower_user_query]
        session['selected_domain'] = selected_domain_name # Store the selected domain in session
        session['input_enabled'] = True # Enable input for subsequent queries in this domain

        # Get a natural language explanation of the schema for the selected domain
        # We use a dummy user_input for `get_agent_response` here, as the real intent is 'force_schema_explanation'
        domain_schema_overview = get_agent_response(
            user_input="Explain what information you have in this domain.", # A generic prompt for schema explanation
            selected_domain=selected_domain_name,
            skip_intent_classification=True, # Prevent LLM from trying to classify this internal prompt
            force_schema_explanation=True # Flag to tell agent.py to just explain the schema
        )

        response = {
            "response": f"You've selected **{selected_domain_name}**. Here's an overview of the information I can help you with in this area: {domain_schema_overview}\n\nNow, please type your question about {selected_domain_name}.",
            "quick_replies": [], # No quick replies after domain selection
            "input_enabled": True # Signal frontend to enable input
        }
        return jsonify(response)

    # --- Handle "Chat Groups" (This is now a regular conversational query within 'Advise' domain) ---
    if lower_user_query == "chat groups" and action == 'chat': # 'action' will be 'chat' because it's sent like a normal message
        session['selected_domain'] = "Advise" # Force "Advise" domain for chat groups
        session['input_enabled'] = True # Enable input after this conversational start

        bot_response = get_agent_response(
            user_query,
            selected_domain="Advise", # Pass the forced domain
            skip_intent_classification=False # Let LLM classify as CONVERSATION
        )
        response = {
            "response": bot_response,
            "quick_replies": [],
            "input_enabled": True
        }
        return jsonify(response)


    # --- Handle Regular Chat Queries (after a domain has been selected or chat groups clicked) ---
    current_domain = session.get('selected_domain')
    input_is_enabled = session.get('input_enabled', False) # Get current input state from session

    # If no domain chosen yet and user tries to type (or action isn't 'select_domain')
    if not current_domain and not input_is_enabled:
        response = {
            "response": "Please select one of the options (Explore Projects, Find People, Advise, or Chat Groups) to begin interaction.",
            "quick_replies": ["Explore Projects", "Find People", "Advise", "Chat Groups"],
            "input_enabled": False # Keep input disabled
        }
        return jsonify(response)

    try:
        # For regular user queries, use the domain stored in the session
        # and let agent.py classify the intent normally.
        bot_response = get_agent_response(
            user_query,
            selected_domain=current_domain,
            skip_intent_classification=False,
            force_schema_explanation=False # Not forcing schema explanation for regular queries
        )
        response = {
            "response": bot_response,
            "quick_replies": [], # Clear quick replies for ongoing chat
            "input_enabled": True # Keep input enabled
        }
        return jsonify(response)
    except Exception as e:
        print(f"Error processing chatbot request: {e}")
        return jsonify({"response": "I encountered an internal error. Please try again later."}), 500

if __name__ == '__main__':
    # Make sure Flask's secret key is set up for sessions
    if not os.getenv("FLASK_SECRET_KEY"):
        print("WARNING: FLASK_SECRET_KEY environment variable not set. Using a temporary key.")
        print("For production, set a strong, persistent FLASK_SECRET_KEY.")
    app.run(debug=True)