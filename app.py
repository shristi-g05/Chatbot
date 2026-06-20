import streamlit as st
from chatbot import FAQChatbot

# Set up page configurations
st.set_page_config(
    page_title="ApexCart AI FAQ Support",
    page_icon="💬",
    layout="centered"
)

# Load the Chatbot resources (cached so it only loads once at startup)
@st.cache_resource
def get_chatbot():
    return FAQChatbot('faq_data.csv')

try:
    chatbot = get_chatbot()
except Exception as e:
    st.error(f"Failed to load chatbot data: {e}")
    st.stop()

# Inject modern styling and font enhancements
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    /* Font family overrides */
    html, body, [data-testid="stAppViewContainer"], .stApp {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Background adjustments */
    [data-testid="stAppViewContainer"] {
        background: radial-gradient(circle at top right, #171923, #0f111a);
    }

    /* Style the sidebar */
    [data-testid="stSidebar"] {
        background-color: #121420 !important;
        border-right: 1px solid #1f2336;
    }

    /* Custom styles for sample question buttons in sidebar */
    .stButton > button {
        text-align: left !important;
        justify-content: flex-start !important;
        background-color: #1a1d2e !important;
        color: #ccd1e4 !important;
        border: 1px solid #2c314d !important;
        border-radius: 10px !important;
        padding: 8px 12px !important;
        font-size: 0.88rem !important;
        width: 100% !important;
        transition: all 0.2s ease-in-out !important;
        white-space: normal !important;
        word-wrap: break-word !important;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #6c5ce7 0%, #5b4cc4 100%) !important;
        color: #ffffff !important;
        border-color: #8c7ae6 !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 4px 15px rgba(108, 92, 231, 0.3) !important;
    }
    
    /* Style helper cards */
    .stat-card {
        background-color: #1a1d2e;
        border: 1px solid #2c314d;
        padding: 12px;
        border-radius: 10px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Custom header banner
st.markdown("""
<div style="background: linear-gradient(135deg, #6c5ce7 0%, #a29bfe 100%); padding: 26px; border-radius: 16px; margin-bottom: 25px; box-shadow: 0 8px 32px 0 rgba(108, 92, 231, 0.15);">
    <h1 style="color: white; margin: 0; font-weight: 800; font-size: 2.2rem; letter-spacing: -0.5px;">🤖 ApexCart Support Agent</h1>
    <p style="color: #e0dcfc; margin: 6px 0 0 0; font-size: 1rem; font-weight: 300;">Instant, intelligent answers to your shipping, orders, returns, and account queries.</p>
</div>
""", unsafe_allow_html=True)

# Initialize Session State values
if 'messages' not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I am your ApexCart Support Chatbot. Ask me anything about our ordering system, payments, shipping rates, returns policies, or account credentials!",
            "score": 1.0,
            "matched_question": "Initial Greeting"
        }
    ]

# Sidebar Section
st.sidebar.markdown("<h2 style='font-weight: 800; color: #a29bfe;'>Settings & Tools</h2>", unsafe_allow_html=True)

# Similarity Threshold Slider
threshold = st.sidebar.slider(
    "Cosine Similarity Threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.4,
    step=0.05,
    help="Determines match strictness. Higher values require the query to be closer to a dataset question."
)
st.session_state.threshold = threshold

# Sample FAQ Helper Box
st.sidebar.markdown("---")
st.sidebar.markdown("<h3 style='font-weight: 600; font-size: 1.1rem; color: #ccd1e4;'>💡 Click to Ask a Sample Question</h3>", unsafe_allow_html=True)
sample_questions = [
    "How can I track my package?",
    "What payment options do you support?",
    "How long do refunds take?",
    "Can I update my delivery address?",
    "Do you offer student discounts?",
    "How do I delete my account?"
]

# Process Sample Questions
for q in sample_questions:
    if st.sidebar.button(q, key=f"btn_{q.replace(' ', '_').lower()}"):
        # Append User input
        st.session_state.messages.append({"role": "user", "content": q})
        
        # Calculate chatbot response
        ans, score, match = chatbot.get_best_response(q, threshold=threshold)
        
        # Append Bot response
        st.session_state.messages.append({
            "role": "assistant",
            "content": ans,
            "score": score,
            "matched_question": match
        })
        st.rerun()

# Clear Chat History Button
st.sidebar.markdown("---")
if st.sidebar.button("🗑️ Clear Chat logs", key="clear_chat_button"):
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I am your ApexCart Support Chatbot. Ask me anything about our ordering system, payments, shipping rates, returns policies, or account credentials!",
            "score": 1.0,
            "matched_question": "Initial Greeting"
        }
    ]
    st.rerun()

# Metadata Dashboard in Sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("<h3 style='font-weight: 600; font-size: 1.1rem; color: #ccd1e4;'>📊 Engine Details</h3>", unsafe_allow_html=True)
st.sidebar.markdown(f"""
<div class="stat-card">
    <div style="font-size: 0.85rem; color: #a4b0be; margin-bottom: 4px;"><b>FAQ Database Size:</b> {len(chatbot.df)} queries</div>
    <div style="font-size: 0.85rem; color: #a4b0be; margin-bottom: 4px;"><b>NLP Parser:</b> {'NLTK (WordNet)' if chatbot.preprocessor.use_nltk else 'Regex System (Fallback)'}</div>
    <div style="font-size: 0.85rem; color: #a4b0be;"><b>Model:</b> TF-IDF + Cosine Similarity</div>
</div>
""", unsafe_allow_html=True)

# Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        
        # Display match metadata for assistant responses (skipping greeting)
        if msg["role"] == "assistant" and msg["matched_question"] not in ["Initial Greeting", "No strong matches found.", "Error during calculation."]:
            score = msg["score"]
            matched_q = msg["matched_question"]
            
            if score >= threshold:
                # Beautiful purple match metadata tag
                meta_html = f"""
                <div style="display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 8px; font-size: 0.82rem; color: #a29bfe; background-color: #1c1d30; padding: 6px 12px; border-radius: 8px; border-left: 3px solid #6c5ce7; width: fit-content;">
                    <span>🎯 <strong>Similarity Match:</strong> {score*100:.1f}%</span>
                    <span style="color: #4a4e69;">|</span>
                    <span>🔍 <strong>Matched FAQ:</strong> "{matched_q}"</span>
                </div>
                """
            else:
                # Alert red fallback tag
                meta_html = f"""
                <div style="display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 8px; font-size: 0.82rem; color: #ff6b6b; background-color: #2b1f22; padding: 6px 12px; border-radius: 8px; border-left: 3px solid #ff4757; width: fit-content;">
                    <span>⚠️ <strong>Similarity Match:</strong> {score*100:.1f}% (Below Threshold: {threshold*100:.0f}%)</span>
                    <span style="color: #5d4648;">|</span>
                    <span>🔍 <strong>Closest FAQ:</strong> "{matched_q}"</span>
                </div>
                """
            st.markdown(meta_html, unsafe_allow_html=True)

# Standard chat input handler
if user_query := st.chat_input("Ask a question about ApexCart..."):
    # Render user query immediately
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    # Process through core AI matcher
    ans, score, match = chatbot.get_best_response(user_query, threshold=threshold)
    
    # Append assistant query to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": ans,
        "score": score,
        "matched_question": match
    })
    st.rerun()
