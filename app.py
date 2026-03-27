"""
app.py - RetailMind Product Intelligence Agent — Streamlit Application
======================================================================
Main Streamlit UI with:
- Daily Briefing on startup
- Chat interface with conversation memory
- Sidebar with category filter and catalog summary
- LLM-powered Router Pattern for intent classification
- All 6 tools callable by the agent
"""

import streamlit as st
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

# Local imports
from tools import (
    search_products, 
    get_inventory_health, 
    get_pricing_analysis,
    get_review_insights, 
    get_category_performance, 
    generate_restock_alert,
    products_df
)
from router import classify_intent, resolve_product_id_from_name
from daily_briefing import generate_daily_briefing, get_catalog_summary

load_dotenv()

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="RetailMind — Product Intelligence Agent",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "briefing_shown" not in st.session_state:
    st.session_state.briefing_shown = False

if "selected_category" not in st.session_state:
    st.session_state.selected_category = "All"

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.title("🛍️ RetailMind Agent")
    st.markdown("*AI-Powered Product Intelligence for StyleCraft*")
    st.markdown("---")
    
    # Category filter
    st.subheader("🏷️ Category Filter")
    category_options = ["All", "Tops", "Dresses", "Bottoms", "Outerwear", "Accessories"]
    selected_category = st.selectbox(
        "Scope your analysis:",
        category_options,
        index=category_options.index(st.session_state.selected_category),
        key="category_select"
    )
    
    # Update category and re-trigger briefing if changed
    if selected_category != st.session_state.selected_category:
        st.session_state.selected_category = selected_category
        st.session_state.briefing_shown = False
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    
    # Catalog Summary Panel — Always Visible
    st.subheader("📊 Catalog Summary")
    summary = get_catalog_summary(st.session_state.selected_category)
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total SKUs", summary["total_skus"])
        st.metric("Avg Margin %", f"{summary['avg_margin']}%")
    with col2:
        st.metric("🔴 Critical Stock", summary["critical_stock"])
        st.metric("Avg Rating", f"{summary['avg_rating']}/5")
    
    st.markdown("---")
    
    # Clear Chat Button
    if st.button("🔄 Clear Chat & Refresh Briefing", use_container_width=True):
        st.session_state.messages = []
        st.session_state.briefing_shown = False
        st.rerun()
    
    st.markdown("---")
    st.caption("Built with LangChain + Gemini 2.0 Flash")
    st.caption("RetailMind Analytics © 2025")


# ============================================================
# MAIN AREA — HEADER
# ============================================================
st.title("🛍️ RetailMind Product Intelligence Agent")
st.caption("Ask me anything about StyleCraft's product catalog — inventory, pricing, reviews, or general catalog queries.")

# ============================================================
# DAILY BRIEFING — Auto-generate on startup
# ============================================================
if not st.session_state.briefing_shown:
    with st.spinner("🔍 Scanning catalog and generating Daily Briefing..."):
        briefing = generate_daily_briefing(st.session_state.selected_category)
    
    # Add briefing as the first assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": briefing
    })
    st.session_state.briefing_shown = True

# ============================================================
# DISPLAY CONVERSATION HISTORY
# ============================================================
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ============================================================
# AGENT HANDLER — Process user queries
# ============================================================
def handle_user_query(user_input: str) -> str:
    """
    Main agent handler that:
    1. Uses the LLM Router to classify intent
    2. Dispatches to the appropriate tool
    3. Generates a natural language response
    """
    
    # Build conversation history for context
    conversation_history = ""
    recent_messages = st.session_state.messages[-6:]  # Last 3 turns for memory
    for msg in recent_messages:
        if msg["role"] == "user":
            conversation_history += f"User: {msg['content']}\n"
        else:
            # Truncate long assistant messages for context
            content = msg['content'][:500] if len(msg['content']) > 500 else msg['content']
            conversation_history += f"Assistant: {content}\n"
    
    # Step 1: Classify intent using LLM Router
    classification = classify_intent(user_input, conversation_history)
    intent = classification["intent"]
    product_id = classification["product_id"]
    category = classification["category"] or st.session_state.selected_category
    query_text = classification["query_text"] or user_input
    threshold_days = classification["threshold_days"]
    
    # Step 2: If product is mentioned by name but no ID, try to resolve
    if not product_id and intent in ["INVENTORY", "PRICING", "REVIEWS"]:
        product_id = resolve_product_id_from_name(user_input)
    
    # Step 3: Dispatch to the right tool based on intent
    tool_result = ""
    
    if intent == "INVENTORY":
        if product_id:
            tool_result = get_inventory_health.invoke({"product_id": product_id})
        else:
            tool_result = generate_restock_alert.invoke({"threshold_days": threshold_days})
    
    elif intent == "PRICING":
        if product_id:
            tool_result = get_pricing_analysis.invoke({"product_id": product_id})
        else:
            # If no specific product, show category-level or all products pricing
            # Find lowest margin products
            from tools import products_df as pdf
            if category and category.lower() != "all":
                subset = pdf[pdf["category"].str.lower() == category.lower()]
            else:
                subset = pdf
            
            worst_margins = subset.nsmallest(5, "gross_margin_pct")
            lines = ["**Products with Lowest Margins:**\n"]
            for _, row in worst_margins.iterrows():
                flag = "🚨" if row["gross_margin_pct"] < 20 else ("⚠️" if row["gross_margin_pct"] < 25 else "")
                lines.append(
                    f"• {flag} {row['product_id']} - {row['product_name']}: "
                    f"Margin {row['gross_margin_pct']}% (₹{row['price']} / ₹{row['cost']})"
                )
            tool_result = "\n".join(lines)
    
    elif intent == "REVIEWS":
        if product_id:
            tool_result = get_review_insights.invoke({"product_id": product_id})
        else:
            tool_result = "Please specify a product ID or name to get review insights. For example: 'What are reviews for SC001?' or 'What do customers say about the Velvet Party Dress?'"
    
    elif intent == "CATALOG":
        if category and category.lower() != "all":
            tool_result = get_category_performance.invoke({"category": category})
        elif query_text and query_text != user_input:
            tool_result = search_products.invoke({"query": query_text, "category": category if category != "All" else None})
        else:
            tool_result = search_products.invoke({"query": query_text, "category": None})
    
    elif intent == "GENERAL":
        # Use LLM to respond naturally, with conversation context
        try:
            llm = ChatGoogleGenerativeAI(
                model="gemini-2.0-flash",
                temperature=0.7,  # Higher temperature for conversational responses
                max_output_tokens=500
            )
            
            system_msg = """You are RetailMind's AI Product Intelligence Assistant for StyleCraft, a D2C fashion brand.
You help Priya (the product manager) understand catalog data, inventory, pricing, and customer sentiment.
Be friendly, professional, and concise. If the user's question relates to catalog data, suggest they ask 
specific questions about inventory, pricing, reviews, or products.

You have access to data about 30 products across 5 categories: Tops, Dresses, Bottoms, Outerwear, and Accessories.
If you need context from prior conversation, use it to answer follow-up questions."""
            
            context_msg = f"Conversation so far:\n{conversation_history}\n\nUser's current message: {user_input}"
            
            response = llm.invoke([
                SystemMessage(content=system_msg),
                HumanMessage(content=context_msg)
            ])
            return response.content
        except Exception as e:
            return f"Hello! I'm RetailMind's Product Intelligence Agent. I can help you with:\n\n• 📦 **Inventory** — Stock levels, stockout alerts, restock needs\n• 💰 **Pricing** — Margins, price positioning, profitability\n• ⭐ **Reviews** — Customer feedback, sentiment analysis\n• 🛍️ **Catalog** — Product search, category performance\n\nWhat would you like to know?"
    
    # Step 4: Generate a polished response using LLM with tool output
    if tool_result:
        try:
            llm = ChatGoogleGenerativeAI(
                model="gemini-2.0-flash",
                temperature=0.4,  # Moderate temperature - factual but natural
                max_output_tokens=800,
                top_p=0.8
            )
            
            synthesis_prompt = f"""You are RetailMind's AI Product Intelligence Assistant. 
Based on the tool output below, provide a clear, well-formatted response to the user's question.

User's question: {user_input}
Intent classified as: {intent}

Tool output:
{tool_result}

Rules:
- Keep the formatting (bold, bullet points) from the tool output
- Add a brief actionable insight or recommendation at the end if relevant
- Be concise but thorough
- Use emojis sparingly for visual clarity
- If the data shows critical issues, emphasize them
- Do NOT make up data - only use what's provided in the tool output"""
            
            response = llm.invoke([
                SystemMessage(content="You are a helpful retail analytics assistant. Format responses in clean markdown."),
                HumanMessage(content=synthesis_prompt)
            ])
            return response.content
        except Exception:
            # Fallback: return raw tool output
            return tool_result
    
    return "I couldn't process that query. Please try asking about inventory, pricing, reviews, or catalog information."


# ============================================================
# CHAT INPUT
# ============================================================
if user_input := st.chat_input("Ask about inventory, pricing, reviews, or catalog..."):
    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🤔 Analyzing..."):
            response = handle_user_query(user_input)
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})