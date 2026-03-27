"""
router.py - LLM-Based Intent Router for RetailMind Agent
=========================================================
Implements the Router Pattern using LLM-based intent classification.
The router classifies each user query into one of 5 intents and 
dispatches to the appropriate tool handler.

NO keyword/regex matching - all classification is done by the LLM.
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()


def classify_intent(user_query: str, conversation_history: str = "") -> dict:
    """
    Uses Gemini LLM to classify user intent into one of 5 routes.
    Returns a dict with 'intent' and 'entities' (extracted product_id, category, etc.)
    
    This is the core router function - it uses LLM reasoning, NOT keyword matching,
    to determine the right handler for each query.
    """
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=0.0,  # Zero temperature for deterministic classification
        max_output_tokens=200,
        top_p=0.1  # Low top_p for more focused/deterministic output
    )
    
    # System prompt carefully crafted for accurate intent classification
    system_prompt = """You are an intent classification engine for a retail product intelligence system.

Your job is to classify the user's query into EXACTLY ONE of these 5 intents:

1. **INVENTORY** - Questions about stock levels, stockout risk, restock needs, how long inventory will last, which items are running low, reorder alerts.
2. **PRICING** - Questions about margins, pricing tiers, profitability, cost efficiency, gross margin, which products are overpriced/underpriced, pricing strategy.
3. **REVIEWS** - Questions about customer feedback, ratings, complaints, what customers are saying, sentiment, review analysis, customer satisfaction.
4. **CATALOG** - Questions about product search, finding products, category overviews, top performers, broad catalog discovery, what products exist, browsing.
5. **GENERAL** - Greetings, meta questions about the agent itself, general retail knowledge, questions not related to the data, thank you messages, or anything that doesn't fit the above 4 categories.

You must also extract any relevant entities:
- product_id: If the user mentions a specific product ID like SC001, SC020, etc.
- category: If the user mentions a category like Tops, Dresses, Bottoms, Outerwear, Accessories.
- query_text: The core search text if it's a catalog search.
- threshold_days: If they mention a specific number of days for inventory alerts.

RESPOND IN EXACTLY THIS FORMAT (nothing else):
INTENT: [one of INVENTORY/PRICING/REVIEWS/CATALOG/GENERAL]
PRODUCT_ID: [product_id or NONE]
CATEGORY: [category or NONE]
QUERY_TEXT: [search text or NONE]
THRESHOLD_DAYS: [number or NONE]

IMPORTANT RULES:
- If the user asks about a specific product's stock → INVENTORY
- If the user asks "how is product X doing" → CATALOG (general product info)
- If the user asks "what are customers saying about X" → REVIEWS
- If the user says "what's the margin on X" → PRICING
- If the user asks "show me all dresses" → CATALOG
- If the user asks "which products need restocking" → INVENTORY
- If the user says "hello" or "thanks" → GENERAL
- When a user references a product by name (not ID), still try to extract relevant intent but put NONE for PRODUCT_ID"""

    # Include conversation history for context-aware routing
    human_msg = user_query
    if conversation_history:
        human_msg = f"Previous conversation context:\n{conversation_history}\n\nCurrent query: {user_query}"
    
    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_msg)
    ])
    
    # Parse the response
    result = {
        "intent": "GENERAL",
        "product_id": None,
        "category": None,
        "query_text": None,
        "threshold_days": 7
    }
    
    try:
        lines = response.content.strip().split("\n")
        for line in lines:
            line = line.strip()
            if line.startswith("INTENT:"):
                intent = line.replace("INTENT:", "").strip().upper()
                if intent in ["INVENTORY", "PRICING", "REVIEWS", "CATALOG", "GENERAL"]:
                    result["intent"] = intent
            elif line.startswith("PRODUCT_ID:"):
                val = line.replace("PRODUCT_ID:", "").strip()
                if val.upper() != "NONE" and val != "":
                    result["product_id"] = val.upper()
            elif line.startswith("CATEGORY:"):
                val = line.replace("CATEGORY:", "").strip()
                if val.upper() != "NONE" and val != "":
                    result["category"] = val.title()
            elif line.startswith("QUERY_TEXT:"):
                val = line.replace("QUERY_TEXT:", "").strip()
                if val.upper() != "NONE" and val != "":
                    result["query_text"] = val
            elif line.startswith("THRESHOLD_DAYS:"):
                val = line.replace("THRESHOLD_DAYS:", "").strip()
                if val.upper() != "NONE" and val != "":
                    try:
                        result["threshold_days"] = int(val)
                    except ValueError:
                        pass
    except Exception:
        pass  # Fall back to defaults
    
    return result


def resolve_product_id_from_name(query: str) -> str:
    """
    Helper function to find a product_id when user mentions a product by name.
    Uses simple string matching against the products dataframe.
    """
    from tools import products_df
    
    query_lower = query.lower()
    for _, row in products_df.iterrows():
        if row["product_name"].lower() in query_lower or query_lower in row["product_name"].lower():
            return row["product_id"]
    
    # Try partial matching with individual words
    words = [w for w in query_lower.split() if len(w) > 3]
    best_match = None
    best_score = 0
    for _, row in products_df.iterrows():
        name_lower = row["product_name"].lower()
        score = sum(1 for w in words if w in name_lower)
        if score > best_score:
            best_score = score
            best_match = row["product_id"]
    
    return best_match if best_score > 0 else None