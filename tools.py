"""
tools.py - RetailMind Product Intelligence Agent Tools
======================================================
Contains all 6 tool functions callable by the LLM agent.
Each tool is decorated with @tool for LangChain integration.
"""

import pandas as pd
import os
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# DATA LOADING - Load both CSVs once at module level for efficiency
# ============================================================
PRODUCTS_PATH = os.path.join(os.path.dirname(__file__), "Set-B retailmind_products.csv")
REVIEWS_PATH = os.path.join(os.path.dirname(__file__), "Set-B retailmind_reviews.csv")

products_df = pd.read_csv(PRODUCTS_PATH)
reviews_df = pd.read_csv(REVIEWS_PATH)

# Pre-compute derived columns
products_df["gross_margin_pct"] = ((products_df["price"] - products_df["cost"]) / products_df["price"] * 100).round(2)
products_df["days_to_stockout"] = (products_df["stock_quantity"] / products_df["avg_daily_sales"].replace(0, float('inf'))).round(1)
products_df["estimated_daily_revenue"] = (products_df["price"] * products_df["avg_daily_sales"]).round(2)


# ============================================================
# TOOL 1: search_products
# ============================================================
@tool
def search_products(query: str, category: str = None) -> str:
    """
    Searches and returns matching products from the catalog based on a text query
    and optional category filter. Returns product ID, name, category, price, stock, and rating.
    Use this tool when the user asks about finding products, browsing the catalog,
    or wants to know what products exist.
    
    Args:
        query: A text search query to match against product names (e.g., 'dress', 'winter', 'jeans')
        category: Optional category filter - one of 'Tops', 'Dresses', 'Bottoms', 'Outerwear', 'Accessories'
    """
    df = products_df.copy()
    
    # Apply category filter if provided
    if category and category.lower() != "all" and category.lower() != "none":
        df = df[df["category"].str.lower() == category.lower()]
    
    # String matching on product_name - case insensitive
    query_lower = query.lower()
    # Search across product_name and category
    mask = (
        df["product_name"].str.lower().str.contains(query_lower, na=False) |
        df["category"].str.lower().str.contains(query_lower, na=False) |
        df["product_id"].str.lower().str.contains(query_lower, na=False)
    )
    results = df[mask]
    
    # If no matches found with strict matching, try splitting query into words
    if results.empty:
        words = query_lower.split()
        for word in words:
            if len(word) > 2:  # Skip very short words
                word_mask = (
                    df["product_name"].str.lower().str.contains(word, na=False) |
                    df["category"].str.lower().str.contains(word, na=False)
                )
                results = pd.concat([results, df[word_mask]]).drop_duplicates()
    
    # If still no results, return all products (or filtered by category)
    if results.empty:
        results = df.head(5)
        prefix = "No exact matches found. Here are some products"
    else:
        prefix = f"Found {len(results)} matching product(s)"
    
    # Return top 5 matches
    results = results.head(5)
    
    output_lines = [prefix + ":\n"]
    for _, row in results.iterrows():
        output_lines.append(
            f"• **{row['product_id']}** - {row['product_name']} | "
            f"Category: {row['category']} | Price: ₹{row['price']} | "
            f"Stock: {row['stock_quantity']} units | Rating: {row['avg_rating']}/5 | "
            f"Daily Sales: {row['avg_daily_sales']} units/day"
        )
    
    return "\n".join(output_lines)


# ============================================================
# TOOL 2: get_inventory_health
# ============================================================
@tool
def get_inventory_health(product_id: str) -> str:
    """
    Returns detailed inventory health status for a specific product including
    current stock, average daily sales, estimated days to stockout, and a status flag.
    Status flags: CRITICAL (<7 days), LOW (7-14 days), HEALTHY (>14 days).
    Use this tool when the user asks about stock levels, stockout risk, inventory status,
    or how long a product's inventory will last.
    
    Args:
        product_id: The product ID to check (e.g., 'SC001', 'SC020')
    """
    product_id = product_id.strip().upper()
    product = products_df[products_df["product_id"] == product_id]
    
    if product.empty:
        return f"❌ Product '{product_id}' not found in catalog. Valid IDs range from SC001 to SC030."
    
    row = product.iloc[0]
    stock = row["stock_quantity"]
    daily_sales = row["avg_daily_sales"]
    reorder_level = row["reorder_level"]
    
    # Calculate days to stockout (handle zero sales)
    if daily_sales == 0:
        days_to_stockout = float('inf')
        status = "🟢 HEALTHY"
        days_display = "∞ (no sales recorded)"
    else:
        days_to_stockout = round(stock / daily_sales, 1)
        if days_to_stockout < 7:
            status = "🔴 CRITICAL"
        elif days_to_stockout <= 14:
            status = "🟡 LOW"
        else:
            status = "🟢 HEALTHY"
        days_display = f"{days_to_stockout} days"
    
    # Check if below reorder level
    below_reorder = "⚠️ YES - Reorder immediately!" if stock <= reorder_level else "No"
    
    return (
        f"**Inventory Health Report: {row['product_name']} ({product_id})**\n\n"
        f"• Current Stock: **{stock} units**\n"
        f"• Average Daily Sales: **{daily_sales} units/day**\n"
        f"• Estimated Days to Stockout: **{days_display}**\n"
        f"• Status: **{status}**\n"
        f"• Reorder Level: {reorder_level} units\n"
        f"• Below Reorder Level: {below_reorder}\n"
        f"• Return Rate: {row['return_rate']*100:.0f}%"
    )


# ============================================================
# TOOL 3: get_pricing_analysis
# ============================================================
@tool
def get_pricing_analysis(product_id: str) -> str:
    """
    Returns pricing intelligence for a specific product including gross margin percentage,
    price positioning relative to category average (Premium/Mid-Range/Budget), 
    and a flag if margin is below 20%.
    Use this tool when the user asks about margins, pricing, profitability, cost analysis,
    or pricing strategy for a product.
    
    Args:
        product_id: The product ID to analyze (e.g., 'SC001', 'SC020')
    """
    product_id = product_id.strip().upper()
    product = products_df[products_df["product_id"] == product_id]
    
    if product.empty:
        return f"❌ Product '{product_id}' not found in catalog. Valid IDs range from SC001 to SC030."
    
    row = product.iloc[0]
    price = row["price"]
    cost = row["cost"]
    category = row["category"]
    
    # Gross margin calculation
    gross_margin = round((price - cost) / price * 100, 2)
    
    # Category average price for positioning
    category_avg = products_df[products_df["category"] == category]["price"].mean()
    category_avg = round(category_avg, 2)
    
    # Price positioning
    if price > category_avg * 1.2:
        positioning = "💎 Premium (>20% above category average)"
    elif price < category_avg * 0.8:
        positioning = "💰 Budget (<20% below category average)"
    else:
        positioning = "⚖️ Mid-Range (within 20% of category average)"
    
    # Margin flag
    if gross_margin < 20:
        margin_flag = "🚨 WARNING: Margin below 20%! Consider price increase or cost reduction."
    elif gross_margin < 25:
        margin_flag = "⚠️ CAUTION: Margin below 25%. Monitor closely."
    else:
        margin_flag = "✅ Healthy margin."
    
    # Revenue metrics
    daily_revenue = round(price * row["avg_daily_sales"], 2)
    daily_profit = round((price - cost) * row["avg_daily_sales"], 2)
    
    return (
        f"**Pricing Analysis: {row['product_name']} ({product_id})**\n\n"
        f"• Selling Price: **₹{price}**\n"
        f"• Cost (COGS): **₹{cost}**\n"
        f"• Gross Margin: **{gross_margin}%**\n"
        f"• {margin_flag}\n"
        f"• Category: {category}\n"
        f"• Category Avg Price: ₹{category_avg}\n"
        f"• Price Positioning: {positioning}\n"
        f"• Est. Daily Revenue: ₹{daily_revenue}\n"
        f"• Est. Daily Profit: ₹{daily_profit}"
    )


# ============================================================
# TOOL 4: get_review_insights
# ============================================================
@tool
def get_review_insights(product_id: str) -> str:
    """
    Uses an LLM to summarize customer reviews for a given product. Returns average rating,
    total reviews found, a 2-sentence sentiment summary, and top 2 recurring themes
    (positive and negative).
    Use this tool when the user asks about customer feedback, ratings, complaints,
    what customers are saying, or sentiment about a product.
    
    Args:
        product_id: The product ID to get review insights for (e.g., 'SC001', 'SC011')
    """
    product_id = product_id.strip().upper()
    
    # Get product info
    product = products_df[products_df["product_id"] == product_id]
    if product.empty:
        return f"❌ Product '{product_id}' not found in catalog."
    
    product_name = product.iloc[0]["product_name"]
    catalog_avg_rating = product.iloc[0]["avg_rating"]
    catalog_review_count = product.iloc[0]["review_count"]
    
    # Filter reviews for this product
    product_reviews = reviews_df[reviews_df["product_id"] == product_id]
    
    if product_reviews.empty:
        return (
            f"**Review Insights: {product_name} ({product_id})**\n\n"
            f"No detailed reviews found in the reviews dataset.\n"
            f"Catalog stats: Avg Rating: {catalog_avg_rating}/5 | Total Reviews: {catalog_review_count}"
        )
    
    # Calculate stats from available reviews
    avg_rating = round(product_reviews["rating"].mean(), 2)
    num_reviews = len(product_reviews)
    verified_count = product_reviews["verified_purchase"].sum()
    total_helpful = product_reviews["helpful_votes"].sum()
    
    # Concatenate review texts for LLM summarization
    review_texts = ""
    for _, rev in product_reviews.iterrows():
        review_texts += f"- Rating: {rev['rating']}/5 | Title: {rev['review_title']} | Review: {rev['review_text']}\n"
    
    # Use LLM to summarize
    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            temperature=0.3,  # Low temperature for factual summarization
            max_output_tokens=300
        )
        
        summary_prompt = f"""You are a product review analyst. Analyze these customer reviews for "{product_name}" and provide:

1. A 2-sentence sentiment summary capturing the overall customer feeling.
2. Top 2 POSITIVE themes (what customers love).
3. Top 2 NEGATIVE themes (what customers complain about). If no negatives, say "No significant complaints."

Reviews:
{review_texts}

Format your response EXACTLY as:
SENTIMENT: [2-sentence summary]
POSITIVE THEMES: 1) [theme1] 2) [theme2]
NEGATIVE THEMES: 1) [theme1] 2) [theme2]"""
        
        llm_response = llm.invoke(summary_prompt)
        summary = llm_response.content
    except Exception as e:
        summary = f"(LLM summarization unavailable: {str(e)})\nManual review analysis needed."
    
    return (
        f"**Review Insights: {product_name} ({product_id})**\n\n"
        f"• Average Rating (from reviews): **{avg_rating}/5**\n"
        f"• Reviews Analyzed: **{num_reviews}**\n"
        f"• Verified Purchases: {verified_count}/{num_reviews}\n"
        f"• Total Helpful Votes: {total_helpful}\n"
        f"• Catalog Rating: {catalog_avg_rating}/5 ({catalog_review_count} total reviews)\n\n"
        f"**LLM Analysis:**\n{summary}"
    )


# ============================================================
# TOOL 5: get_category_performance
# ============================================================
@tool
def get_category_performance(category: str) -> str:
    """
    Returns aggregated category-level metrics including total SKUs, average rating,
    average margin %, total stock units, number of low/critical stock items,
    and the top 3 revenue-generating products.
    Use this tool when the user asks about category overviews, category performance,
    how a category is doing, or wants to compare categories.
    
    Args:
        category: The product category - one of 'Tops', 'Dresses', 'Bottoms', 'Outerwear', 'Accessories', or 'All'
    """
    category = category.strip().title()
    
    if category.lower() == "all":
        cat_df = products_df.copy()
        cat_label = "All Categories"
    else:
        cat_df = products_df[products_df["category"].str.lower() == category.lower()]
        cat_label = category
    
    if cat_df.empty:
        return f"❌ Category '{category}' not found. Valid categories: Tops, Dresses, Bottoms, Outerwear, Accessories, All"
    
    # Aggregated metrics
    total_skus = len(cat_df)
    avg_rating = round(cat_df["avg_rating"].mean(), 2)
    avg_margin = round(cat_df["gross_margin_pct"].mean(), 2)
    total_stock = int(cat_df["stock_quantity"].sum())
    total_review_count = int(cat_df["review_count"].sum())
    avg_return_rate = round(cat_df["return_rate"].mean() * 100, 1)
    
    # Low/Critical stock items
    critical_items = cat_df[cat_df["days_to_stockout"] < 7]
    low_items = cat_df[(cat_df["days_to_stockout"] >= 7) & (cat_df["days_to_stockout"] <= 14)]
    
    # Top 3 revenue-generating products
    cat_df_sorted = cat_df.sort_values("estimated_daily_revenue", ascending=False)
    top3 = cat_df_sorted.head(3)
    
    top3_lines = []
    for _, row in top3.iterrows():
        top3_lines.append(
            f"  {row['product_id']} - {row['product_name']} | "
            f"₹{row['estimated_daily_revenue']}/day | "
            f"Margin: {row['gross_margin_pct']}%"
        )
    
    # Critical items list
    critical_list = ""
    if not critical_items.empty:
        for _, row in critical_items.iterrows():
            critical_list += f"\n  🔴 {row['product_id']} - {row['product_name']}: {row['days_to_stockout']} days left"
    
    return (
        f"**Category Performance: {cat_label}**\n\n"
        f"• Total SKUs: **{total_skus}**\n"
        f"• Average Rating: **{avg_rating}/5**\n"
        f"• Average Gross Margin: **{avg_margin}%**\n"
        f"• Total Stock: **{total_stock} units**\n"
        f"• Total Reviews: {total_review_count}\n"
        f"• Avg Return Rate: {avg_return_rate}%\n"
        f"• 🔴 Critical Stock Items (<7 days): **{len(critical_items)}**\n"
        f"• 🟡 Low Stock Items (7-14 days): **{len(low_items)}**\n"
        f"{critical_list}\n\n"
        f"**Top 3 Revenue Generators:**\n" + "\n".join(top3_lines)
    )


# ============================================================
# TOOL 6: generate_restock_alert
# ============================================================
@tool
def generate_restock_alert(threshold_days: int = 7) -> str:
    """
    Scans ALL products and returns a list of products at risk of stockout within
    the specified number of days, sorted by urgency (fewest days remaining first).
    Also includes estimated revenue at risk.
    Use this tool when the user asks about restock needs, stockout alerts, which products
    need restocking, or urgent inventory issues.
    
    Args:
        threshold_days: Number of days threshold to check stockout risk (default: 7)
    """
    df = products_df.copy()
    
    # Filter products at risk
    at_risk = df[df["days_to_stockout"] <= threshold_days].sort_values("days_to_stockout")
    
    if at_risk.empty:
        return f"✅ No products at risk of stockout within {threshold_days} days. All inventory levels are healthy."
    
    output_lines = [
        f"**🚨 RESTOCK ALERT: {len(at_risk)} product(s) at risk of stockout within {threshold_days} days**\n"
    ]
    
    total_revenue_at_risk = 0
    
    for rank, (_, row) in enumerate(at_risk.iterrows(), 1):
        # Revenue at risk = price × avg_daily_sales × days remaining
        # (what we'd lose if we can't sell after stockout)
        revenue_at_risk = round(row["price"] * row["avg_daily_sales"] * threshold_days, 2)
        total_revenue_at_risk += revenue_at_risk
        
        # Status emoji
        if row["days_to_stockout"] < 2:
            urgency = "🔴🔴 IMMINENT"
        elif row["days_to_stockout"] < 5:
            urgency = "🔴 URGENT"
        else:
            urgency = "🟡 WARNING"
        
        output_lines.append(
            f"{rank}. **{row['product_name']}** ({row['product_id']}) — {urgency}\n"
            f"   Stock: {row['stock_quantity']} units | "
            f"Daily Sales: {row['avg_daily_sales']}/day | "
            f"Days Left: **{row['days_to_stockout']}** | "
            f"Revenue at Risk: ₹{revenue_at_risk:,.0f}"
        )
    
    output_lines.append(f"\n**💰 Total Revenue at Risk: ₹{total_revenue_at_risk:,.0f}**")
    
    return "\n".join(output_lines)