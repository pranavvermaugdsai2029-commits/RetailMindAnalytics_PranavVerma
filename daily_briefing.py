"""
daily_briefing.py - Daily Briefing Generator for RetailMind Agent
=================================================================
Generates a comprehensive daily briefing on startup that includes:
1. Top 3 critically low-stock products
2. Worst-rated product with reason
3. Pricing flag for lowest margin product
"""

import pandas as pd
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

PRODUCTS_PATH = os.path.join(os.path.dirname(__file__), "Set-B retailmind_products.csv")
REVIEWS_PATH = os.path.join(os.path.dirname(__file__), "Set-B retailmind_reviews.csv")


def generate_daily_briefing(category_filter: str = "All") -> str:
    """
    Generates the daily briefing that appears on app startup.
    Scans the entire catalog and surfaces the top 3 most urgent issues.
    
    Args:
        category_filter: Optional category to scope the briefing. "All" for entire catalog.
    
    Returns:
        Formatted markdown string with the daily briefing.
    """
    products_df = pd.read_csv(PRODUCTS_PATH)
    reviews_df = pd.read_csv(REVIEWS_PATH)
    
    # Pre-compute
    products_df["gross_margin_pct"] = ((products_df["price"] - products_df["cost"]) / products_df["price"] * 100).round(2)
    products_df["days_to_stockout"] = (products_df["stock_quantity"] / products_df["avg_daily_sales"].replace(0, float('inf'))).round(1)
    products_df["estimated_daily_revenue"] = (products_df["price"] * products_df["avg_daily_sales"]).round(2)
    
    # Apply category filter
    if category_filter and category_filter.lower() != "all":
        df = products_df[products_df["category"].str.lower() == category_filter.lower()].copy()
    else:
        df = products_df.copy()
    
    briefing_parts = []
    briefing_parts.append("# 📊 RetailMind Daily Briefing — StyleCraft Catalog\n")
    briefing_parts.append(f"*Scope: {category_filter if category_filter else 'All Categories'}*\n")
    briefing_parts.append("---\n")
    
    # ────────────────────────────────────────────
    # 1. TOP 3 CRITICALLY LOW-STOCK PRODUCTS
    # ────────────────────────────────────────────
    briefing_parts.append("## 🚨 1. Critical Inventory Alerts\n")
    
    low_stock = df.sort_values("days_to_stockout").head(3)
    
    if low_stock.empty:
        briefing_parts.append("No products in this scope.\n")
    else:
        for rank, (_, row) in enumerate(low_stock.iterrows(), 1):
            revenue_at_risk = round(row["price"] * row["avg_daily_sales"] * 7, 2)
            
            if row["days_to_stockout"] < 2:
                urgency_icon = "🔴🔴"
            elif row["days_to_stockout"] < 7:
                urgency_icon = "🔴"
            else:
                urgency_icon = "🟡"
            
            briefing_parts.append(
                f"**{rank}. {urgency_icon} {row['product_name']}** ({row['product_id']})\n"
                f"   - Stock: **{row['stock_quantity']} units** | Daily Sales: {row['avg_daily_sales']}/day\n"
                f"   - Days to Stockout: **{row['days_to_stockout']} days**\n"
                f"   - Revenue at Risk (7-day): **₹{revenue_at_risk:,.0f}**\n"
            )
    
    briefing_parts.append("---\n")
    
    # ────────────────────────────────────────────
    # 2. WORST-RATED PRODUCT
    # ────────────────────────────────────────────
    briefing_parts.append("## ⭐ 2. Lowest Rated Product\n")
    
    worst_rated = df.loc[df["avg_rating"].idxmin()]
    worst_id = worst_rated["product_id"]
    
    # Try to get review-based reason
    worst_reviews = reviews_df[reviews_df["product_id"] == worst_id]
    
    if not worst_reviews.empty:
        # Get the LLM to summarize why customers are unhappy
        try:
            review_texts = "\n".join(
                f"- {r['review_title']}: {r['review_text']}" 
                for _, r in worst_reviews.iterrows()
            )
            
            llm = ChatGoogleGenerativeAI(
                model="gemini-2.0-flash",
                temperature=0.2,
                max_output_tokens=100
            )
            
            reason_response = llm.invoke(
                f"In exactly ONE sentence, summarize why customers are unhappy with this product based on these reviews:\n{review_texts}"
            )
            unhappy_reason = reason_response.content.strip()
        except Exception:
            unhappy_reason = "Unable to generate summary. Check reviews manually."
    else:
        unhappy_reason = "No detailed reviews available for analysis."
    
    briefing_parts.append(
        f"**{worst_rated['product_name']}** ({worst_id}) — Rating: **{worst_rated['avg_rating']}/5** "
        f"({worst_rated['review_count']} reviews)\n"
        f"   - Return Rate: {worst_rated['return_rate']*100:.0f}%\n"
        f"   - Why customers are unhappy: *{unhappy_reason}*\n"
    )
    
    briefing_parts.append("---\n")
    
    # ────────────────────────────────────────────
    # 3. PRICING FLAG — LOWEST MARGIN PRODUCT
    # ────────────────────────────────────────────
    briefing_parts.append("## 💰 3. Pricing Alert\n")
    
    lowest_margin = df.loc[df["gross_margin_pct"].idxmin()]
    
    if lowest_margin["gross_margin_pct"] < 25:
        flag = "🚨" if lowest_margin["gross_margin_pct"] < 20 else "⚠️"
        briefing_parts.append(
            f"**{flag} {lowest_margin['product_name']}** ({lowest_margin['product_id']})\n"
            f"   - Gross Margin: **{lowest_margin['gross_margin_pct']}%** "
            f"(Price: ₹{lowest_margin['price']} | Cost: ₹{lowest_margin['cost']})\n"
            f"   - Suggested Action: Review pricing strategy. Consider a **₹{int(lowest_margin['price'] * 0.1)}** "
            f"price increase or negotiate lower COGS with supplier.\n"
        )
    else:
        briefing_parts.append(
            f"✅ All products have healthy margins (>25%). "
            f"Lowest is **{lowest_margin['product_name']}** at {lowest_margin['gross_margin_pct']}%.\n"
        )
    
    briefing_parts.append("---\n")
    briefing_parts.append("*💬 Ask me anything about inventory, pricing, reviews, or the catalog!*\n")
    
    return "\n".join(briefing_parts)


def get_catalog_summary(category_filter: str = "All") -> dict:
    """
    Returns a summary dict for the always-visible sidebar panel.
    """
    products_df = pd.read_csv(PRODUCTS_PATH)
    products_df["gross_margin_pct"] = ((products_df["price"] - products_df["cost"]) / products_df["price"] * 100).round(2)
    products_df["days_to_stockout"] = (products_df["stock_quantity"] / products_df["avg_daily_sales"].replace(0, float('inf'))).round(1)
    
    if category_filter and category_filter.lower() != "all":
        df = products_df[products_df["category"].str.lower() == category_filter.lower()]
    else:
        df = products_df
    
    return {
        "total_skus": len(df),
        "critical_stock": len(df[df["days_to_stockout"] < 7]),
        "avg_margin": round(df["gross_margin_pct"].mean(), 1),
        "avg_rating": round(df["avg_rating"].mean(), 2)
    }