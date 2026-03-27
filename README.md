# 🛍️ RetailMind Product Intelligence Agent

AI-powered product intelligence agent for StyleCraft, a D2C fashion brand. Built for the Building AI Agents Mid-Term Examination.

## 🏗️ Architecture

This agent uses a **Router Pattern** with LLM-based intent classification (Gemini 2.0 Flash) to route user queries to 6 specialized tools:

### Tools:
1. `search_products` - Catalog search with text matching and category filtering
2. `get_inventory_health` - Stock levels, days to stockout, status flags
3. `get_pricing_analysis` - Gross margin, price positioning, margin alerts
4. `get_review_insights` - LLM-summarized customer review analysis
5. `get_category_performance` - Aggregated category-level metrics
6. `generate_restock_alert` - Urgent stockout risk scanner

### Key Features:
- **Daily Briefing** auto-generated on startup (critical stock, worst-rated product, pricing flag)
- **Multi-turn conversation memory** for drill-down analysis
- **LLM-powered routing** (no keyword matching)
- **Category-scoped analysis** via sidebar filter
- **Always-visible catalog summary** panel

## 🚀 Setup Instructions

### 1. Clone the repo
```bash
git clone https://github.com/pranavvermaugdsai2029-commits/RetailMindAnalytics_PranavVerma.git
cd retailmind-agent
