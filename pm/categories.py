"""把两个平台各自的类别统一成同一套。

统一类别：sports、politics、crypto、economics、finance、weather、culture、science_tech、other。
"""
from __future__ import annotations

UNIFIED = ["sports", "politics", "crypto", "economics", "finance", "weather", "culture", "science_tech", "other"]

# Kalshi：类别在 series 上（GET /series 的 category 字段）
KALSHI_MAP = {
    "Sports": "sports",
    "Politics": "politics",
    "Elections": "politics",
    "Crypto": "crypto",
    "Economics": "economics",
    "Financials": "finance",
    "Commodities": "finance",
    "Companies": "finance",
    "Climate and Weather": "weather",
    "Entertainment": "culture",
    "Culture": "culture",
    "Mentions": "culture",
    "Social": "culture",
    "Science and Technology": "science_tech",
    "Health": "science_tech",
}

# Polymarket：新市场没有 category 字段，只有一串 tags。
# 按下面的顺序匹配，第一个命中的统一类别生效（先匹配含义最明确的）。
POLYMARKET_RULES = [
    ("sports", {"Sports", "Games", "Soccer", "Basketball", "NBA", "NFL", "NHL", "MLB", "Tennis", "Esports",
                "NCAA", "UFC", "Golf", "Cricket", "Formula 1", "Hockey", "Baseball", "Football", "MMA", "Boxing"}),
    ("weather", {"Weather", "Daily Temperature", "Highest temperature", "Climate", "Climate & Science"}),
    ("crypto", {"Crypto", "Crypto Prices", "Bitcoin", "Ethereum", "Solana", "XRP"}),
    ("economics", {"Economy", "Economics", "Fed", "Fed Rates", "Inflation", "Macro Indicators", "Jobs Report",
                   "Economic Policy", "GDP", "CPI"}),
    ("finance", {"Finance", "Equities", "Stocks", "Commodities", "Earnings", "Business", "IPOs", "Indicies",
                 "Indices", "Finance Updown", "Gold", "Oil", "Forex"}),
    ("politics", {"Politics", "Elections", "US Election", "Global Elections", "World Elections", "Geopolitics",
                  "Trump", "Midterms", "Congress", "World", "Middle East", "Foreign Policy", "Courts"}),
    ("culture", {"Culture", "Pop Culture", "Movies", "Music", "Mentions", "Celebrities", "Awards", "TV",
                 "Entertainment", "Tweets Markets", "Tweet Markets", "YouTube", "Gaming", "video games"}),
    ("science_tech", {"Tech", "AI", "Science", "Space", "Health", "OpenAI", "Big Tech"}),
]


def kalshi_category(series_category: str | None) -> str:
    return KALSHI_MAP.get(series_category or "", "other")


def polymarket_category(tags: str | list[str] | None) -> str:
    """tags 可以是列表，也可以是用 | 连接的字符串。"""
    if not tags:
        return "other"
    labels = set(tags.split("|")) if isinstance(tags, str) else set(tags)
    for name, keywords in POLYMARKET_RULES:
        if labels & keywords:
            return name
    return "other"
