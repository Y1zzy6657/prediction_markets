"""P4（第一步）：生成跨平台配对的候选，并把两边的结算规则原文拉下来供人工核对。

用法（在项目根目录，先跑完 01、02）：
    .venv/bin/python experiments/08_pair_candidates.py

做法：
  1. 选举：Kalshi 的 SENATE{州} / GOVPARTY{州} 系列 ↔ Polymarket 的
     "Will the Democrats/Republicans win the {州} Senate/governor race in 2026?"
  2. 国会控制权：CONTROLH / CONTROLS ↔ Polymarket 的 House / Senate 控制权市场
  3. 美联储议息：KXFEDDECISION 的 2026-10、2026-12 两次会议 ↔ Polymarket 的对应市场
  4. NFL 常规赛：KXNFLGAME ↔ Polymarket 的 "{队} vs. {队}"
  每类按两边成交量取靠前的若干个。
产出：data/raw/p4_candidates.json（不进 git）。
人工核对规则之后的最终配对表是 data/matched_events.csv（进 git），由 09 脚本读取。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from pm import http, kalshi, polymarket  # noqa: E402

OUT_PATH = ROOT / "data" / "raw" / "p4_candidates.json"
MATCHED_PATH = ROOT / "data" / "matched_events.csv"

# 读完两边规则原文之后，人工写下的规则摘要和差异（同一类市场的规则是同一个模板）。
RULE_NOTES = {
    "election_senate": {
        "kalshi_rule": "YES if a representative of the party is sworn in as Senator for the term beginning in 2027; "
                       "may be determined early once media organisations agree on the winner.",
        "polymarket_rule": "Resolves to the winner of the 2026 election (run-offs included) once AP, Fox News and NBC "
                           "all call the race, otherwise on official certification; independents never count as a party's nominee.",
        "rule_difference": "Kalshi is keyed to who is sworn in, Polymarket to who wins the election. They differ if the "
                           "winner dies, resigns or is replaced before taking office, or if an independent who caucuses "
                           "with a party wins. Early-determination triggers also differ (media consensus vs. three named outlets).",
    },
    "election_governor": {
        "kalshi_rule": "YES if a representative of the party is inaugurated as governor pursuant to the 2026 election; "
                       "may be determined early once media organisations agree on the winner.",
        "polymarket_rule": "Resolves to the winner of the 2026 gubernatorial election once AP, Fox News and NBC all call "
                           "the race, otherwise on official certification; independents never count as a party's nominee.",
        "rule_difference": "Kalshi is keyed to inauguration, Polymarket to the election winner. They differ if the winner "
                           "does not take office. Early-determination triggers also differ.",
    },
    "election_control": {
        "kalshi_rule": "YES if the party has won control of the chamber; may be determined early on a consensus of media "
                       "calls, otherwise by the party of the Speaker (House) / chamber leadership on February 1, 2027.",
        "polymarket_rule": "Resolves to the party that wins a majority of voting seats in the 2026 midterms; seats are "
                           "attributed to the party the member was elected under; if no majority, to the party of the first elected Speaker.",
        "rule_difference": "Different fallback when control is unclear (Speaker's party on a fixed date vs. seat count at "
                           "election, with party switches after election day ignored by Polymarket). Same outcome in a normal election.",
    },
    "fed": {
        "kalshi_rule": "YES if the Federal Reserve makes exactly this move on the scheduled meeting day; outcomes are "
                       "mutually exclusive; a cancelled meeting resolves to 'maintains rate'.",
        "polymarket_rule": "Resolves to the change in the upper bound of the target range versus before the meeting; "
                           "a non-standard change is rounded up to the nearest 25 bps; no statement resolves to 'No change'.",
        "rule_difference": "Polymarket rounds non-standard moves up to the nearest 25 bps (a 12.5 bps move counts as 25), "
                           "Kalshi requires the exact size. Same outcome for standard 25 bps steps.",
    },
    "nfl": {
        "kalshi_rule": "YES if the team wins the game; a tie pays $0.50 to each side; a game not started within 48 hours "
                       "of schedule resolves to a fair price.",
        "polymarket_rule": "Resolves to the winning team, overtime included; a tie resolves 50-50; a game cancelled or not "
                           "started by a fixed date resolves 50-50.",
        "rule_difference": "Same for a completed game. They differ for a long postponement or cancellation: Kalshi settles "
                           "at a 'fair price', Polymarket at 50-50, and the cut-off times are not the same.",
    },
}
K_CACHE = kalshi.RAW_DIR / "p4_markets"
P_CACHE = polymarket.RAW_DIR / "p4_markets"
http.HOST_INTERVAL["gamma-api.polymarket.com"] = 0.1

STATES = {
    "AZ": "Arizona", "FL": "Florida", "GA": "Georgia", "IA": "Iowa", "KS": "Kansas", "ME": "Maine",
    "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MT": "Montana", "NC": "North Carolina",
    "NE": "Nebraska", "NH": "New Hampshire", "NV": "Nevada", "NY": "New York", "OH": "Ohio",
    "SC": "South Carolina", "TX": "Texas", "WI": "Wisconsin", "PA": "Pennsylvania",
}
# (Kalshi 系列, 州, 选哪个党的合约)。大多数选民主党一侧；内布拉斯加、蒙大拿的民主党候选人不是主要竞争者，选共和党一侧。
ELECTIONS = [
    ("SENATETX", "TX", "D"), ("SENATEMI", "MI", "D"), ("SENATEMS", "MS", "D"), ("SENATEME", "ME", "D"),
    ("SENATEOHS", "OH", "D"), ("SENATESC", "SC", "D"), ("SENATEKS", "KS", "D"), ("SENATEIA", "IA", "D"),
    ("SENATEMN", "MN", "D"), ("SENATEFLS", "FL", "D"), ("SENATENH", "NH", "D"), ("SENATEGA", "GA", "D"),
    ("SENATENC", "NC", "D"), ("SENATENE", "NE", "R"), ("SENATEMT", "MT", "R"),
    ("GOVPARTYTX", "TX", "D"), ("GOVPARTYFL", "FL", "D"), ("GOVPARTYOH", "OH", "D"), ("GOVPARTYNV", "NV", "D"),
    ("GOVPARTYGA", "GA", "D"), ("GOVPARTYWI", "WI", "D"), ("GOVPARTYAZ", "AZ", "D"), ("GOVPARTYNY", "NY", "D"),
    ("GOVPARTYMI", "MI", "D"), ("GOVPARTYIA", "IA", "D"), ("GOVPARTYPA", "PA", "D"),
]
CONTROL = [
    ("CONTROLH", "CONTROLH-2026-D", "Will the Democratic Party control the House after the 2026 Midterm elections?"),
    ("CONTROLS", "CONTROLS-2026-D", "Will the Democratic Party control the Senate after the 2026 Midterm elections?"),
]
FED = [
    ("KXFEDDECISION-26OCT-H25", "Will the Fed increase interest rates by 25 bps after the October 2026 meeting?", "2026-10-27", "2026-10-30"),
    ("KXFEDDECISION-26OCT-C25", "Will the Fed decrease interest rates by 25 bps after the October 2026 meeting?", "2026-10-27", "2026-10-30"),
    ("KXFEDDECISION-26OCT-H0", "No change in Fed interest rates after October 2026 meeting?", "2026-10-27", "2026-10-30"),
    ("KXFEDDECISION-26DEC-H25", "Will the Fed increase interest rates by 25 bps after the December 2026 meeting?", "2026-12-08", "2026-12-11"),
    ("KXFEDDECISION-26DEC-C25", "Will the Fed decrease interest rates by 25 bps after the December 2026 meeting?", "2026-12-08", "2026-12-11"),
    ("KXFEDDECISION-26DEC-H0", "No change in Fed interest rates after December 2026 meeting?", "2026-12-08", "2026-12-11"),
]
# Kalshi 用城市名，Polymarket 用队名
NFL_TEAMS = {
    "Arizona": "Cardinals", "Atlanta": "Falcons", "Baltimore": "Ravens", "Buffalo": "Bills", "Carolina": "Panthers",
    "Chicago": "Bears", "Cincinnati": "Bengals", "Cleveland": "Browns", "Dallas": "Cowboys", "Denver": "Broncos",
    "Detroit": "Lions", "Green Bay": "Packers", "Houston": "Texans", "Indianapolis": "Colts",
    "Jacksonville": "Jaguars", "Kansas City": "Chiefs", "Las Vegas": "Raiders", "Los Angeles C": "Chargers",
    "Los Angeles R": "Rams", "Miami": "Dolphins", "Minnesota": "Vikings", "New England": "Patriots",
    "New Orleans": "Saints", "New York G": "Giants", "New York J": "Jets", "Philadelphia": "Eagles",
    "Pittsburgh": "Steelers", "San Francisco": "49ers", "Seattle": "Seahawks", "Tampa Bay": "Buccaneers",
    "Tennessee": "Titans", "Washington": "Commanders",
}
N_NFL = 12


def kalshi_markets(series: str, **extra) -> list[dict]:
    params = {"series_ticker": series, "limit": 1000, **extra}
    return http.cached_get_json(f"{kalshi.BASE}/markets", params, cache_dir=K_CACHE)["markets"]


def polymarket_market(market_id: str) -> dict:
    return http.cached_get_json(f"{polymarket.GAMMA}/markets/{market_id}", {}, cache_dir=P_CACHE)


def make_pair(category: str, label: str, k: dict, p_raw: dict) -> dict:
    p = polymarket.parse_market(p_raw)
    return {
        "category": category,
        "label": label,
        "kalshi_series": kalshi.series_of(k["event_ticker"]),
        "kalshi_ticker": k["ticker"],
        "kalshi_title": f"{k['title']} [{k.get('yes_sub_title', '')}]",
        "kalshi_result": k["result"],
        "kalshi_open": k["open_time"],
        "kalshi_close": k["close_time"],
        "kalshi_volume": float(k["volume_fp"]),
        "kalshi_rules": (k.get("rules_primary", "") + " || " + k.get("rules_secondary", "")).strip(),
        "polymarket_id": p["market_id"],
        "polymarket_slug": p["slug"],
        "polymarket_question": p["question"],
        "polymarket_yes_outcome": p["outcome_yes"],
        "polymarket_yes_token": p["yes_token"],
        "polymarket_result": p["resolution"],
        "polymarket_start": p["start_ts"],
        "polymarket_end": p["end_ts"],
        "polymarket_closed": p["closed_ts"],
        "polymarket_volume": p["volume"],
        "polymarket_fee_rate": p["fee_rate"] if p["fees_enabled"] else 0.0,
        "polymarket_neg_risk": p["neg_risk"],
        "polymarket_rules": p_raw.get("description", ""),
    }


def main() -> None:
    index = pd.read_csv(polymarket.RAW_DIR / "markets_index.csv.gz", dtype=str, keep_default_na=False, low_memory=False)
    index["volume"] = index["volume"].astype(float)
    by_question = index.sort_values("volume", ascending=False).drop_duplicates("question").set_index("question")
    pairs = []

    def pm_by_question(q: str) -> dict | None:
        key = next((x for x in by_question.index if x.lower() == q.lower()), None)
        return polymarket_market(by_question.loc[key, "market_id"]) if key else None

    for series, st, party in ELECTIONS:
        race = "Senate race" if series.startswith("SENATE") else "governor race"
        word = {"D": "Democrats", "R": "Republicans"}[party]
        k = next(m for m in kalshi_markets(series) if m["ticker"].endswith(f"-26-{party}"))
        p = pm_by_question(f"Will the {word} win the {STATES[st]} {race} in 2026?")
        if p is None:
            print("没找到 Polymarket 市场：", series)
            continue
        kind = "senate" if series.startswith("SENATE") else "governor"
        pairs.append(make_pair(f"election_{kind}", f"{STATES[st]} {kind}: {word} win", k, p))

    for series, ticker, question in CONTROL:
        k = next(m for m in kalshi_markets(series) if m["ticker"] == ticker)
        pairs.append(make_pair("election_control", question, k, pm_by_question(question)))

    fed_k = {m["ticker"]: m for m in kalshi_markets("KXFEDDECISION", status="settled")}
    for ticker, question, lo, hi in FED:
        found = None
        for m in polymarket.iter_closed_markets(f"{lo}T00:00:00Z", f"{hi}T00:00:00Z", cache_dir=P_CACHE):
            if m.get("question", "").lower() == question.lower():
                found = m
        if found is None or ticker not in fed_k:
            print("没找到美联储市场：", ticker, "|", question)
            continue
        pairs.append(make_pair("fed", question, fed_k[ticker], found))

    nfl_k = kalshi_markets(
        "KXNFLGAME", min_close_ts=kalshi.to_ts("2026-11-01T00:00:00Z"), max_close_ts=kalshi.to_ts("2026-12-01T00:00:00Z")
    )
    nfl_p = index[
        index["tags"].str.contains(r"(?:^|\|)NFL(?:\||$)")
        & index["question"].str.fullmatch(r"[A-Za-z0-9]+ vs\. [A-Za-z0-9]+")
        & index["resolution"].isin(["yes", "no"])
    ].sort_values("volume", ascending=False)
    used = set()
    for row in nfl_p.itertuples():
        if len([p for p in pairs if p["category"] == "nfl"]) >= N_NFL:
            break
        teams = {row.outcome_yes, row.outcome_no}
        match = [
            m for m in nfl_k
            if NFL_TEAMS.get(m["yes_sub_title"]) == row.outcome_yes
            and {NFL_TEAMS.get(x["yes_sub_title"]) for x in nfl_k if x["event_ticker"] == m["event_ticker"]} == teams
            and abs(kalshi.to_ts(m["close_time"]) - int(row.closed_ts)) < 86400  # 同一对球队一个月里可能打两场
        ]
        if len(match) != 1 or match[0]["ticker"] in used:
            continue
        used.add(match[0]["ticker"])
        pairs.append(make_pair("nfl", f"NFL {row.question}: {row.outcome_yes} win", match[0], polymarket_market(row.market_id)))

    OUT_PATH.write_text(json.dumps(pairs, ensure_ascii=False, indent=1))
    df = pd.DataFrame(pairs)

    # 最终配对表：只在文件不存在时生成，之后的人工修改不会被覆盖
    if not MATCHED_PATH.exists():
        matched = pd.DataFrame(
            {
                "pair_id": [f"{c}_{i:02d}" for i, c in enumerate(df["category"], 1)],
                "category": df["category"],
                "label": df["label"],
                "kalshi_series": df["kalshi_series"],
                "kalshi_ticker": df["kalshi_ticker"],
                "kalshi_open": df["kalshi_open"],
                "kalshi_close": df["kalshi_close"],
                "kalshi_result": df["kalshi_result"],
                "polymarket_id": df["polymarket_id"],
                "polymarket_slug": df["polymarket_slug"],
                "polymarket_yes_outcome": df["polymarket_yes_outcome"],
                "polymarket_yes_token": df["polymarket_yes_token"],
                "polymarket_start": df["polymarket_start"],
                "polymarket_end": df["polymarket_end"],
                "polymarket_closed": df["polymarket_closed"],
                "polymarket_fee_rate": df["polymarket_fee_rate"],
                "polymarket_result": df["polymarket_result"],
                "same_resolution": df["kalshi_result"] == df["polymarket_result"],
                "kalshi_rule": df["category"].map(lambda c: RULE_NOTES[c]["kalshi_rule"]),
                "polymarket_rule": df["category"].map(lambda c: RULE_NOTES[c]["polymarket_rule"]),
                "rule_difference": df["category"].map(lambda c: RULE_NOTES[c]["rule_difference"]),
            }
        )
        matched.to_csv(MATCHED_PATH, index=False)
        print(f"写出 {MATCHED_PATH.relative_to(ROOT)}")
    print(df.groupby("category").size().to_string())
    print("两边结果不一致的：", df[df["kalshi_result"] != df["polymarket_result"]]["label"].tolist())
    print(f"共 {len(pairs)} 对，写入 {OUT_PATH.relative_to(ROOT)}")
    print(f"网络请求 {http.stats['requests']} 次，缓存命中 {http.stats['cache_hits']} 次")


if __name__ == "__main__":
    main()
