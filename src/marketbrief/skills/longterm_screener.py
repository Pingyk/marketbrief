"""Multi-year fundamental & spot-crypto thesis screener + interactive Q&A using yfinance + Gemini."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import yfinance as yf
from google import genai
from google.genai import types


def fetch_stock_fundamentals(tickers: list[str]) -> list[dict[str, Any]]:
    """Fetch valuation, cash-flow, and 52-week pullback metrics for long-term stocks/assets."""
    rows: list[dict[str, Any]] = []
    for raw_ticker in tickers:
        ticker = raw_ticker.strip().upper()
        if not ticker:
            continue
        try:
            info = yf.Ticker(ticker).info or {}
            price = info.get("currentPrice") or info.get("regularMarketPrice")
            high_52w = info.get("fiftyTwoWeekHigh")
            low_52w = info.get("fiftyTwoWeekLow")
            drawdown_52w_pct = None
            if isinstance(price, (int, float)) and isinstance(high_52w, (int, float)) and high_52w > 0:
                drawdown_52w_pct = round(((price - high_52w) / high_52w) * 100, 2)

            rows.append({
                "ticker": ticker,
                "name": info.get("shortName") or info.get("longName") or ticker,
                "sector": info.get("sector") or info.get("quoteType") or "N/A",
                "price": price,
                "52w_high": high_52w,
                "52w_low": low_52w,
                "drawdown_from_52w_high_pct": drawdown_52w_pct,
                "trailing_pe": info.get("trailingPE"),
                "forward_pe": info.get("forwardPE"),
                "revenue_growth": info.get("revenueGrowth"),
                "profit_margins": info.get("profitMargins"),
                "free_cash_flow": info.get("freeCashflow"),
                "debt_to_equity": info.get("debtToEquity"),
            })
        except Exception as exc:
            rows.append({"ticker": ticker, "error": str(exc)})
    return rows


def _generate_json_with_fallback(
    api_key: str,
    primary_model: str,
    contents: str,
    system_prompt: str,
    use_search: bool = False,
    max_output_tokens: int = 4000,
) -> dict[str, Any]:
    """Call Gemini with automatic retry and fallback to gemini-3.5-flash-lite on 503/429."""
    client = genai.Client(api_key=api_key)
    models_to_try = [primary_model]
    if primary_model != "gemini-3.5-flash-lite":
        models_to_try.append("gemini-3.5-flash-lite")

    last_err: Exception | None = None
    for model_name in models_to_try:
        for attempt in range(2):
            try:
                config_kwargs: dict[str, Any] = {
                    "system_instruction": system_prompt,
                    "response_mime_type": "application/json",
                    "max_output_tokens": max_output_tokens,
                }
                if use_search:
                    config_kwargs["tools"] = [{"google_search": {}}]
                if any(tag in model_name for tag in ("hydrogen", "argon", "carbon")):
                    config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="high")

                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                raw = (response.text or "").strip()
                if raw.startswith("```"):
                    raw = re.sub(r"^```(?:json)?\s*", "", raw)
                    raw = re.sub(r"\s*```$", "", raw)
                parsed = json.loads(raw)
                parsed["_model_used"] = model_name
                return parsed
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                if use_search and ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str):
                    use_search = False
                    continue
                if "503" in err_str or "UNAVAILABLE" in err_str:
                    time.sleep(2)
                    continue
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    break
                break

    raise RuntimeError(f"Gemini request failed after retries/fallback: {last_err}")


def run_longterm_thesis(
    api_key: str,
    model: str,
    fundamentals: list[dict[str, Any]],
    spot_crypto_summary: str,
    market_context: str,
) -> dict[str, Any]:
    """Evaluate 2-5+ year investment theses for stocks and spot crypto via Gemini."""
    if not api_key:
        return {"error": "GEMINI_API_KEY not set"}

    system_prompt = """You are a long-term fundamental equity and digital-asset PM evaluating investments on a 2 to 5+ year horizon.
Focus on durable competitive moats, secular tailwinds, balance-sheet strength, cash generation, and asymmetric entry zones (do not treat earnings multiples and free cash flow identically across sectors like utilities/banks vs software/semis).

Output ONLY a single valid JSON object with this exact structure:
{
  "macro_long_term_view": "2-3 sentences on secular multi-year backdrop",
  "equity_ideas": [
    {
      "ticker": "NVDA",
      "stance": "ACCUMULATE|HOLD|WATCH|TRIM",
      "horizon": "2-5Y",
      "thesis": "Concise 2-sentence multi-year thesis",
      "key_risk": "Primary structural or valuation risk",
      "entry_zone": "Valuation or pullback trigger"
    }
  ],
  "spot_crypto_ideas": [
    {
      "asset": "BTC|ETH|SOL",
      "stance": "ACCUMULATE|HOLD|WATCH|TRIM",
      "thesis": "2-sentence multi-year adoption & liquidity thesis",
      "key_risk": "Primary regulatory, tech, or cycle risk"
    }
  ]
}"""

    payload = (
        f"=== LONG-TERM STOCK FUNDAMENTALS ===\n{json.dumps(fundamentals, indent=2, default=str)}\n\n"
        f"=== SPOT CRYPTO CONTEXT ===\n{spot_crypto_summary}\n\n"
        f"=== CURRENT MARKET CONTEXT ===\n{market_context}"
    )

    try:
        return _generate_json_with_fallback(
            api_key=api_key,
            primary_model=model,
            contents=payload,
            system_prompt=system_prompt,
            use_search=False,
            max_output_tokens=4000,
        )
    except Exception as exc:
        return {"error": str(exc)}


def _normalize_symbol(sym: str) -> str:
    """Normalize exchange-style crypto pairs (e.g., NEARUSDT -> NEAR-USD) for yfinance."""
    s = sym.strip().upper().lstrip("$")
    if s.endswith("USDT") and len(s) > 4:
        return f"{s[:-4]}-USD"
    return s


def _extract_candidate_tickers(ticker_input: str, question: str) -> list[str]:
    """Extract explicit ticker(s) from the ticker box or uppercase symbols in the question."""
    found: list[str] = []
    if ticker_input.strip():
        for part in re.split(r"[,\s]+", ticker_input.strip()):
            cleaned = _normalize_symbol(part)
            if cleaned and cleaned not in found:
                found.append(cleaned)

    crypto_aliases = {
        "BITCOIN": "BTC-USD",
        "BTC": "BTC-USD",
        "ETHEREUM": "ETH-USD",
        "ETH": "ETH-USD",
        "SOLANA": "SOL-USD",
        "SOL": "SOL-USD",
        "NEAR": "NEAR-USD",
    }
    upper_q = question.upper()
    for word, yf_sym in crypto_aliases.items():
        if re.search(rf"\b{word}\b", upper_q) and yf_sym not in found:
            found.append(yf_sym)

    stopwords = {
        "I", "A", "AN", "THE", "AND", "OR", "FOR", "TO", "IN", "ON", "OF", "AT",
        "IS", "IT", "BE", "AS", "BY", "IF", "NOW", "HOW", "WHY", "WHAT", "WHEN",
        "AI", "US", "UK", "EU", "ETF", "DCA", "PE", "FCF", "YOY", "QOQ", "VS",
        "NQ", "ES", "GC", "VIX", "DXY", "FED", "CPI", "GDP", "PMI", "ROI", "TAM",
        "RATE", "OUT", "BUY", "WAIT", "LONG", "TERM",
    }
    for match in re.findall(r"\$?([A-Z]{2,10}(?:-USD)?)\b", question):
        norm = _normalize_symbol(match)
        if match not in stopwords and norm not in stopwords and norm not in found:
            found.append(norm)

    return found[:3]


def analyze_longterm_query(
    api_key: str,
    model: str,
    question: str,
    ticker_input: str = "",
    market_context: str = "",
    use_search: bool = False,
) -> dict[str, Any]:
    """Answer an ad-hoc long-term investment or risk question with a 0-100 rating, pros/cons, and timing verdict."""
    if not api_key:
        return {"error": "GEMINI_API_KEY not set"}

    tickers = _extract_candidate_tickers(ticker_input, question)
    fundamentals = fetch_stock_fundamentals(tickers) if tickers else []

    system_prompt = """You are a senior long-term equity and digital-asset research analyst (2 to 5+ year investment horizon).
The user is asking a custom research question about a specific asset (e.g., AMD, NVDA, BTC-USD, NEAR-USD) or a structural/technological risk (e.g., quantum computing threats to Bitcoin, AI capex durability).

Be balanced, candid, and specific — separate business/protocol quality from current entry valuation and timing. Do not guarantee outcomes; qualify estimates and timelines realistically.

Score rubric for `score_out_of_100` (overall attractiveness to allocate capital TODAY for a 2-5+ year hold):
- 80-100: High-conviction long-term compounder/asset AND attractive entry valuation/drawdown -> INVEST NOW
- 65-79: Strong multi-year thesis, fair-to-slightly-full valuation or manageable overhang -> STAGGERED DCA
- 45-64: Solid long-term thesis, but stretched valuation or near-term structural/macro headwind -> WAIT FOR PULLBACK
- 0-44: Weak moat, severe structural threat, or extreme overvaluation -> AVOID / WATCH

Output ONLY a single valid JSON object with this exact schema:
{
  "subject": "Short title of the asset or topic analyzed",
  "score_out_of_100": 62,
  "action_verdict": "INVEST NOW|STAGGERED DCA|WAIT FOR PULLBACK|AVOID / WATCH",
  "horizon": "2-5+ Years",
  "executive_summary": "2-3 sentence direct answer summarizing the thesis, score, and whether to buy now or wait.",
  "pros": [
    "Specific bullish strength, moat, adoption catalyst, or attractive valuation factor 1",
    "Specific pro 2",
    "Specific pro 3"
  ],
  "cons": [
    "Specific risk, competitive threat, tokenomics/dilution overhang, or valuation drawback 1",
    "Specific con 2",
    "Specific con 3"
  ],
  "long_term_thesis": "Detailed paragraph explaining the multi-year bull case, competitive moat or network durability, and secular drivers.",
  "timing_and_valuation_reason": "Detailed paragraph explaining why to invest now vs. wait — explicitly referencing current valuation multiples, 52-week drawdown, adoption timeline, or catalysts.",
  "what_would_change_rating": "Concrete price level, valuation multiple, or technical/fundamental milestone that would upgrade or downgrade the score."
}"""

    payload = (
        f"=== USER QUESTION ===\n{question}\n\n"
        f"=== LIVE FUNDAMENTALS / SNAPSHOT FOR DETECTED TICKERS ===\n"
        f"{json.dumps(fundamentals, indent=2, default=str) if fundamentals else 'No specific equity ticker metrics fetched.'}\n\n"
        f"=== BROADER MARKET SNAPSHOT ===\n{market_context or 'Not provided'}"
    )

    try:
        result = _generate_json_with_fallback(
            api_key=api_key,
            primary_model=model,
            contents=payload,
            system_prompt=system_prompt,
            use_search=use_search,
            max_output_tokens=4000,
        )
        result["_fetched_fundamentals"] = fundamentals
        return result
    except Exception as exc:
        return {"error": str(exc), "_fetched_fundamentals": fundamentals}