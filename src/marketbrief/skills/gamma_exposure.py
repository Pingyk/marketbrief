"""Estimated Dealer Gamma Exposure (GEX) calculator using yfinance option chains."""

from __future__ import annotations

import datetime
import math
from typing import Any

import pandas as pd
import yfinance as yf


PROXY_SPECS = [
    {"proxy": "SPY", "futures": "S&P 500 (ES Proxy)", "contract": "ES=F"},
    {"proxy": "QQQ", "futures": "Nasdaq 100 (NQ Proxy)", "contract": "NQ=F"},
    {"proxy": "GLD", "futures": "Gold (GC Proxy)", "contract": "GC=F"},
]


def _bs_gamma(spot: float, strike: float, t_years: float, iv: float, rate: float = 0.045) -> float:
    """Calculate Black-Scholes option gamma using standard library math."""
    if spot <= 0 or strike <= 0 or t_years <= 0 or iv <= 0.005:
        return 0.0
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (rate + 0.5 * iv * iv) * t_years) / (iv * sqrt_t)
    n_prime = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    return n_prime / (spot * iv * sqrt_t)


def compute_gex_for_proxy(
    proxy_ticker: str,
    futures_label: str,
    max_expirations: int = 2,
    risk_free_rate: float = 0.045,
) -> dict[str, Any]:
    """Estimate dealer Net GEX, Call Wall, Put Wall, and Gamma Flip from near-term option chains."""
    try:
        tk = yf.Ticker(proxy_ticker)
        spot = None
        try:
            spot = float(tk.fast_info.get("lastPrice") or 0)
        except Exception:
            spot = None

        if not spot or spot <= 0:
            hist = tk.history(period="2d")
            if not hist.empty:
                spot = float(hist["Close"].iloc[-1])

        if not spot or spot <= 0:
            return {"proxy": proxy_ticker, "futures": futures_label, "error": "Spot price unavailable"}

        expirations = list(tk.options or [])[:max_expirations]
        if not expirations:
            return {"proxy": proxy_ticker, "futures": futures_label, "error": "No option expirations found"}

        today = datetime.date.today()
        strike_gex: dict[float, float] = {}
        call_gex_by_strike: dict[float, float] = {}
        put_gex_by_strike: dict[float, float] = {}

        low_bound = spot * 0.85
        high_bound = spot * 1.15

        for exp_str in expirations:
            try:
                exp_date = datetime.date.fromisoformat(exp_str)
                dte = max((exp_date - today).days, 1)
            except Exception:
                dte = 1
            t_years = max(dte / 365.0, 1.0 / 365.0)

            chain = tk.option_chain(exp_str)
            calls_df = chain.calls if chain.calls is not None else pd.DataFrame()
            puts_df = chain.puts if chain.puts is not None else pd.DataFrame()

            for _, row in calls_df.iterrows():
                k = float(row.get("strike", 0) or 0)
                if not (low_bound <= k <= high_bound):
                    continue
                oi = row.get("openInterest")
                iv = row.get("impliedVolatility")
                if pd.isna(oi) or pd.isna(iv) or float(oi) <= 0 or float(iv) <= 0.005:
                    continue
                gamma = _bs_gamma(spot, k, t_years, float(iv), risk_free_rate)
                # Standard dealer GEX convention: +Gamma for calls, -Gamma for puts ($ per 1% move)
                gex_val = gamma * float(oi) * 100.0 * (spot ** 2) * 0.01
                strike_gex[k] = strike_gex.get(k, 0.0) + gex_val
                call_gex_by_strike[k] = call_gex_by_strike.get(k, 0.0) + gex_val

            for _, row in puts_df.iterrows():
                k = float(row.get("strike", 0) or 0)
                if not (low_bound <= k <= high_bound):
                    continue
                oi = row.get("openInterest")
                iv = row.get("impliedVolatility")
                if pd.isna(oi) or pd.isna(iv) or float(oi) <= 0 or float(iv) <= 0.005:
                    continue
                gamma = _bs_gamma(spot, k, t_years, float(iv), risk_free_rate)
                gex_val = -gamma * float(oi) * 100.0 * (spot ** 2) * 0.01
                strike_gex[k] = strike_gex.get(k, 0.0) + gex_val
                put_gex_by_strike[k] = put_gex_by_strike.get(k, 0.0) + gex_val

        if not strike_gex:
            return {"proxy": proxy_ticker, "futures": futures_label, "error": "Insufficient option OI data"}

        net_gex = sum(strike_gex.values())
        call_wall = max(call_gex_by_strike.items(), key=lambda x: x[1])[0] if call_gex_by_strike else None
        put_wall = min(put_gex_by_strike.items(), key=lambda x: x[1])[0] if put_gex_by_strike else None

        # Find approximate zero-gamma flip level nearest current spot
        sorted_strikes = sorted(strike_gex.keys())
        flip_candidates: list[float] = []
        for i in range(len(sorted_strikes) - 1):
            k1, k2 = sorted_strikes[i], sorted_strikes[i + 1]
            g1, g2 = strike_gex[k1], strike_gex[k2]
            if (g1 <= 0 < g2) or (g1 >= 0 > g2):
                flip_candidates.append(round((k1 + k2) / 2.0, 2))
        gamma_flip = min(flip_candidates, key=lambda x: abs(x - spot)) if flip_candidates else None

        is_positive = net_gex >= 0
        if abs(net_gex) >= 1e9:
            net_gex_fmt = f"{net_gex / 1e9:+.2f}B"
        else:
            net_gex_fmt = f"{net_gex / 1e6:+.1f}M"

        if is_positive:
            regime_label = "Positive Gamma (+GEX)"
            behavior = (
                "Dealers generally hedge against intraday moves (buy dips / sell rips), "
                "suppressing realized volatility and favoring range or mean-reversion setups."
            )
        else:
            regime_label = "Negative Gamma (-GEX)"
            behavior = (
                "Dealers typically hedge with momentum (sell dips / buy rips), "
                "amplifying intraday swings and breakout/breakdown extensions."
            )

        return {
            "proxy": proxy_ticker,
            "futures": futures_label,
            "spot": round(spot, 2),
            "expirations": expirations,
            "net_gex": net_gex,
            "net_gex_fmt": net_gex_fmt,
            "is_positive": is_positive,
            "regime": regime_label,
            "call_wall": round(call_wall, 2) if call_wall is not None else None,
            "put_wall": round(put_wall, 2) if put_wall is not None else None,
            "gamma_flip": gamma_flip,
            "behavior": behavior,
        }
    except Exception as exc:
        return {"proxy": proxy_ticker, "futures": futures_label, "error": str(exc)}


def fetch_all_gex() -> list[dict[str, Any]]:
    """Fetch near-term GEX estimates for ES (SPY), NQ (QQQ), and Gold (GLD)."""
    results: list[dict[str, Any]] = []
    for spec in PROXY_SPECS:
        results.append(compute_gex_for_proxy(spec["proxy"], spec["futures"]))
    return results