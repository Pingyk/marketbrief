"""Localhost Streamlit dashboard for MarketBrief (Pro Trading Terminal + Long-Term Screener)."""

from __future__ import annotations

import datetime
import html
import json
import os
import pathlib
import sys
from typing import Any

import pandas as pd
import streamlit as st

try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str) and _k not in os.environ:
            os.environ[_k] = _v
except Exception:
    pass

ROOT = pathlib.Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from marketbrief.core.config import MarketBriefConfig
from marketbrief.core.pipeline import run_pipeline
from marketbrief.skills.gamma_exposure import fetch_all_gex
from marketbrief.skills.longterm_screener import (
    analyze_longterm_query,
    fetch_stock_fundamentals,
    run_longterm_thesis,
)

LATEST_REPORT_PATH = ROOT / "data" / "latest_report.json"
LATEST_GEX_PATH = ROOT / "data" / "latest_gex.json"
LATEST_LT_PATH = ROOT / "data" / "latest_longterm.json"
LT_QA_HISTORY_PATH = ROOT / "data" / "longterm_qa_history.json"


TERMINAL_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1420px !important;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .mb-header {
        background: linear-gradient(135deg, #111827 0%, #0F172A 55%, #0D2626 100%);
        border: 1px solid #1E293B;
        border-left: 4px solid #00D4AA;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .mb-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .mb-subtitle {
        font-size: 0.85rem;
        color: #94A3B8;
        margin-top: 4px;
    }
    .mb-pill-row {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
    }
    .mb-pill {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid #334155;
        color: #CBD5E1;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .mb-pill-accent {
        border-color: rgba(0, 212, 170, 0.45);
        color: #00D4AA;
    }

    .kpi-card {
        background: #131A2A;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 13px 15px;
    }
    .kpi-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        margin-bottom: 6px;
        font-weight: 600;
    }
    .kpi-row {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 8px;
    }
    .kpi-value {
        font-size: 1.32rem;
        font-weight: 700;
        color: #F8FAFC;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .delta-pos {
        background: rgba(16, 185, 129, 0.14);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.35);
        padding: 2px 7px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .delta-neg {
        background: rgba(239, 68, 68, 0.14);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.35);
        padding: 2px 7px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .delta-flat {
        background: rgba(148, 163, 184, 0.14);
        color: #CBD5E1;
        border: 1px solid rgba(148, 163, 184, 0.3);
        padding: 2px 7px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    /* Bull / Bear Sentiment Gauge Card */
    .bias-meter-box {
        background: #131A2A;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 16px;
    }
    .bias-meter-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 10px;
    }
    .bias-bull-num {
        font-size: 1.45rem;
        font-weight: 800;
        color: #34D399;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .bias-bear-num {
        font-size: 1.45rem;
        font-weight: 800;
        color: #F87171;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .bias-split-bar {
        display: flex;
        width: 100%;
        height: 12px;
        border-radius: 999px;
        overflow: hidden;
        background: #1E293B;
        margin-bottom: 10px;
    }
    .bias-split-bull {
        background: linear-gradient(90deg, #059669 0%, #34D399 100%);
        height: 100%;
    }
    .bias-split-bear {
        background: linear-gradient(90deg, #F87171 0%, #DC2626 100%);
        height: 100%;
    }

    /* GEX Cards */
    .gex-card {
        background: #131A2A;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 15px 17px;
        height: 100%;
    }
    .gex-pos {
        border-top: 3px solid #10B981;
    }
    .gex-neg {
        border-top: 3px solid #EF4444;
    }
    .gex-levels {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 8px;
        margin: 10px 0;
        background: #0B0F19;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 8px 10px;
    }
    .gex-lvl-label {
        font-size: 0.70rem;
        color: #94A3B8;
        text-transform: uppercase;
    }
    .gex-lvl-val {
        font-size: 0.92rem;
        font-weight: 700;
        color: #F8FAFC;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    /* Pre-NY Hero Bias Card */
    .lean-hero {
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 16px;
        border: 1px solid #1E293B;
    }
    .lean-bull {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, #131A2A 75%);
        border-left: 4px solid #10B981;
    }
    .lean-bounce {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.12) 0%, #131A2A 75%);
        border-left: 4px solid #F59E0B;
    }
    .lean-chop {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.12) 0%, #131A2A 75%);
        border-left: 4px solid #EF4444;
    }
    .lean-badge {
        display: inline-block;
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        padding: 3px 9px;
        border-radius: 6px;
        background: rgba(15, 23, 42, 0.9);
        border: 1px solid #334155;
        color: #E2E8F0;
        margin-bottom: 8px;
    }
    .lean-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 6px 0;
    }
    .lean-desc {
        font-size: 0.94rem;
        color: #CBD5E1;
        line-height: 1.55;
        margin: 0;
    }

    .desk-card {
        background: #131A2A;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 15px 18px;
        height: 100%;
    }
    .desk-card h4 {
        margin-top: 0;
        margin-bottom: 8px;
        font-size: 1.0rem;
        color: #F8FAFC;
    }
    .pro-card {
        background: linear-gradient(180deg, rgba(16, 185, 129, 0.08) 0%, #131A2A 100%);
        border: 1px solid rgba(16, 185, 129, 0.32);
        border-radius: 10px;
        padding: 15px 18px;
        height: 100%;
    }
    .con-card {
        background: linear-gradient(180deg, rgba(245, 158, 11, 0.08) 0%, #131A2A 100%);
        border: 1px solid rgba(245, 158, 11, 0.32);
        border-radius: 10px;
        padding: 15px 18px;
        height: 100%;
    }

    .score-box {
        background: #131A2A;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 14px;
    }
    .score-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        margin-bottom: 10px;
    }
    .score-num {
        font-size: 2.0rem;
        font-weight: 800;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .score-bar-bg {
        width: 100%;
        height: 10px;
        background: #1E293B;
        border-radius: 999px;
        overflow: hidden;
    }
    .score-bar-fill {
        height: 100%;
        border-radius: 999px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #131A2A;
        padding: 6px;
        border-radius: 10px;
        border: 1px solid #1E293B;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 7px;
        padding: 8px 16px;
        font-weight: 600;
    }
</style>
"""


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _load_saved_json(path: pathlib.Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _save_json(path: pathlib.Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _extract_pct(prices: dict, labels: list[str]) -> float | None:
    for label in labels:
        item = prices.get(label) or {}
        val = item.get("chg_pct")
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _extract_close(prices: dict, labels: list[str]) -> float | None:
    for label in labels:
        item = prices.get(label) or {}
        val = item.get("close")
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _compute_daily_bias_score(report: dict, prices: dict, gex_list: list[dict]) -> dict[str, Any]:
    """Calculate composite Bullish % vs. Bearish % score from AI positioning, regime, tape, and GEX."""
    score = 50.0
    drivers: list[str] = []

    # 1. AI Positioning Stances (OW / UW / Watch weighted by conviction)
    positioning = report.get("positioning") or []
    if positioning:
        conv_weights = {"high": 1.4, "medium": 1.0, "low": 0.6}
        pos_delta = 0.0
        for row in positioning:
            stance = str(row.get("stance", "")).strip().upper()
            conv = str(row.get("conviction", "medium")).strip().lower()
            w = conv_weights.get(conv, 1.0)
            if stance == "OW":
                pos_delta += 6.5 * w
            elif stance == "UW":
                pos_delta -= 6.5 * w
        pos_delta = max(-22.0, min(22.0, pos_delta))
        score += pos_delta
        drivers.append(f"AI Positioning: {pos_delta:+.1f} pts")

    # 2. Macro Editorial Regime
    memo = report.get("_editorial_memo") or {}
    regime = str(memo.get("regime", "")).strip().lower()
    regime_delta = 0.0
    if "risk-on" in regime or "bull" in regime:
        regime_delta = 12.0
    elif "risk-off" in regime or "bear" in regime or "shock" in regime:
        regime_delta = -12.0
    if regime:
        score += regime_delta
        drivers.append(f"Macro Regime ({regime}): {regime_delta:+.1f} pts")

    # 3. Live Cross-Asset Index & VIX Tape
    nq_chg = _extract_pct(prices, ["Nasdaq 100 Fut (NQ)", "Nasdaq 100"])
    es_chg = _extract_pct(prices, ["S&P 500 Fut (ES)", "S&P 500"])
    idx_moves = [x for x in (nq_chg, es_chg) if x is not None]
    if idx_moves:
        avg_idx = sum(idx_moves) / len(idx_moves)
        tape_delta = max(-10.0, min(10.0, avg_idx * 3.0))
        score += tape_delta
        drivers.append(f"ES/NQ Tape ({avg_idx:+.2f}%): {tape_delta:+.1f} pts")

    vix_chg = _extract_pct(prices, ["VIX"])
    if vix_chg is not None:
        vix_delta = max(-6.0, min(6.0, -vix_chg * 0.45))
        score += vix_delta
        drivers.append(f"VIX Move ({vix_chg:+.2f}%): {vix_delta:+.1f} pts")

    # 4. Net Gamma Exposure Tilt
    valid_gex = [g for g in (gex_list or []) if "net_gex" in g]
    if valid_gex:
        pos_count = sum(1 for g in valid_gex if g.get("is_positive"))
        neg_count = len(valid_gex) - pos_count
        gex_delta = (pos_count - neg_count) * 1.5
        score += gex_delta
        drivers.append(f"Dealer GEX ({pos_count}+ / {neg_count}-): {gex_delta:+.1f} pts")

    bullish_pct = int(round(max(5.0, min(95.0, score))))
    bearish_pct = 100 - bullish_pct

    if bullish_pct >= 68:
        label = "STRONGLY BULLISH"
    elif bullish_pct >= 56:
        label = "MODERATELY BULLISH"
    elif bullish_pct >= 45:
        label = "NEUTRAL / TWO-WAY"
    elif bullish_pct >= 33:
        label = "MODERATELY BEARISH"
    else:
        label = "STRONGLY BEARISH"

    return {
        "bullish_pct": bullish_pct,
        "bearish_pct": bearish_pct,
        "label": label,
        "drivers": drivers,
    }


def _render_bias_meter(bias: dict[str, Any], subtitle: str = "Composite Daily Briefing Sentiment") -> None:
    """Render the two-tone Bullish % vs. Bearish % sentiment meter."""
    b_pct = bias["bullish_pct"]
    s_pct = bias["bearish_pct"]
    lbl = _esc(bias["label"])
    driver_pills = "".join(f'<span class="mb-pill">{_esc(d)}</span>' for d in bias.get("drivers", []))

    meter_html = f"""
    <div class="bias-meter-box">
        <div class="bias-meter-top">
            <div>
                <span class="bias-bull-num">{b_pct}% BULLISH</span>
                <span style="color:#64748B; font-size:0.85rem; margin-left:8px;">({ _esc(subtitle) })</span>
            </div>
            <span class="mb-pill mb-pill-accent" style="font-weight:700;">{lbl}</span>
            <div>
                <span class="bias-bear-num">{s_pct}% BEARISH</span>
            </div>
        </div>
        <div class="bias-split-bar">
            <div class="bias-split-bull" style="width:{b_pct}%;"></div>
            <div class="bias-split-bear" style="width:{s_pct}%;"></div>
        </div>
        <div class="mb-pill-row">{driver_pills}</div>
    </div>
    """
    st.markdown(meter_html, unsafe_allow_html=True)


def _render_gex_section(gex_list: list[dict[str, Any]]) -> None:
    """Render ES, NQ, and Gold Gamma Exposure cards."""
    if not gex_list:
        st.info("Click **Refresh Gamma Exposure** to pull near-term options GEX for ES, NQ, and Gold.")
        return

    cols = st.columns(len(gex_list))
    for idx, item in enumerate(gex_list):
        with cols[idx]:
            if "error" in item:
                st.markdown(
                    f'<div class="gex-card"><div class="kpi-label">{_esc(item.get("futures", ""))} ({_esc(item.get("proxy", ""))})</div>'
                    f'<div style="color:#F87171; font-size:0.88rem;">{_esc(item["error"])}</div></div>',
                    unsafe_allow_html=True,
                )
                continue

            is_pos = bool(item.get("is_positive"))
            card_cls = "gex-pos" if is_pos else "gex-neg"
            badge_cls = "delta-pos" if is_pos else "delta-neg"
            call_w = f"${item['call_wall']:,.2f}" if item.get("call_wall") is not None else "N/A"
            put_w = f"${item['put_wall']:,.2f}" if item.get("put_wall") is not None else "N/A"
            flip_w = f"${item['gamma_flip']:,.2f}" if item.get("gamma_flip") is not None else "N/A"
            exps = ", ".join(item.get("expirations") or [])

            card_html = f"""
            <div class="gex-card {card_cls}">
                <div style="display:flex; justify-content:space-between; align-items:center; gap:6px;">
                    <span class="kpi-label" style="margin:0;">{_esc(item['futures'])} &middot; {_esc(item['proxy'])} (${item['spot']:,.2f})</span>
                    <span class="{badge_cls}">{_esc(item['net_gex_fmt'])}</span>
                </div>
                <div style="font-size:1.05rem; font-weight:700; color:#F8FAFC; margin-top:6px;">
                    {_esc(item['regime'])}
                </div>
                <div class="gex-levels">
                    <div>
                        <div class="gex-lvl-label">Put Wall (Supp)</div>
                        <div class="gex-lvl-val" style="color:#34D399;">{put_w}</div>
                    </div>
                    <div>
                        <div class="gex-lvl-label">Gamma Flip</div>
                        <div class="gex-lvl-val" style="color:#FBBF24;">{flip_w}</div>
                    </div>
                    <div>
                        <div class="gex-lvl-label">Call Wall (Res)</div>
                        <div class="gex-lvl-val" style="color:#F87171;">{call_w}</div>
                    </div>
                </div>
                <div style="font-size:0.84rem; color:#CBD5E1; line-height:1.45;">
                    {_esc(item['behavior'])}
                </div>
                <div style="font-size:0.74rem; color:#64748B; margin-top:8px;">
                    Near-term expirations: {_esc(exps)}
                </div>
            </div>
            """
            st.markdown(card_html, unsafe_allow_html=True)


def _build_pre_ny_lean(prices: dict, regime: str, focus_items: list[str], contrarian: str) -> dict:
    """Derive a structured pre-NY futures & setup read from live snapshot + AI memo."""
    vix_px = _extract_close(prices, ["VIX"])
    vix_chg = _extract_pct(prices, ["VIX"])
    nq_chg = _extract_pct(prices, ["Nasdaq 100 Fut (NQ)", "Nasdaq 100"])
    es_chg = _extract_pct(prices, ["S&P 500 Fut (ES)", "S&P 500"])
    gold_chg = _extract_pct(prices, ["Gold Fut (GC)", "Gold"])
    ten_y = _extract_close(prices, ["US 10Y Yield", "US 10Y"])

    if vix_chg is not None and vix_chg <= -5.0 and (vix_px is None or vix_px >= 22):
        lean_style = "lean-bounce"
        lean_tag = "RELIEF BOUNCE / SUPPLY WATCH"
        lean_title = "Tactical Relief Bounce \u2014 Watch Overhead Supply & Yields"
        lean_summary = (
            "Volatility is cooling off prior panic highs while yields ease or stabilize, favoring an initial relief push "
            "at the NY open. However, elevated VIX and prior breakdown structure mean rallies into resistance "
            "can face seller absorption or chop."
        )
    elif (nq_chg is not None and nq_chg > 0.3) and (vix_px is None or vix_px < 25):
        lean_style = "lean-bull"
        lean_tag = "CONSTRUCTIVE RISK-ON TILT"
        lean_title = "Constructive Risk-On Tilt \u2014 Continuation / Pullback Buy Bias"
        lean_summary = (
            "Index futures and cooling volatility point to constructive dip-buying into the NY session. Look for "
            "session pullbacks into demand or VWAP rather than chasing extended opening breakouts."
        )
    else:
        lean_style = "lean-chop"
        lean_tag = "DEFENSIVE / HIGH-VOLATILITY CHOP"
        lean_title = "Defensive / High-Volatility Chop \u2014 Fade Extremes & Manage Risk"
        lean_summary = (
            "Elevated volatility or cross-asset friction favors disciplined execution around key session levels, "
            "scheduled releases, and liquidity sweeps rather than oversized directional holds."
        )

    sector_map = {
        "Tech (XLK)": "High-beta growth & AI/semis \u2014 sensitive to yields, VIX, and earnings/AI headlines.",
        "Consumer Staples (XLP)": "Defensive ballast \u2014 often shows relative resilience when volatility is elevated.",
        "Staples (XLP)": "Defensive ballast \u2014 often shows relative resilience when volatility is elevated.",
        "Energy (XLE)": "Geopolitical & crude-sensitive \u2014 watch oil reaction vs. global growth/demand fears.",
        "Utilities (XLU)": "Rate- & power-capex linked \u2014 reacts to 10Y yields and data-center power demand.",
        "Financials (XLF)": "Liquidity & curve-sensitive \u2014 tracks broad index risk appetite and yield shifts.",
        "Health Care (XLV)": "Defensive / lower-beta equity exposure during uncertain macro sessions.",
        "Healthcare (XLV)": "Defensive / lower-beta equity exposure during uncertain macro sessions.",
    }

    ranked_sectors = []
    seen_tickers = set()
    for label, note in sector_map.items():
        chg = _extract_pct(prices, [label])
        ticker_tag = label.split("(")[-1].rstrip(")")
        if chg is not None and ticker_tag not in seen_tickers:
            seen_tickers.add(ticker_tag)
            ranked_sectors.append({
                "Sector": label,
                "Last Chg %": round(chg, 2),
                "Relative Momentum": round(max(0.0, min(100.0, (chg + 8.0) / 16.0 * 100.0)), 1),
                "Setup Angle": note,
            })
    ranked_sectors.sort(key=lambda r: r["Last Chg %"], reverse=True)

    return {
        "lean_style": lean_style,
        "lean_tag": lean_tag,
        "lean_title": lean_title,
        "lean_summary": lean_summary,
        "regime": regime or "data-only",
        "vix_px": vix_px,
        "vix_chg": vix_chg,
        "nq_chg": nq_chg,
        "es_chg": es_chg,
        "gold_chg": gold_chg,
        "ten_y": ten_y,
        "ranked_sectors": ranked_sectors,
        "focus_items": focus_items,
        "contrarian": contrarian,
    }


def _score_color(score: int) -> str:
    if score >= 80:
        return "#10B981"
    if score >= 65:
        return "#38BDF8"
    if score >= 45:
        return "#F59E0B"
    return "#EF4444"


def _render_qa_card(entry: dict) -> None:
    """Render a high-contrast long-term Q&A rating, pros/cons, and timing card."""
    res = entry.get("result", {})
    if "error" in res:
        st.error(res["error"])
        return

    score = max(0, min(100, int(res.get("score_out_of_100", 50))))
    color = _score_color(score)
    verdict = _esc(res.get("action_verdict", "WATCH"))
    horizon = _esc(res.get("horizon", "2\u20135+ Years"))
    subject = _esc(res.get("subject", entry.get("question", "Research Result")))
    prompt_txt = _esc(entry.get("question", ""))
    asked_at = _esc(entry.get("asked_at", ""))
    model_used = _esc(res.get("_model_used", "gemini"))

    score_html = f"""
    <div class="score-box" style="border-left: 4px solid {color};">
        <div class="score-top">
            <div>
                <div style="font-size:1.22rem; font-weight:700; color:#F8FAFC;">{subject}</div>
                <div style="font-size:0.8rem; color:#94A3B8; margin-top:3px;">
                    Prompt: <i>{prompt_txt}</i> &middot; {asked_at} &middot; {model_used}
                </div>
            </div>
            <div style="display:flex; align-items:center; gap:14px;">
                <span class="mb-pill" style="border-color:{color}; color:{color}; font-weight:700;">
                    {verdict} &middot; {horizon}
                </span>
                <span class="score-num" style="color:{color};">{score}<span style="font-size:1.0rem; color:#64748B;">/100</span></span>
            </div>
        </div>
        <div class="score-bar-bg">
            <div class="score-bar-fill" style="width:{score}%; background:{color};"></div>
        </div>
    </div>
    """
    st.markdown(score_html, unsafe_allow_html=True)

    if res.get("executive_summary"):
        st.info(f"**Bottom Line:** {res['executive_summary']}")

    pros = res.get("pros") or []
    cons = res.get("cons") or res.get("key_risks") or []
    if pros or cons:
        p_col, c_col = st.columns(2)
        with p_col:
            pro_items = "".join(f"<li style='margin-bottom:6px; color:#E2E8F0;'>{_esc(p)}</li>" for p in pros) or "<li>No pros listed.</li>"
            st.markdown(
                f'<div class="pro-card"><h4 style="color:#34D399; margin-top:0;">\u2705 Pros (Bull Case & Strengths)</h4><ul style="padding-left:18px; margin-bottom:0;">{pro_items}</ul></div>',
                unsafe_allow_html=True,
            )
        with c_col:
            con_items = "".join(f"<li style='margin-bottom:6px; color:#E2E8F0;'>{_esc(c)}</li>" for c in cons) or "<li>No cons listed.</li>"
            st.markdown(
                f'<div class="con-card"><h4 style="color:#FBBF24; margin-top:0;">\u26a0\ufe0f Cons (Risks & Drawbacks)</h4><ul style="padding-left:18px; margin-bottom:0;">{con_items}</ul></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f'<div class="desk-card"><h4>\U0001f4c8 Multi-Year Thesis</h4><p style="color:#CBD5E1; font-size:0.92rem; line-height:1.55; margin-bottom:0;">{_esc(res.get("long_term_thesis", ""))}</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="desk-card"><h4>\u23f1\ufe0f Why Invest Now vs. Wait</h4><p style="color:#CBD5E1; font-size:0.92rem; line-height:1.55; margin-bottom:0;">{_esc(res.get("timing_and_valuation_reason", ""))}</p></div>',
            unsafe_allow_html=True,
        )

    if res.get("what_would_change_rating"):
        st.caption(f"**What Would Change This Score:** {res['what_would_change_rating']}")

    fetched_fund = res.get("_fetched_fundamentals") or []
    if fetched_fund:
        with st.expander("Live Metrics Pulled for This Query"):
            st.dataframe(pd.DataFrame(fetched_fund), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="MarketBrief Local Terminal",
        page_icon="\U0001f4ca",
        layout="wide",
    )
    st.markdown(TERMINAL_CSS, unsafe_allow_html=True)

    app_pwd = os.environ.get("APP_PASSWORD", "").strip()
    if app_pwd and not st.session_state.get("authenticated"):
        st.markdown("### \U0001f512 MarketBrief Terminal Login")
        entered = st.text_input("Terminal Password", type="password")
        if st.button("Unlock Terminal", type="primary"):
            if entered == app_pwd:
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("Incorrect password.")
        return

    cfg = MarketBriefConfig(ROOT / "config")

    header_html = f"""
    <div class="mb-header">
        <div>
            <div class="mb-title">\U0001f4ca MarketBrief Local Terminal</div>
            <div class="mb-subtitle">Cross-Asset Intraday Desk, Dealer Gamma Exposure &amp; Multi-Year Research</div>
        </div>
        <div class="mb-pill-row">
            <span class="mb-pill mb-pill-accent">MODEL: {_esc(cfg.model)}</span>
            <span class="mb-pill">AI: {'READY' if cfg.has_ai else 'DATA-ONLY'}</span>
            <span class="mb-pill">NY OPEN: 09:30 ET / 01:30 AEDT</span>
        </div>
    </div>
    """
    st.markdown(header_html, unsafe_allow_html=True)

    col_a, col_b, col_c = st.columns([2.2, 2.0, 5.8])
    with col_a:
        run_full_ai = st.button("\u26a1 Generate Daily Briefing", type="primary", use_container_width=True)
    with col_b:
        run_no_ai = st.button("\U0001f4e5 Fetch Data Only", use_container_width=True)

    if run_full_ai or run_no_ai:
        with st.spinner("Fetching market data, option-chain GEX, news, calendar, and running Gemini analysis..."):
            prev_key = os.environ.get("GEMINI_API_KEY")
            os.environ["GEMINI_API_KEY"] = "" if run_no_ai else (cfg.gemini_api_key or prev_key or "")
            try:
                raw_out = run_pipeline(str(ROOT / "config"), output_format=None)
            finally:
                os.environ["GEMINI_API_KEY"] = prev_key if prev_key is not None else ""
            parsed = json.loads(raw_out) if isinstance(raw_out, str) else raw_out
            _save_json(LATEST_REPORT_PATH, parsed)
            st.session_state["report_data"] = parsed

            gex_fresh = fetch_all_gex()
            _save_json(LATEST_GEX_PATH, gex_fresh)
            st.session_state["gex_data"] = gex_fresh

    report_bundle = st.session_state.get("report_data") or _load_saved_json(LATEST_REPORT_PATH)
    gex_data = st.session_state.get("gex_data") or _load_saved_json(LATEST_GEX_PATH, default=[])

    report = (report_bundle or {}).get("report", {})
    snapshot = (report_bundle or {}).get("snapshot", {})
    calendar = (report_bundle or {}).get("calendar", [])
    memo = report.get("_editorial_memo", {})
    prices = snapshot.get("prices", {})

    # Top Styled KPI Strip
    kpi_candidates = [
        ("Nasdaq 100 (NQ)", ["Nasdaq 100 Fut (NQ)", "Nasdaq 100"]),
        ("S&P 500 (ES)", ["S&P 500 Fut (ES)", "S&P 500"]),
        ("Gold (GC)", ["Gold Fut (GC)", "Gold"]),
        ("VIX Volatility", ["VIX"]),
        ("US 10Y Yield", ["US 10Y Yield", "US 10Y"]),
    ]
    active_kpis = []
    for display_label, aliases in kpi_candidates:
        c_val = _extract_close(prices, aliases)
        p_val = _extract_pct(prices, aliases)
        if c_val is not None:
            active_kpis.append((display_label, c_val, p_val))

    if active_kpis:
        kpi_cols = st.columns(len(active_kpis))
        for idx, (label, close_val, chg_val) in enumerate(active_kpis):
            val_str = f"{close_val:,.2f}%" if "Yield" in label else f"{close_val:,.2f}"
            if chg_val is None:
                delta_html = '<span class="delta-flat">0.00%</span>'
            elif chg_val > 0:
                delta_html = f'<span class="delta-pos">+{chg_val:.2f}%</span>'
            elif chg_val < 0:
                delta_html = f'<span class="delta-neg">{chg_val:.2f}%</span>'
            else:
                delta_html = '<span class="delta-flat">0.00%</span>'

            card_html = f"""
            <div class="kpi-card">
                <div class="kpi-label">{_esc(label)}</div>
                <div class="kpi-row">
                    <span class="kpi-value">{_esc(val_str)}</span>
                    {delta_html}
                </div>
            </div>
            """
            kpi_cols[idx].markdown(card_html, unsafe_allow_html=True)
        st.write("")

    bias_score = _compute_daily_bias_score(report, prices, gex_data)

    tab_lean, tab_desk, tab_cal, tab_longterm = st.tabs([
        "\U0001f9ed Pre-NY Lean & GEX",
        "\U0001f3af Trading Desk (Full AI Brief)",
        "\U0001f4c5 Economic Calendar",
        "\U0001f331 Long-Term Screener (2\u20135+ Yrs)",
    ])

    with tab_lean:
        if not report_bundle:
            st.info("No saved report yet. Click **\u26a1 Generate Daily Briefing** above to run your first scan.")
        else:
            lean = _build_pre_ny_lean(
                prices=prices,
                regime=memo.get("regime", ""),
                focus_items=report.get("today_focus", []),
                contrarian=memo.get("contrarian_angle", ""),
            )

            vix_txt = f"{lean['vix_px']:.2f}" if isinstance(lean["vix_px"], (int, float)) else "N/A"
            vix_chg_txt = f" ({lean['vix_chg']:+.2f}%)" if isinstance(lean["vix_chg"], (int, float)) else ""
            ten_y_txt = f"{lean['ten_y']:.2f}%" if isinstance(lean["ten_y"], (int, float)) else "N/A"

            hero_html = f"""
            <div class="lean-hero {lean['lean_style']}">
                <div class="lean-badge">
                    {_esc(lean['lean_tag'])} &middot; {bias_score['bullish_pct']}% BULL / {bias_score['bearish_pct']}% BEAR &middot; REGIME: {_esc(lean['regime'].upper())} &middot; VIX: {_esc(vix_txt)}{_esc(vix_chg_txt)} &middot; 10Y: {_esc(ten_y_txt)}
                </div>
                <div class="lean-title">{_esc(lean['lean_title'])}</div>
                <p class="lean-desc">{_esc(lean['lean_summary'])}</p>
            </div>
            """
            st.markdown(hero_html, unsafe_allow_html=True)

            # Dealer Gamma Exposure (GEX) Section
            g_head1, g_head2 = st.columns([4.5, 1.5])
            with g_head1:
                st.markdown("#### \u0393 Dealer Gamma Exposure (GEX \u2014 ES / NQ / Gold Proxies)")
            with g_head2:
                if st.button("\U0001f504 Refresh Gamma Exposure", use_container_width=True):
                    with st.spinner("Calculating near-term option chain GEX..."):
                        gex_data = fetch_all_gex()
                        _save_json(LATEST_GEX_PATH, gex_data)
                        st.session_state["gex_data"] = gex_data

            _render_gex_section(gex_data)
            st.caption(
                "Estimated from near-term SPY, QQQ, and GLD option chains (standard dealer convention: +GEX suppresses volatility / mean-reverts; -GEX amplifies directional swings)."
            )

            if lean["focus_items"]:
                st.markdown("#### \U0001f511 Key Catalysts & Levels Before NY Open")
                f_cols = st.columns(len(lean["focus_items"]))
                for idx, item in enumerate(lean["focus_items"]):
                    f_cols[idx].markdown(
                        f'<div class="desk-card"><div style="font-size:0.74rem; color:#00D4AA; font-weight:700; margin-bottom:4px;">CATALYST #{idx + 1}</div><div style="color:#F1F5F9; font-size:0.9rem;">{_esc(item)}</div></div>',
                        unsafe_allow_html=True,
                    )
                st.write("")

            if lean["contrarian"]:
                st.info(f"**Contrarian / Cross-Asset Signal:** {lean['contrarian']}")

            st.markdown("#### \U0001f4ca Sector Relative Strength & Trade Angles")
            if lean["ranked_sectors"]:
                st.dataframe(
                    pd.DataFrame(lean["ranked_sectors"]),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Last Chg %": st.column_config.NumberColumn(format="%+.2f%%"),
                        "Relative Momentum": st.column_config.ProgressColumn(
                            min_value=0.0,
                            max_value=100.0,
                            format="%.0f",
                        ),
                    },
                )

            st.markdown("#### \u20bf Crypto Spot & Futures Playbook")
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown(
                    '<div class="desk-card"><h4>\u26a1 Crypto Futures / Intraday</h4>'
                    '<ul style="color:#CBD5E1; font-size:0.9rem; padding-left:18px; margin-bottom:0;">'
                    '<li style="margin-bottom:6px;">Track correlation with <b>NQ (NQ=F)</b> and <b>VIX</b> \u2014 sharp equity unwinds often trigger correlated leverage flushes and stop sweeps.</li>'
                    '<li>Avoid chasing extended moves right into major macro prints; wait for session sweeps and structure confirmation.</li>'
                    '</ul></div>',
                    unsafe_allow_html=True,
                )
            with c_right:
                st.markdown(
                    '<div class="desk-card"><h4>\U0001f6e1\ufe0f Spot Crypto Accumulation (BTC / ETH / SOL)</h4>'
                    '<ul style="color:#CBD5E1; font-size:0.9rem; padding-left:18px; margin-bottom:0;">'
                    '<li style="margin-bottom:6px;">Monitor spot ETF flow direction and macro liquidity rather than over-leveraging short-term bounces.</li>'
                    '<li>Stagger spot entries on higher-timeframe demand pullbacks for multi-year horizons.</li>'
                    '</ul></div>',
                    unsafe_allow_html=True,
                )

            positioning = report.get("positioning", [])
            if positioning:
                st.write("")
                st.markdown("#### \U0001f3af AI Positioning & Watchlist")
                st.dataframe(pd.DataFrame(positioning), use_container_width=True, hide_index=True)

    with tab_desk:
        if not report_bundle:
            st.info("No saved report yet. Click **\u26a1 Generate Daily Briefing** above to run your first scan.")
        else:
            regime = memo.get("regime", "n/a")
            st.subheader(report.get("tagline", "Daily Market Briefing"))
            st.caption(f"Detected Regime: `{regime}` \u00b7 Generated: `{report_bundle.get('generated_at', '')}`")

            # Bullish / Bearish Percentage Gauge
            _render_bias_meter(bias_score, subtitle="Daily Briefing Directional Bias")

            focus_items = report.get("today_focus", [])
            if focus_items:
                st.markdown("#### Today's Focus & Key Levels")
                for item in focus_items:
                    st.markdown(f"- {item}")

            if memo.get("contrarian_angle"):
                st.info(f"**Contrarian Angle:** {memo['contrarian_angle']}")

            st.markdown("#### Deep-Dive Issues")
            for issue in report.get("analysis", []):
                title = f"{issue.get('emoji', '\u2022')} {issue.get('title', 'Issue')}"
                with st.expander(title, expanded=True):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**What Happened**")
                        for line in issue.get("what_happened", []):
                            st.markdown(f"- {line}")
                        st.markdown("**Contradiction**")
                        for line in issue.get("contradiction", []):
                            st.markdown(f"- {line}")
                    with c2:
                        st.markdown("**Market Reaction**")
                        for line in issue.get("market_reaction", []):
                            st.markdown(f"- {line}")
                        st.markdown("**Desk View**")
                        for line in issue.get("our_view", []):
                            st.markdown(f"- {line}")

            with st.expander("Raw Market Snapshot Text"):
                st.text(snapshot.get("text", ""))

    with tab_cal:
        if not calendar:
            st.info("No economic calendar items in the latest run.")
        else:
            cal_df = pd.DataFrame(calendar)
            impacts = sorted(cal_df["impact"].dropna().unique().tolist()) if "impact" in cal_df else []
            selected_impacts = st.multiselect("Filter by Impact", options=impacts, default=impacts)
            filtered = cal_df[cal_df["impact"].isin(selected_impacts)] if selected_impacts else cal_df
            st.dataframe(filtered, use_container_width=True, hide_index=True)

    with tab_longterm:
        st.subheader("\U0001f4ac Ask the Long-Term Investment Analyst (Score /100, Pros & Cons)")
        st.caption(
            "Ask about any stock, crypto asset, or multi-year risk (e.g., *'AMD \u2014 rate out of 100 and tell me if I should invest now or wait'* "
            "or *'Rate NEARUSDT out of 100 with pros and cons'*)."
        )

        with st.form("longterm_qa_form", clear_on_submit=False):
            q_col1, q_col2 = st.columns([1.2, 3.8])
            with q_col1:
                ticker_box = st.text_input(
                    "Ticker (optional)",
                    placeholder="e.g. AMD, NEAR-USD, BTC-USD",
                )
            with q_col2:
                question_box = st.text_input(
                    "Your Long-Term Question",
                    placeholder="e.g. Rate AMD out of 100 right now: pros, cons, and whether to invest now or wait",
                )
            use_search_box = st.checkbox(
                "\U0001f310 Ground with Google Search (requires paid Gemini API billing)",
                value=False,
            )
            submitted = st.form_submit_button("\U0001f9e0 Analyze & Score (/100)", type="primary")

        if submitted:
            clean_q = question_box.strip()
            if not clean_q and ticker_box.strip():
                clean_q = (
                    f"Evaluate {ticker_box.strip().upper()} as a 2 to 5+ year investment right now. "
                    "Give a rating out of 100, key pros and cons, whether to invest now or wait, and explain the thesis and valuation."
                )
            if not clean_q:
                st.warning("Enter a ticker or a question first.")
            else:
                with st.spinner("Pulling live metrics, evaluating pros & cons, and scoring thesis..."):
                    qa_res = analyze_longterm_query(
                        api_key=cfg.gemini_api_key,
                        model=cfg.model,
                        question=clean_q,
                        ticker_input=ticker_box,
                        market_context=snapshot.get("text", ""),
                        use_search=use_search_box,
                    )
                    entry = {
                        "asked_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "ticker": ticker_box.strip().upper(),
                        "question": clean_q,
                        "result": qa_res,
                    }
                    history = _load_saved_json(LT_QA_HISTORY_PATH, default=[])
                    history.insert(0, entry)
                    history = history[:15]
                    _save_json(LT_QA_HISTORY_PATH, history)
                    st.session_state["lt_qa_history"] = history

        qa_history = st.session_state.get("lt_qa_history") or _load_saved_json(LT_QA_HISTORY_PATH, default=[])
        if qa_history:
            st.markdown("### Latest Research & Score")
            _render_qa_card(qa_history[0])

            if len(qa_history) > 1:
                with st.expander(f"Previous Long-Term Research Queries ({len(qa_history) - 1})"):
                    for past_entry in qa_history[1:]:
                        _render_qa_card(past_entry)
                        st.divider()

        st.divider()
        st.subheader("\U0001f4cb Watchlist Batch Screener (2\u20135+ Years)")
        tickers = cfg.portfolio.model_dump().get("longterm_stocks", ["NVDA", "MSFT", "GOOGL", "AMZN"])
        st.caption(f"Tracked Long-Term Equity Tickers (`config/portfolio.json`): `{', '.join(tickers)}`")

        if st.button("\U0001f50d Scan Entire Long-Term Watchlist"):
            with st.spinner("Pulling yfinance fundamentals and generating multi-year theses..."):
                fundamentals = fetch_stock_fundamentals(tickers)
                spot_summary = json.dumps(
                    [h for h in cfg.portfolio.model_dump().get("holdings", []) if "Crypto" in h.get("category", "")],
                    indent=2,
                )
                lt_result = run_longterm_thesis(
                    api_key=cfg.gemini_api_key,
                    model=cfg.model,
                    fundamentals=fundamentals,
                    spot_crypto_summary=spot_summary,
                    market_context=snapshot.get("text", ""),
                )
                payload = {"fundamentals": fundamentals, "thesis": lt_result}
                _save_json(LATEST_LT_PATH, payload)
                st.session_state["lt_data"] = payload

        lt_bundle = st.session_state.get("lt_data") or _load_saved_json(LATEST_LT_PATH)
        if lt_bundle:
            fund_rows = lt_bundle.get("fundamentals", [])
            if fund_rows:
                st.markdown("### Valuation & Drawdown Snapshot")
                st.dataframe(pd.DataFrame(fund_rows), use_container_width=True, hide_index=True)

            thesis_obj = lt_bundle.get("thesis", {})
            if thesis_obj.get("macro_long_term_view"):
                st.markdown("### Secular Multi-Year View")
                st.write(thesis_obj["macro_long_term_view"])

            eq_ideas = thesis_obj.get("equity_ideas", [])
            if eq_ideas:
                st.markdown("### Individual Stocks (2\u20135+ Year Horizon)")
                st.dataframe(pd.DataFrame(eq_ideas), use_container_width=True, hide_index=True)

            crypto_ideas = thesis_obj.get("spot_crypto_ideas", [])
            if crypto_ideas:
                st.markdown("### Spot Crypto Accumulation")
                st.dataframe(pd.DataFrame(crypto_ideas), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()