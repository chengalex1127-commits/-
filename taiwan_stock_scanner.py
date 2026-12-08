# -*- coding: utf-8 -*-
"""
台股均線訊號掃描器
安裝：

    pip install streamlit yfinance pandas numpy plotly
執行：
    streamlit run taiwan_stock_scanner.py

說明：
- 數字代號預設視為上市股票（.TW）；上櫃股票請明確輸入 .TWO
- 訊號以日線收盤資料計算，不代表可在該收盤價成交
- 本程式是研究工具，不構成投資建議
"""

from __future__ import annotations

import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


# ---------------------------------------------------------------------
# Streamlit 設定
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="台股均線訊號掃描器",
    page_icon="📈",
    layout="wide",
)

CACHE_TTL = 60 * 60
DATA_PERIOD = "3y"
STALE_DAYS = 14

DEFAULT_WATCH = {
    "2330.TW": [20, 60, 120],
    "2317.TW": [20, 60],
    "2454.TW": [20, 60],
    "2308.TW": [20, 60],
    "2382.TW": [20, 60],
    "3231.TW": [20, 60],
    "2303.TW": [20, 60],
    "3711.TW": [20, 60],
    "2379.TW": [20, 60],
    "3034.TW": [20, 60],
    "3017.TW": [20, 60],
    "2345.TW": [20, 60],
    "0050.TW": [20, 60],
    "0056.TW": [20, 60],
    "006208.TW": [20, 60],
    "00919.TW": [20, 60],
    "5274.TWO": [20, 60],
    "6488.TWO": [20, 60],
    "^TWII": [20, 60],
}

NAMES = {
    "2330.TW": "台積電",
    "2317.TW": "鴻海",
    "2454.TW": "聯發科",
    "2308.TW": "台達電",
    "2382.TW": "廣達",
    "3231.TW": "緯創",
    "2303.TW": "聯電",
    "3711.TW": "日月光投控",
    "2379.TW": "瑞昱",
    "3034.TW": "聯詠",
    "3017.TW": "奇鋐",
    "2345.TW": "智邦",
    "0050.TW": "元大台灣50",
    "0056.TW": "元大高股息",
    "006208.TW": "富邦台50",
    "00919.TW": "群益台灣精選高息",
    "5274.TWO": "信驊",
    "6488.TWO": "環球晶",
    "^TWII": "加權指數",
}

DEFAULT_TEXT = "\n".join(
    f"{ticker}: {', '.join(map(str, periods))}"
    for ticker, periods in DEFAULT_WATCH.items()
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; max-width: 1450px;}
    .hero {
        padding: 24px 28px; border-radius: 16px; margin-bottom: 18px;
        background: linear-gradient(120deg, #10251d, #14243a);
        border: 1px solid #294239;
    }
    .hero h1 {margin: 0; font-size: 2rem;}
    .hero p {margin: 6px 0 0; color: #b6c7c0;}
    .metric {
        padding: 16px; border-radius: 13px; border: 1px solid #344054;
        background: #111827; min-height: 100px;
    }
    .metric-label {color: #aab4c3; font-size: .9rem;}
    .metric-value {font-size: 2rem; font-weight: 800;}
    .buy {color: #4ade80;} .sell {color: #fb7185;}
    .watch {color: #fbbf24;} .hold {color: #60a5fa;}
    .muted {color: #9ca3af;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# 代號與觀察清單
# ---------------------------------------------------------------------
def normalize_ticker(raw: str) -> str:
    """數字代號預設上市 .TW；上櫃請輸入 4 碼代號.TWO。"""
    ticker = raw.strip().upper()
    if not ticker:
        return ""
    if ticker.isdigit():
        return f"{ticker}.TW"
    return ticker


def parse_watch(text: str) -> dict[str, list[int]]:
    watch: dict[str, list[int]] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"第 {line_no} 行格式錯誤，請使用「代號: 20, 60」。")
        raw_ticker, raw_periods = line.split(":", 1)
        ticker = normalize_ticker(raw_ticker)
        if not ticker:
            continue

        # 僅接受常見 Yahoo Finance 台股格式及台股加權指數
        if ticker != "^TWII" and not re.fullmatch(r"\d{4,6}\.(TW|TWO)", ticker):
            raise ValueError(
                f"第 {line_no} 行代號「{ticker}」格式不正確。"
                "上市請用 2330 或 2330.TW；上櫃請用 5274.TWO。"
            )

        periods = []
        for item in raw_periods.replace("，", ",").split(","):
            item = item.strip()
            if not item:
                continue
            if not item.isdigit():
                raise ValueError(f"第 {line_no} 行均線週期「{item}」不是正整數。")
            n = int(item)
            if not 2 <= n <= 250:
                raise ValueError(f"第 {line_no} 行均線週期需介於 2 至 250。")
            periods.append(n)

        if not periods:
            raise ValueError(f"第 {line_no} 行沒有有效的均線週期。")
        watch[ticker] = sorted(set(periods))

    return watch


# ---------------------------------------------------------------------
# Yahoo Finance 資料處理
# ---------------------------------------------------------------------
def _flatten_yfinance_frame(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()

    df = raw.copy()

    if isinstance(df.columns, pd.MultiIndex):
        # yfinance 不同版本可能將 ticker 放在第一層或第二層
        if ticker in df.columns.get_level_values(0):
            df = df[ticker]
        elif ticker in df.columns.get_level_values(1):
            df = df.xs(ticker, axis=1, level=1)
        else:
            # 單一 ticker 有時仍會回傳 MultiIndex
            matched = None
            for level in range(df.columns.nlevels):
                values = set(map(str, df.columns.get_level_values(level)))
                if {"Close", "Volume"}.issubset(values):
                    matched = level
                    break
            if matched is None:
                return pd.DataFrame()
            df.columns = df.columns.get_level_values(matched)

    df.columns = [str(c).title() for c in df.columns]
    required = ["Close"]
    if not set(required).issubset(df.columns):
        return pd.DataFrame()

    # 不使用整列 dropna，避免 Volume 缺值時把有效收盤價一併刪除
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    df = df.dropna(subset=["Close"]).copy()

    if "Volume" not in df.columns:
        df["Volume"] = 0
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0)
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Close"])
    return df if len(df) >= 5 else pd.DataFrame()


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def fetch_one_ticker(ticker: str) -> tuple[pd.DataFrame | None, str]:
    """單檔下載並快取；避免批次下載的 MultiIndex 對應錯誤污染整批資料。"""
    last_error = ""
    for attempt in range(2):
        try:
            raw = yf.download(
                ticker,
                period=DATA_PERIOD,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
                timeout=20,
            )
            df = _flatten_yfinance_frame(raw, ticker)
            if not df.empty:
                return df, ""
            last_error = "Yahoo Finance 沒有回傳足夠的日線資料。"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"

        if attempt == 0:
            time.sleep(1)

    return None, last_error or "下載失敗。"


def check_data_freshness(df: pd.DataFrame) -> str | None:
    if df.empty:
        return "沒有有效資料。"

    last_date = pd.Timestamp(df.index[-1])
    if last_date.tzinfo is not None:
        last_date = last_date.tz_localize(None)

    today = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None).normalize()
    age = (today - last_date.normalize()).days

    # 不以相鄰日期差判斷缺口，避免台股週末、國定假日及農曆年長假誤報
    if age > STALE_DAYS:
        return f"資料可能過期：最後交易日 {last_date.date()}，距今 {age} 天。"
    return None


# ---------------------------------------------------------------------
# 均線訊號引擎
# ---------------------------------------------------------------------
def volume_confirmation(
    volume: pd.Series, index: int, lookback: int = 20, multiplier: float = 1.0
) -> tuple[bool, bool]:
    """
    回傳 (是否放量, 是否有可用量能資料)。
    比較當日成交量與前 lookback 個交易日均量，避免把當日量放入基準。
    """
    current = float(volume.iloc[index]) if pd.notna(volume.iloc[index]) else 0.0
    history = volume.iloc[max(0, index - lookback):index]
    history = history[history > 0]

    if current <= 0 or len(history) < min(10, lookback):
        return False, False

    average = float(history.mean())
    if average <= 0:
        return False, False
    return current > average * multiplier, True


def calculate_position(
    close: pd.Series,
    volume: pd.Series,
    period: int,
    volume_multiplier: float = 1.0,
    near_ma_pct: float = 0.5,
) -> pd.DataFrame:
    """
    狀態定義：
    0.00 = 空手
    0.50 = 突破初步部位，等待確認
    0.75 = 確認續漲但未放量
    1.00 = 確認續漲且放量（或無可用量能資料）

    突破後第一個交易日：
      - 收盤續漲且仍在均線上：確認
      - 未續漲但仍在均線上、且距均線不超過 near_ma_pct：延長觀察一天
      - 其他：視為未確認突破，回到空手

    持有期間：
      - 均線下方且當日下跌：先觀察一天
      - 下一個交易日仍續跌：出場
    """
    ma = close.rolling(period, min_periods=period).mean()
    above = close > ma

    n = len(close)
    positions = np.zeros(n, dtype=float)
    events = [""] * n
    notes = [""] * n

    position = 0.0
    pending = None  # None / "breakout" / "retest" / "exit"

    for i in range(1, n):
        current_close = float(close.iloc[i])
        previous_close = float(close.iloc[i - 1])
        current_ma = ma.iloc[i]
        previous_ma = ma.iloc[i - 1]

        if pd.isna(current_ma) or pd.isna(previous_ma):
            positions[i] = position
            continue

        is_above = current_close > float(current_ma)
        is_rising = current_close > previous_close
        distance_pct = (current_close / float(current_ma) - 1) * 100

        # 先處理前一交易日留下的待確認狀態
        if pending == "breakout":
            if is_above and is_rising:
                high_volume, has_volume = volume_confirmation(
                    volume, i, multiplier=volume_multiplier
                )
                position = 1.0 if (high_volume or not has_volume) else 0.75
                events[i] = "confirm"
                notes[i] = (
                    "突破續漲且放量確認"
                    if high_volume
                    else "突破續漲確認；量能未達均量" if has_volume
                    else "突破續漲確認；無可用量能資料"
                )
                pending = None
            elif is_above and distance_pct <= near_ma_pct:
                position = 0.50
                events[i] = "watch"
                notes[i] = "收盤仍在均線上且貼近均線，延長觀察一天"
                pending = "retest"
            else:
                position = 0.0
                events[i] = "false_break"
                notes[i] = "突破未能續漲，判定為未確認突破"
                pending = None

        elif pending == "retest":
            if is_above and is_rising:
                high_volume, has_volume = volume_confirmation(
                    volume, i, multiplier=volume_multiplier
                )
                position = 1.0 if (high_volume or not has_volume) else 0.75
                events[i] = "confirm"
                notes[i] = "回測後重新續漲，確認突破"
            else:
                position = 0.0
                events[i] = "false_break"
                notes[i] = "延長觀察後仍未續漲，判定假突破"
            pending = None

        elif pending == "exit":
            if not is_above and not is_rising:
                position = 0.0
                events[i] = "exit"
                notes[i] = "均線下方連續續跌，確認出場"
            else:
                events[i] = "hold"
                notes[i] = "跌破後未續跌，暫時續抱"
            pending = None

        # 沒有待確認事件時，尋找新的突破或出場條件
        if pending is None and events[i] == "":
            crossed_up = (
                is_above
                and close.iloc[i - 1] <= ma.iloc[i - 1]
                and not pd.isna(ma.iloc[i - 1])
            )

            if position == 0.0 and crossed_up:
                position = 0.50
                pending = "breakout"
                events[i] = "breakout"
                notes[i] = "今日收盤突破均線，建立 50% 初步部位"
            elif position > 0 and not is_above and not is_rising:
                pending = "exit"
                events[i] = "watch_exit"
                notes[i] = "跌破均線且當日下跌，等待下一交易日確認"
            elif position > 0:
                events[i] = "hold"
                notes[i] = f"持有部位 {position:.0%}"
            else:
                events[i] = "flat"
                notes[i] = "目前空手"

        positions[i] = position

    return pd.DataFrame(
        {
            "MA": ma,
            "Above": above,
            "Position": positions,
            "Event": events,
            "Note": notes,
        },
        index=close.index,
    )


def scan_stock(ticker: str, df: pd.DataFrame, periods: list[int]) -> dict:
    freshness_problem = check_data_freshness(df)
    if freshness_problem:
        return {"ticker": ticker, "problem": freshness_problem}

    close = df["Close"].astype(float)
    volume = df["Volume"].astype(float)
    if len(close) < max(periods) + 5:
        return {
            "ticker": ticker,
            "problem": f"資料不足：至少需要 {max(periods) + 5} 個交易日，目前 {len(close)} 日。",
        }

    last_date = pd.Timestamp(df.index[-1])
    if last_date.tzinfo is not None:
        last_date = last_date.tz_localize(None)

    rows = []
    actions = []

    for period in periods:
        signal = calculate_position(close, volume, period)
        current = signal.iloc[-1]
        previous = signal.iloc[-2]
        event = current["Event"]
        position = float(current["Position"])
        distance = (float(close.iloc[-1]) / float(current["MA"]) - 1) * 100

        if event == "breakout":
            kind, label = "buy", "突破均線：初步進場 50%"
            actions.append(("buy", f"{ticker} MA{period} 初步進場"))
        elif event == "confirm":
            kind, label = "buy", f"突破確認：持有部位 {position:.0%}"
            actions.append(("buy", f"{ticker} MA{period} 突破確認"))
        elif event == "false_break":
            kind, label = "sell", "突破失敗：取消初步部位"
            actions.append(("sell", f"{ticker} MA{period} 假突破"))
        elif event == "exit":
            kind, label = "sell", "均線下方續跌：確認出場"
            actions.append(("sell", f"{ticker} MA{period} 確認出場"))
        elif event in ("watch", "watch_exit"):
            kind, label = "watch", current["Note"]
            actions.append(("watch", f"{ticker} MA{period} {label}"))
        elif position > 0:
            kind, label = "hold", f"續抱 {position:.0%}"
        else:
            kind, label = "flat", "空手"

        rows.append(
            {
                "period": period,
                "above": bool(current["Above"]),
                "distance": distance,
                "position": position,
                "kind": kind,
                "label": label,
                "note": current["Note"],
            }
        )

    recent_volume = volume.tail(20)
    has_volume = bool((recent_volume > 0).sum() >= 10)
    last_close = float(close.iloc[-1])
    previous_close = float(close.iloc[-2])

    chart = pd.DataFrame(index=df.index)
    chart["收盤價"] = close
    for period in periods:
        chart[f"MA{period}"] = close.rolling(period).mean()

    return {
        "ticker": ticker,
        "name": NAMES.get(ticker, ""),
        "close": last_close,
        "change_pct": (last_close / previous_close - 1) * 100,
        "date": last_date.date(),
        "has_volume": has_volume,
        "volume": float(volume.iloc[-1]),
        "rows": rows,
        "actions": actions,
        "chart": chart.tail(180),
    }


# ---------------------------------------------------------------------
# 顯示元件
# ---------------------------------------------------------------------
def metric_card(label: str, value: int, color: str) -> None:
    st.markdown(
        f"""
        <div class="metric">
          <div class="metric-label">{label}</div>
          <div class="metric-value {color}">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stock_card(result: dict, category: str) -> None:
    ticker = result["ticker"]
    change = result["change_pct"]
    change_color = "buy" if change >= 0 else "sell"

    with st.container(border=True):
        left, right = st.columns([2, 1])
        with left:
            st.subheader(f"{ticker}  {result['name']}")
            st.caption(f"資料日期：{result['date']}")
        with right:
            st.metric(
                "最新收盤價",
                f"{result['close']:,.2f}",
                f"{change:+.2f}%",
            )

        table = pd.DataFrame(
            [
                {
                    "均線": f"MA{x['period']}",
                    "位置": "站上" if x["above"] else "跌破",
                    "距離均線": f"{x['distance']:+.2f}%",
                    "策略部位": f"{x['position']:.0%}",
                    "訊號": x["label"],
                }
                for x in result["rows"]
            ]
        )
        st.dataframe(table, use_container_width=True, hide_index=True)

        if not result["has_volume"]:
            st.caption("量能資料不足或無成交量，本次訊號不使用成交量確認。")

        with st.expander(f"{ticker} 技術走勢圖（近 180 個交易日）"):
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=result["chart"].index,
                    y=result["chart"]["收盤價"],
                    name="收盤價",
                    line=dict(width=2),
                )
            )
            for column in result["chart"].columns:
                if column.startswith("MA"):
                    fig.add_trace(
                        go.Scatter(
                            x=result["chart"].index,
                            y=result["chart"][column],
                            name=column,
                            line=dict(width=1),
                        )
                    )
            fig.update_layout(
                height=380,
                margin=dict(l=10, r=10, t=30, b=10),
                hovermode="x unified",
                legend=dict(orientation="h"),
            )
            st.plotly_chart(
                fig,
                use_container_width=True,
                key=f"stock_chart_{category}_{ticker}",
            )
            
def render_group(results: list[dict], category: str) -> None:
    selected = []
    for result in results:
        if category == "all":
            selected.append(result)
        elif any(kind == category for kind, _ in result["actions"]):
            selected.append(result)

    if not selected:
        st.info("目前沒有符合條件的股票。")
        return

    for result in selected:
        render_stock_card(result, category)


# ---------------------------------------------------------------------
# 側邊欄
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ 掃描設定")
    st.caption(
        "每行一檔，格式：代號: 均線週期。"
        "例如 2330: 20, 60；上櫃請輸入 5274.TWO。"
    )
    watch_text = st.text_area("台股觀察清單", DEFAULT_TEXT, height=430)

    if st.button("清除資料快取", use_container_width=True):
        fetch_one_ticker.clear()
        st.success("快取已清除。")

    st.divider()
    st.caption("資料來源：Yahoo Finance")
    st.caption("快取時間：1 小時")
    st.caption("分析週期：日線")


# ---------------------------------------------------------------------
# 主畫面與掃描流程
# ---------------------------------------------------------------------
now_tw = datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M")

st.markdown(
    f"""
    <div class="hero">
      <h1>📈 台股均線訊號掃描器</h1>
      <p>突破確認・假突破過濾・跌破續跌出場｜台北時間 {now_tw}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

scan_col, clear_col = st.columns([3, 1])
with scan_col:
    run_scan = st.button(
        "🚀 開始掃描台股",
        type="primary",
        use_container_width=True,
    )
with clear_col:
    clear_result = st.button("清除畫面結果", use_container_width=True)

if clear_result:
    st.session_state.pop("scan_result", None)
    st.rerun()

if run_scan:
    try:
        watch = parse_watch(watch_text)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    if not watch:
        st.warning("請至少輸入一檔台股代號。")
        st.stop()

    data_by_ticker = {}
    errors = {}

    progress = st.progress(0, text="準備下載台股日線資料...")
    total = len(watch)

    for i, ticker in enumerate(watch):
        progress.progress(
            (i + 1) / total,
            text=f"下載資料：{ticker}（{i + 1}/{total}）",
        )
        df, error = fetch_one_ticker(ticker)
        if df is None:
            errors[ticker] = error
        else:
            data_by_ticker[ticker] = df

    progress.empty()

    results = []
    problems = []

    for ticker, periods in watch.items():
        if ticker not in data_by_ticker:
            problems.append(f"{ticker}：{errors.get(ticker, '資料下載失敗')}")
            continue

        try:
            result = scan_stock(ticker, data_by_ticker[ticker], periods)
            if "problem" in result:
                problems.append(f"{ticker}：{result['problem']}")
            else:
                results.append(result)
        except Exception as exc:
            problems.append(
                f"{ticker}：計算失敗（{type(exc).__name__}: {exc}）"
            )

    st.session_state["scan_result"] = {
        "results": results,
        "problems": problems,
        "total": total,
    }

scan_result = st.session_state.get("scan_result")

if scan_result is None:
    st.info("請按「開始掃描台股」取得最新日線訊號。")
    st.stop()

results = scan_result["results"]
problems = scan_result["problems"]

buy_count = sum(
    1 for result in results for kind, _ in result["actions"] if kind == "buy"
)
sell_count = sum(
    1 for result in results for kind, _ in result["actions"] if kind == "sell"
)
watch_count = sum(
    1 for result in results for kind, _ in result["actions"] if kind == "watch"
)

m1, m2, m3, m4 = st.columns(4)
with m1:
    metric_card("買進／突破確認", buy_count, "buy")
with m2:
    metric_card("賣出／出場", sell_count, "sell")
with m3:
    metric_card("觀察", watch_count, "watch")
with m4:
    metric_card("成功取得資料", len(results), "hold")

st.subheader("今日訊號摘要")

summary_cols = st.columns(3)
for col, category, title, css in [
    (summary_cols[0], "buy", "🟢 買進／確認", "buy"),
    (summary_cols[1], "sell", "🔴 賣出／出場", "sell"),
    (summary_cols[2], "watch", "🟡 觀察", "watch"),
]:
    with col:
        st.markdown(f"**{title}**")
        messages = [
            message
            for result in results
            for kind, message in result["actions"]
            if kind == category
        ]
        if messages:
            for message in messages:
                st.write(f"• {message}")
        else:
            st.caption("無")

st.caption(
    "訊號以最近一個可取得的日線收盤資料計算；"
    "不代表可於該價格成交，也未計入交易稅、手續費、滑價及漲跌停限制。"
)

if problems:
    with st.expander(f"⚠️ 資料問題（{len(problems)} 檔）"):
        for problem in problems:
            st.write(f"• {problem}")

st.subheader("個股明細")

tab_buy, tab_sell, tab_watch, tab_all = st.tabs(
    ["🟢 買進／確認", "🔴 賣出／出場", "🟡 觀察", "📋 全部股票"]
)

with tab_buy:
    render_group(results, "buy")
with tab_sell:
    render_group(results, "sell")
with tab_watch:
    render_group(results, "watch")
with tab_all:
    render_group(results, "all")
