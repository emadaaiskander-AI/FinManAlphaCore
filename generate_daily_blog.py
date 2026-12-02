from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
import subprocess
import sys
import re
import json
import traceback

import pandas as pd
import yfinance as yf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent
BLOG_DIR = PROJECT_DIR / "blog"
POSTS_DIR = BLOG_DIR / "posts"
DATA_DIR = BLOG_DIR / "data"

POSTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

TIMEZONE = ZoneInfo("America/Toronto")
today = datetime.now(TIMEZONE).strftime("%Y-%m-%d")

MAX_TOTAL_TICKERS = 2000
MIN_CONFIDENCE = 20
BENCHMARK = "SPY"
SECTOR_FILE = DATA_DIR / "sector_tickers.json"

print(f"Starting FinMan AlphaCore scan: {today}", flush=True)


SECTORS = {
    "Technology": [
        "AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "AMD", "ADBE", "CSCO", "ACN",
        "QCOM", "TXN", "IBM", "INTU", "NOW", "AMAT", "MU", "LRCX", "ADI", "PANW",
        "SNPS", "CDNS", "KLAC", "APH", "MSI", "NXPI", "FTNT", "ADSK", "ROP", "TEL",
        "WDAY", "MCHP", "ANET", "GLW", "ON", "DELL", "HPQ", "HPE", "FICO", "KEYS",
        "MPWR", "TER", "TYL", "NTAP", "ZBRA", "ENPH", "SWKS", "STX", "WDC", "GEN"
    ],
    "Healthcare": [
        "LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ABT", "ISRG", "DHR", "PFE",
        "AMGN", "BSX", "SYK", "GILD", "VRTX", "REGN", "MDT", "CI", "ELV", "BMY",
        "ZTS", "HCA", "CVS", "MCK", "COR", "BDX", "EW", "A", "IDXX", "IQV",
        "RMD", "DXCM", "MTD", "WST", "STE", "ALGN", "COO", "HOLX", "LH", "DGX",
        "MOH", "HUM", "CAH", "WAT", "TECH", "BAX", "INCY", "PODD", "MRNA", "BIIB"
    ],
    "Financials": [
        "JPM", "BAC", "WFC", "GS", "MS", "C", "BLK", "SCHW", "AXP", "SPGI",
        "MMC", "CB", "PGR", "AON", "ICE", "CME", "USB", "PNC", "COF", "TFC",
        "MCO", "AFL", "MET", "PRU", "ALL", "TRV", "AIG", "BK", "AMP", "MSCI",
        "DFS", "STT", "FITB", "HBAN", "RF", "CFG", "NDAQ", "BRO", "AJG", "WTW",
        "CINF", "L", "WRB", "MTB", "KEY", "SYF", "EG", "RJF", "TROW", "BEN"
    ],
    "Energy": [
        "XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX", "VLO", "OXY", "WMB",
        "KMI", "OKE", "HAL", "BKR", "FANG", "DVN", "HES", "CTRA", "EQT", "TRGP",
        "APA", "MRO", "MUR", "NOV", "CHRD", "MTDR", "RRC", "VNOM", "PR", "AR",
        "SM", "CIVI", "PBF", "SUN", "DINO", "PAA", "ET", "EPD", "MPLX", "WES",
        "ENB", "TRP", "CNQ", "SU", "IMO", "TOU.TO", "MEG.TO", "CVE", "OVV", "NFG"
    ],
    "Consumer": [
        "AMZN", "TSLA", "HD", "MCD", "LOW", "BKNG", "TJX", "SBUX", "NKE", "CMG",
        "ORLY", "AZO", "MAR", "HLT", "ROST", "YUM", "DHI", "LEN", "EBAY", "TSCO",
        "ULTA", "DRI", "BBY", "TGT", "F", "GM", "KMX", "POOL", "NVR", "PHM",
        "LULU", "DECK", "DPZ", "EXPE", "RCL", "CCL", "WYNN", "MGM", "CZR", "HAS",
        "BBWI", "TPR", "RL", "GPC", "LKQ", "BWA", "APTV", "ETSY", "MHK", "WHR"
    ],
    "Industrials": [
        "GE", "CAT", "RTX", "HON", "UNP", "BA", "ETN", "DE", "LMT", "UPS",
        "ADP", "TDG", "NOC", "GD", "ITW", "WM", "EMR", "PH", "CSX", "NSC",
        "FDX", "CARR", "JCI", "MMM", "ROK", "AME", "OTIS", "PCAR", "FAST", "CMI",
        "URI", "GWW", "IR", "PWR", "XYL", "HWM", "DOV", "VRSK", "CTAS", "EFX",
        "RSG", "WAB", "LHX", "TXT", "MAS", "ALLE", "GNRC", "AOS", "CHRW", "PAYX"
    ],
}


def load_sectors():
    if SECTOR_FILE.exists():
        print(f"Loading sectors from {SECTOR_FILE}", flush=True)
        return json.loads(
            SECTOR_FILE.read_text(encoding="utf-8")
        )

    print("Using fallback hardcoded SECTORS list", flush=True)
    return SECTORS


def extract(pattern, text, default="N/A"):
    match = re.search(pattern, text)
    return match.group(1).strip() if match else default


def safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def reliability_label(similar_count):
    if similar_count >= 100:
        return "High"
    if similar_count >= 25:
        return "Medium"
    return "Low"


def write_text_atomic(path, content):
    temporary_file = path.with_name(path.name + ".tmp")

    temporary_file.write_text(
        content,
        encoding="utf-8"
    )

    temporary_file.replace(path)


def write_json_atomic(path, data):
    write_text_atomic(
        path,
        json.dumps(data, indent=2)
    )


def run_prediction(ticker):
    result = subprocess.run(
        [
            sys.executable,
            "predict.py",
            "--ticker",
            ticker
        ],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        timeout=180,
    )

    output = result.stdout + "\n" + result.stderr

    if result.returncode != 0:
        raise RuntimeError(
            f"predict.py failed for {ticker}: "
            f"{output[-1500:]}"
        )

    similar_count = int(
        safe_float(
            extract(
                r"similar_count:\s*([0-9.]+)",
                output,
                "0"
            )
        )
    )

    return {
        "ticker": ticker,

        "latest_price": safe_float(
            extract(
                r"Latest Price:\s*\$?([0-9.]+)",
                output,
                "0"
            )
        ),

        "regime": extract(
            r"Current Regime:\s*(.+)",
            output
        ),

        "bias": extract(
            r"Bias:\s*(.+)",
            output
        ),

        "confidence": safe_float(
            extract(
                r"Confidence:\s*([0-9.]+)%",
                output,
                "0"
            )
        ),

        "mae": extract(
            r"Model MAE:\s*([0-9.]+)",
            output
        ),

        "expected_14_day_return": safe_float(
            extract(
                r"14 Trading Days\s+([\-0-9.]+)",
                output,
                "0"
            )
        ),

        "predicted_14_day_price": extract(
            r"14 Trading Days\s+[\-0-9.]+\s+\$?([0-9.]+)",
            output,
            "0"
        ),

        "similar_count": similar_count,

        "similar_success_rate": safe_float(
            extract(
                r"success_rate:\s*([0-9.]+)",
                output,
                "0"
            )
        ),

        "avg_similarity": safe_float(
            extract(
                r"avg_similarity:\s*([0-9.]+)",
                output,
                "0"
            )
        ),

        "reliability": reliability_label(
            similar_count
        ),

        "top_signal": extract(
            r"Top Signal\s*-+\s*(.+)",
            output
        ),

        "weakest_signal": extract(
            r"Weakest Signal\s*-+\s*(.+)",
            output
        ),
    }


def score_pick(p):
    return (
        p["confidence"] * 0.30
        + p["similar_success_rate"] * 0.30
        + p["expected_14_day_return"] * 0.20
        + min(p["similar_count"], 100) * 0.15
        + p["avg_similarity"] * 0.05
    )


def save_today_picks(daily_picks):
    picks_file = DATA_DIR / "picks_history.json"

    history = (
        json.loads(
            picks_file.read_text(encoding="utf-8")
        )
        if picks_file.exists()
        else []
    )

    history = [
        h for h in history
        if h["date"] != today
    ]

    history.append({
        "date": today,
        "benchmark": BENCHMARK,
        "picks": daily_picks,
    })

    history = sorted(
        history,
        key=lambda x: x["date"]
    )

    write_json_atomic(picks_file, history)

    return history


def get_price_on_or_after(
    price_df,
    ticker,
    date_str
):
    if ticker not in price_df.columns:
        return None

    date = pd.to_datetime(date_str)

    series = price_df[ticker].dropna()

    if series.index.tz is not None:
        series.index = series.index.tz_localize(None)

    series = series[series.index >= date]

    return (
        float(series.iloc[0])
        if not series.empty
        else None
    )


def get_latest_price(price_df, ticker):
    if ticker not in price_df.columns:
        return None

    series = price_df[ticker].dropna()

    return (
        float(series.iloc[-1])
        if not series.empty
        else None
    )


def unavailable_performance():
    return {
        "period": "Last 2 Weeks",
        "alphacore_basket": "N/A",
        "spy": "N/A",
        "excess_return": "N/A",
    }


def update_real_performance(picks_history):
    perf_file = DATA_DIR / "performance_history.json"
    graph_file = BLOG_DIR / "performance.svg"

    if not picks_history:
        return unavailable_performance()

    cutoff_date = (
        pd.Timestamp(today)
        - timedelta(days=21)
    )

    active_history = [
        h for h in picks_history
        if pd.to_datetime(h["date"]) >= cutoff_date
    ]

    if not active_history:
        return unavailable_performance()

    tickers = {BENCHMARK}

    for h in active_history:
        for p in h["picks"]:
            tickers.add(p["ticker"])

    tickers = sorted(tickers)

    start_date = (
        pd.to_datetime(active_history[0]["date"])
        - timedelta(days=5)
    ).strftime("%Y-%m-%d")

    end_date = (
        datetime.now(TIMEZONE)
        + timedelta(days=1)
    ).strftime("%Y-%m-%d")

    print(
        "Downloading performance data...",
        flush=True
    )

    data = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        progress=False,
        auto_adjust=True,
        group_by="column",
        timeout=30,
    )

    if data.empty:
        raise RuntimeError(
            "Yahoo Finance returned no performance data"
        )

    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"]
    else:
        close = pd.DataFrame({
            tickers[0]: data["Close"]
        })

    basket_returns = []
    spy_returns = []

    for h in active_history:
        pick_returns = []

        for p in h["picks"]:
            start_price = get_price_on_or_after(
                close,
                p["ticker"],
                h["date"]
            )

            latest_price = get_latest_price(
                close,
                p["ticker"]
            )

            if (
                start_price
                and latest_price
                and start_price > 0
            ):
                pick_returns.append(
                    (latest_price / start_price - 1)
                    * 100
                )

        if pick_returns:
            basket_returns.append(
                sum(pick_returns)
                / len(pick_returns)
            )

        spy_start = get_price_on_or_after(
            close,
            BENCHMARK,
            h["date"]
        )

        spy_latest = get_latest_price(
            close,
            BENCHMARK
        )

        if (
            spy_start
            and spy_latest
            and spy_start > 0
        ):
            spy_returns.append(
                (spy_latest / spy_start - 1)
                * 100
            )

    if not basket_returns or not spy_returns:
        return unavailable_performance()

    alpha_return = (
        sum(basket_returns)
        / len(basket_returns)
    )

    spy_return = (
        sum(spy_returns)
        / len(spy_returns)
    )

    excess = alpha_return - spy_return

    perf_history = (
        json.loads(
            perf_file.read_text(encoding="utf-8")
        )
        if perf_file.exists()
        else []
    )

    perf_history = [
        p for p in perf_history
        if p["date"] != today
    ]

    perf_history.append({
        "date": today,
        "alphacore": round(alpha_return, 2),
        "spy": round(spy_return, 2),
        "excess": round(excess, 2),
    })

    perf_history = sorted(
        perf_history,
        key=lambda x: x["date"]
    )

    write_json_atomic(
        perf_file,
        perf_history
    )

    df = pd.DataFrame(perf_history)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").tail(14)

    plt.figure(figsize=(10, 5))

    plt.plot(
        df["date"],
        df["alphacore"],
        marker="o",
        label="AlphaCore Basket"
    )

    plt.plot(
        df["date"],
        df["spy"],
        marker="o",
        label="SPY Benchmark"
    )

    plt.title("Rolling 2-Week Performance")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return %")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    try:
        plt.savefig(graph_file, format="svg")
    finally:
        plt.close()

    return {
        "period": "Last 2 Weeks",
        "alphacore_basket": f"{alpha_return:+.2f}%",
        "spy": f"{spy_return:+.2f}%",
        "excess_return": f"{excess:+.2f}%",
    }


DISCLAIMER = """
**Disclaimer – Technology Experiment / Not Financial Advice**

FinMan AlphaCore is an experimental artificial intelligence and market research project created for educational, research, and technology demonstration purposes.

The information presented is generated from automated model analysis and historical market data. It is not financial advice, investment advice, trading advice, legal advice, tax advice, or a recommendation to buy, sell, or hold any security.

Model predictions may be inaccurate. Past performance does not guarantee future results. Investing involves risk, including possible loss of principal.
"""


def publish_report(
    daily_picks,
    scanned_count,
    skipped_low_confidence,
    skipped_invalid_price,
    failed_count,
    performance,
    scan_status="Completed"
):
    rows = "\n".join(
        f"| {p['sector']} | {p['ticker']} | "
        f"{p['bias']} | {p['confidence']:.1f}% | "
        f"{p['similar_success_rate']:.1f}% | "
        f"{p['similar_count']} | "
        f"{p['avg_similarity']:.1f}% | "
        f"{p['reliability']} | "
        f"{p['expected_14_day_return']:.2f}% | "
        f"${p['predicted_14_day_price']} | "
        f"{p['top_signal']} |"
        for p in daily_picks
    )

    if not daily_picks:
        rows = (
            "| No qualifying picks | - | - | - | "
            "- | - | - | - | - | - | - |"
        )

    history_rows = ""
    perf_file = DATA_DIR / "performance_history.json"

    if perf_file.exists():
        try:
            perf_history = json.loads(
                perf_file.read_text(encoding="utf-8")
            )

            for h in sorted(
                perf_history,
                key=lambda x: x["date"],
                reverse=True
            )[:10]:
                history_rows += (
                    f"| {h['date']} | "
                    f"{h['alphacore']:+.2f}% | "
                    f"{h['spy']:+.2f}% | "
                    f"{h['excess']:+.2f}% |\n"
                )

        except Exception as e:
            print(
                f"Could not read performance history: {e}",
                flush=True
            )

    graph = ""

    if (BLOG_DIR / "performance.svg").exists():
        graph = (
            "![Rolling 2-Week Performance]"
            "(/performance.svg)"
        )

    post = f"""# FinMan AlphaCore Daily Picks – {today}

**Scan status:** {scan_status}

## Today's Picks

| Sector | Pick | Bias | Confidence | Historical Accuracy | Similar Setups | Avg Similarity | Reliability | Expected 14-Day Return | Predicted 14-Day Price | Top Signal |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---|
{rows}

## Scan Summary

| Metric | Value |
|---|---:|
| Target Scan Size | {MAX_TOTAL_TICKERS} |
| Actual Scanned | {scanned_count} |
| Minimum Confidence | {MIN_CONFIDENCE}% |
| Skipped Low Confidence | {skipped_low_confidence} |
| Skipped Invalid Price | {skipped_invalid_price} |
| Failed Predictions | {failed_count} |
| Published Picks | {len(daily_picks)} |

## Rolling 2-Week Performance

| Period | AlphaCore Basket | SPY | Excess Return |
|---|---:|---:|---:|
| {performance['period']} | {performance['alphacore_basket']} | {performance['spy']} | {performance['excess_return']} |

{graph}

## Historical Performance

| Date | AlphaCore Basket | SPY | Excess Return |
|---|---:|---:|---:|
{history_rows}

## History

This page is part of the daily AlphaCore public tracking archive.

{DISCLAIMER}
"""

    post_file = POSTS_DIR / f"{today}.md"
    latest_file = BLOG_DIR / "latest.md"
    json_file = DATA_DIR / "today.json"

    write_text_atomic(post_file, post)
    write_text_atomic(latest_file, post)

    write_json_atomic(
        json_file,
        {
            "date": today,
            "scan_status": scan_status,
            "target_scan_size": MAX_TOTAL_TICKERS,
            "actual_scanned": scanned_count,
            "min_confidence": MIN_CONFIDENCE,
            "skipped_low_confidence": skipped_low_confidence,
            "skipped_invalid_price": skipped_invalid_price,
            "failed_predictions": failed_count,
            "daily_picks": daily_picks,
            "performance": performance,
            "disclaimer": DISCLAIMER.strip(),
        }
    )

    print(
        f"Generated blog post: {post_file}",
        flush=True
    )

    print(
        f"Updated latest page: {latest_file}",
        flush=True
    )

    print(
        f"Updated JSON data: {json_file}",
        flush=True
    )


def main():
    loaded_sectors = load_sectors()

    total_available = sum(
        len(tickers)
        for tickers in loaded_sectors.values()
    )

    print(
        f"Target scan size: {MAX_TOTAL_TICKERS}",
        flush=True
    )

    print(
        f"Available tickers: {total_available}",
        flush=True
    )

    print(
        f"Minimum confidence: {MIN_CONFIDENCE}%",
        flush=True
    )

    daily_picks = []
    scanned_count = 0
    skipped_low_confidence = 0
    skipped_invalid_price = 0
    failed_count = 0

    for sector, tickers in loaded_sectors.items():

        if scanned_count >= MAX_TOTAL_TICKERS:
            break

        results = []

        remaining_slots = (
            MAX_TOTAL_TICKERS - scanned_count
        )

        selected_tickers = tickers[:remaining_slots]

        print(
            f"\nRunning sector: {sector}",
            flush=True
        )

        print(
            f"Tickers selected: {len(selected_tickers)}",
            flush=True
        )

        for ticker in selected_tickers:

            if scanned_count >= MAX_TOTAL_TICKERS:
                break

            scanned_count += 1

            print(
                f"[{scanned_count}/{MAX_TOTAL_TICKERS}] "
                f"Analyzing {ticker}",
                flush=True
            )

            try:
                prediction = run_prediction(ticker)

                prediction["sector"] = sector

                if prediction["confidence"] < MIN_CONFIDENCE:
                    skipped_low_confidence += 1

                    print(
                        f"Skipped {ticker}: confidence "
                        f"{prediction['confidence']:.1f}% "
                        f"below {MIN_CONFIDENCE}%",
                        flush=True
                    )

                    continue

                if prediction["latest_price"] <= 0:
                    skipped_invalid_price += 1

                    print(
                        f"Skipped {ticker}: invalid latest price",
                        flush=True
                    )

                    continue

                prediction["score"] = score_pick(
                    prediction
                )

                results.append(prediction)

                print(
                    f"Completed {ticker}: "
                    f"{prediction['bias']} | "
                    f"Conf {prediction['confidence']:.1f}% | "
                    f"Hist {prediction['similar_success_rate']:.1f}% | "
                    f"Count {prediction['similar_count']} | "
                    f"Reliability {prediction['reliability']} | "
                    f"Score {prediction['score']:.2f}",
                    flush=True
                )

            except subprocess.TimeoutExpired:
                failed_count += 1

                print(
                    f"Timeout for {ticker}",
                    flush=True
                )

            except Exception as e:
                failed_count += 1

                print(
                    f"Failed {ticker}: {e}",
                    flush=True
                )

        if results:
            best = sorted(
                results,
                key=lambda x: x["score"],
                reverse=True
            )[0]

            daily_picks.append(best)

            print(
                f"Best for {sector}: {best['ticker']}",
                flush=True
            )

        else:
            print(
                f"No valid pick for {sector}",
                flush=True
            )

    if scanned_count == 0:
        raise RuntimeError(
            "No stocks were scanned"
        )

    if failed_count == scanned_count:
        raise RuntimeError(
            "All stock predictions failed. "
            "Check predict.py and its dependencies."
        )

    scan_status = (
        "Completed with prediction errors"
        if failed_count
        else "Completed"
    )

    # Publish today's report before calculating
    # performance, so performance errors cannot
    # prevent generation of today's picks.

    performance = unavailable_performance()

    publish_report(
        daily_picks,
        scanned_count,
        skipped_low_confidence,
        skipped_invalid_price,
        failed_count,
        performance,
        scan_status
    )

    try:
        picks_history = save_today_picks(
            daily_picks
        )

        performance = update_real_performance(
            picks_history
        )

    except Exception as e:
        print(
            f"Performance update failed: {e}",
            flush=True
        )

        traceback.print_exc()

        performance = unavailable_performance()

    # Republish with updated performance results.

    publish_report(
        daily_picks,
        scanned_count,
        skipped_low_confidence,
        skipped_invalid_price,
        failed_count,
        performance,
        scan_status
    )

    # Final verification.

    generated_data = json.loads(
        (DATA_DIR / "today.json").read_text(
            encoding="utf-8"
        )
    )

    latest_report = (
        BLOG_DIR / "latest.md"
    ).read_text(encoding="utf-8")

    assert generated_data["date"] == today, (
        "Generated JSON date is incorrect"
    )

    assert today in latest_report.splitlines()[0], (
        "Generated Markdown date is incorrect"
    )

    print("\nScan completed", flush=True)

    print(
        f"Report date: {today}",
        flush=True
    )

    print(
        f"Target scan size: {MAX_TOTAL_TICKERS}",
        flush=True
    )

    print(
        f"Actual scanned: {scanned_count}",
        flush=True
    )

    print(
        f"Skipped low confidence: {skipped_low_confidence}",
        flush=True
    )

    print(
        f"Skipped invalid price: {skipped_invalid_price}",
        flush=True
    )

    print(
        f"Failed predictions: {failed_count}",
        flush=True
    )

    print(
        f"Published picks: {len(daily_picks)}",
        flush=True
    )

    print(
        "Report verification successful",
        flush=True
    )


if __name__ == "__main__":
    main()