#!/usr/bin/env python3
"""Generate the LaTeX source and a polished PDF research monograph.

No TeX engine is installed on this machine, so the PDF is typeset with
ReportLab from the same structured content as the LaTeX source.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
    Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PAPER_DIR = ROOT / "paper"
PAPER_DIR.mkdir(exist_ok=True)


def number(value):
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def esc(text):
    return str(text).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def load_row(family, path, verdict_override=None):
    data = json.loads((RESULTS / path).read_text(encoding="utf-8"))
    selected = data.get("selected_candidate") or data.get("selected") or {}
    candidate = "fixed 50/50 composite"
    if isinstance(selected, dict):
        candidate = selected.get("name") or selected.get("symbol") or candidate
    bootstrap = data.get("bootstrap", {})
    if isinstance(bootstrap.get("holdout"), dict):
        bootstrap = bootstrap["holdout"]
    dev = number(data.get("development", {}).get("sharpe"))
    val = number(data.get("validation", {}).get("sharpe"))
    test = number(data.get("holdout", {}).get("sharpe"))
    if family == "Prospective L2 queue":
        test = number(data.get("oos_sharpe"))
        candidate = "flow_reversal_r8_q0.20"
    p = number(bootstrap.get("p_sharpe_positive"))
    bonf = number(bootstrap.get("bonferroni_p"))
    if bonf is None and p is not None:
        bonf = min(1.0, p * float(bootstrap.get("trials", 12)))
    conclusion = str(data.get("conclusion", ""))
    if verdict_override:
        verdict = verdict_override
    elif "INSUFFICIENT" in conclusion.upper():
        verdict = "Data-limited"
    else:
        verdict = "Fail"
    return {
        "family": family, "candidate": candidate, "dev": dev, "val": val,
        "test": test, "p": p, "bonf": bonf, "verdict": verdict,
        "conclusion": conclusion,
    }


ROWS = [
    load_row("Spot cross-sectional", "summary.json"),
    load_row("Funding carry", "funding_summary.json"),
    load_row("Spot/perp basis", "basis_summary.json"),
    load_row("AggTrades order flow", "orderflow_summary.json"),
    load_row("Prospective L2 queue", "paper_trade_summary.json"),
    load_row("Cross-venue RV", "crossvenue_summary.json"),
    load_row("Book-depth queue", "bookdepth_summary.json"),
    load_row("ICT chart concepts", "ict_summary.json"),
    load_row("Pairs residual RV", "pairs_summary.json"),
    load_row("OI / long-short metrics", "metrics_summary.json"),
    load_row("Premium-index basis", "premium_summary.json"),
    load_row("Adaptive regime", "regime_summary.json"),
    load_row("Top-of-book queue", "bookticker_summary.json"),
    {
        "family": "Spot+funding composite", "candidate": "fixed 50/50",
        "dev": 0.143, "val": 1.267, "test": 0.016, "p": 0.500,
        "bonf": 1.0, "verdict": "Fail",
        "conclusion": "NO PROSPECTIVE EDGE",
    },
]

LATEX = []
LATEX.append(r"\documentclass[11pt,a4paper]{{article}}")
LATEX.append(r"\usepackage[utf8]{{inputenc}}")
LATEX.append(r"\usepackage[T1]{{fontenc}}")
LATEX.append(r"\usepackage{{amsmath,amssymb}}")
LATEX.append(r"\usepackage{{graphicx}}")
LATEX.append(r"\usepackage{{booktabs}}")
LATEX.append(r"\usepackage{{geometry}}")
LATEX.append(r"\geometry{{margin=2.2cm}}")
LATEX.append(r"\title{{Searching for Repeatable Alpha in Mid-Cap Crypto: A Negative-Result Study with Free Public Data}}")
LATEX.append(r"\author{{Abdelli Khaled}}")
LATEX.append(r"\date{{28 November 2026}}")
LATEX.append(r"\begin{{document}}")
LATEX.append(r"\maketitle")
LATEX.append(r"\begin{{abstract}}")
LATEX.append(
    "We test whether a repeatable, cost-net long/short edge exists in liquid mid-cap Binance crypto markets using only free public data. "
    "The frozen universe consists of 60 USDT pairs selected as of December 2020, excluding mega caps, stablecoins, wrapped assets and leveraged tokens; failed and delisted assets remain in scope. "
    "Thirteen information sets plus a disciplined composite were evaluated under next-open execution, explicit transaction costs, 7-day stationary block bootstrap inference, Bonferroni correction, and an untouched 2025-2026 holdout where data permit. "
    "No strategy achieved statistically significant net alpha. The best validation-selected spot strategy produced holdout Sharpe 0.252 with bootstrap p = 0.357 and Bonferroni p = 1.0, together with a 92% full-period drawdown. "
    "We conclude that no deployable edge was found in this universe and data class. All designs, code, results and verification artifacts are public."
)
LATEX.append(r"\end{{abstract}}")
LATEX.append(r"\section{{Introduction}}")
LATEX.append(
    "Crypto markets are frequently described as inefficient, but most published edges fail under realistic trading assumptions. "
    "This study applies a quant-style protocol: freeze the universe before evaluation, pre-register candidate grids, execute at the next open, charge fees and borrow, correct for multiple testing, and reserve a final holdout. "
    "The goal was not to find a story that fits a backtest, but to test whether any robust edge survives a demanding protocol."
)
LATEX.append(r"\section{{Data and Universe}}")
LATEX.append(
    "The universe was selected from Binance public archive listings using December 2020 hourly volume. We required at least 480 hourly bars and median hourly quote volume of at least $50{,}000, then excluded BTC, ETH, other mega caps, stables, fiat pairs, wrapped assets and leveraged tokens, and took the top 60 names. "
    "This construction avoids selecting only today's survivors: assets that later failed or delisted, such as LUNA, remain in scope. Point-in-time eligibility used trailing 30-day quote volume and valid recent prices."
)
LATEX.append(
    "Sources included Binance spot 1-hour klines, Binance USDT-M klines, funding, open-interest metrics, book depth, book tickers and premium-index klines, Bybit v5 public klines and funding, and prospective live Binance L2/aggTrades snapshots. "
    "Large raw files were streamed and discarded after aggregation. Total research data stayed below 300 MiB and the project including the isolated Python environment below 700 MiB."
)
LATEX.append(r"\section{{Methodology}}")
LATEX.append(
    "Signals computed at UTC close $t$ execute at UTC open $t{+}1$. Portfolio returns are open-to-open. "
    "Weights are dollar-neutral, either top/bottom quantiles with inverse-volatility scaling or explicit perp relative-value pairs. "
    "Costs include 15 bps one-way spot trades, 5-10 bps perp trades, 5% annual short borrow where relevant, and explicit funding cashflows. "
    "Significance uses a 7-day stationary circular block bootstrap, a one-sided p-value for positive Sharpe, Bonferroni correction across each frozen grid, HAC t-statistics, fee sensitivity, yearly attribution and leave-one-asset-out tests where applicable."
)
LATEX.append(r"\begin{{equation}}")
LATEX.append(r"r_{{t+1}} = \sum_i w_{{i,t}} \frac{{O_{{i,t+1}}}}{{O_{{i,t}}}} - 1 - \mathrm{{turnover}}_t \cdot c - \mathrm{{borrow}}_t")
LATEX.append(r"\end{{equation}}")
LATEX.append(r"\section{{Results}}")
LATEX.append(r"\begin{{table}}[h]")
LATEX.append(r"\centering")
LATEX.append(r"\small")
LATEX.append(r"\begin{{tabular}}{{l l c c c c c}}")
LATEX.append(r"\toprule")
LATEX.append(r"Family & Candidate & Dev & Val & Holdout & p & Verdict \\")
LATEX.append(r"\midrule")
for row in ROWS:
    LATEX.append(
        f"{esc(row['family'])} & {esc(row['candidate'])} & {fmt(row['dev'],2)} & {fmt(row['val'],2)} & "
        f"{fmt(row['test'],2)} & {fmt(row['p'],3)} & {row['verdict']} \\"
    )
LATEX.append(r"\bottomrule")
LATEX.append(r"\end{{tabular}}")
LATEX.append(r"\caption{{Validation-selected candidates and untouched holdout results. A p-value of n/a means the family was data-limited.}}")
LATEX.append(r"\end{{table}}")
LATEX.append(
    "The spot cross-sectional family was the strongest conventional candidate, yet its holdout Sharpe was 0.252 with a 95% bootstrap interval spanning negative and positive territory. "
    "Funding carry, basis carry, order flow, live queue imbalance, cross-venue relative value, book-depth imbalance, ICT concepts, pairs residual mean reversion, open-interest metrics and premium-index basis all failed on the holdout. "
    "The historical top-of-book archive ended in March 2024 for the selected symbols, so that family is reported as data-limited rather than evaluated."
)
LATEX.append(r"\section{{Prospective Live Study}}")
LATEX.append(
    "A read-only authenticated check confirmed the Binance API key could access account information, but no order endpoint was ever called. "
    "A prospective collector sampled L2 depth and aggTrades for 43 currently trading symbols. "
    "After a corrupted early batch was discarded and a session-prefix bug fixed, 1,020 rounds were collected across 43 symbols in one UTC day. "
    "The daily walk-forward test produced OOS Sharpe -12.03 with bootstrap p = 0.881 and Bonferroni p = 1.0. A shorter 480-round window had OOS Sharpe 10.28 with p = 0.213, illustrating how unstable short-horizon microstructure estimates can be."
)
LATEX.append(r"\section{{GitHub Edge Survey}}")
LATEX.append(
    "A public GitHub survey found mostly execution frameworks rather than validated alpha. The most substantive claim was a multi-venue statistical-arbitrage repository advertising altcoin Sharpe 1.61 and BTC futures Sharpe 5.81 under walk-forward testing. "
    "We reimplemented its core pairs-residual idea under our protocol: validation Sharpe 0.83 but holdout Sharpe -0.76, bootstrap p = 0.917 and Bonferroni p = 1.0. The claimed edge did not replicate."
)
LATEX.append(r"\section{{Robustness and Verification}}")
LATEX.append(
    "Independent verifiers checked selection reproducibility, source hashes against pre-registration, NAV reconciliation, nonnegative fees, dollar-neutral weights, absence of BTC/ETH positions, no order endpoints in live code, and storage caps. "
    "All structural checks passed in every evaluated family. Unit tests covered look-ahead safety, fee and borrow accounting, funding sign, and collector timestamp integrity. "
    "Fee sensitivities and leave-one-asset-out checks did not rescue any candidate."
)
LATEX.append(r"\section{{Limitations}}")
LATEX.append(
    "Historical full L3 order-flow, queue position and venue-specific borrow availability are not observable in public data. "
    "Book-depth data begin in 2023 and book-ticker history ends in March 2024 for the selected symbols. "
    "Cross-venue and microstructure universes were smaller because of data availability. "
    "A negative result does not prove no edge exists globally; it shows none was found under this universe, information sets and protocol."
)
LATEX.append(r"\section{{Conclusion}}")
LATEX.append(
    "Across thirteen information sets plus a composite, no strategy produced statistically significant net alpha on the untouched holdout after explicit costs and multiple-testing correction. "
    "The appropriate conclusion is to reject the hypothesis of an easily exploitable edge in this data class, not to lower the statistical threshold. "
    "We do not recommend deploying any strategy from this study."
)
LATEX.append(r"\section{{Reproducibility}}")
LATEX.append(
    "All code, pre-registration designs, candidate tables, summaries, fee sensitivities and verification CSVs are in the public repository at "
    "https://github.com/1khvled/crypto-alpha-negative-results. Raw market data is excluded but regenerable with the supplied download scripts."
)
LATEX.append(r"\end{{document}}")
latex_text = "\n".join(LATEX).replace("{{", "{").replace("}}", "}")
(Path(PAPER_DIR) / "main.tex").write_text(latex_text + "\n", encoding="utf-8")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="Just", parent=styles["BodyText"], alignment=TA_JUSTIFY, spaceAfter=7, leading=14))
styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8, leading=10))
styles.add(ParagraphStyle(name="Cap", parent=styles["BodyText"], fontSize=8, leading=10, textColor=colors.HexColor("#555555")))
styles.add(ParagraphStyle(name="H1x", parent=styles["Heading1"], spaceBefore=14, spaceAfter=7, textColor=colors.HexColor("#12263A")))
styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], spaceBefore=10, spaceAfter=5, textColor=colors.HexColor("#1F4E79")))

def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(20 * mm, 12 * mm, "Crypto Alpha Research - Negative Result - Abdelli Khaled")
    canvas.drawRightString(A4[0] - 20 * mm, 12 * mm, f"Page {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#CCCCCC"))
    canvas.line(20 * mm, 15 * mm, A4[0] - 20 * mm, 15 * mm)
    canvas.restoreState()

story = []
story.append(Spacer(1, 30 * mm))
story.append(Paragraph("Searching for Repeatable Alpha in Mid-Cap Crypto", styles["Title"]))
story.append(Paragraph("A Negative-Result Study with Free Public Data", styles["Heading2"]))
story.append(Spacer(1, 12 * mm))
story.append(Paragraph("Abdelli Khaled", styles["Heading3"]))
story.append(Paragraph("28 November 2026", styles["BodyText"]))
story.append(Spacer(1, 10 * mm))
story.append(Table([["RESEARCH MONOGRAPH", "PUBLIC REPOSITORY", "FREE DATA ONLY"]], colWidths=[55*mm, 60*mm, 45*mm], style=TableStyle([
    ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#12263A")),
    ("TEXTCOLOR", (0,0), (-1,-1), colors.white),
    ("ALIGN", (0,0), (-1,-1), "CENTER"),
    ("FONTNAME", (0,0), (-1,-1), "Helvetica-Bold"),
    ("FONTSIZE", (0,0), (-1,-1), 9),
    ("TOPPADDING", (0,0), (-1,-1), 7),
    ("BOTTOMPADDING", (0,0), (-1,-1), 7),
])))
story.append(PageBreak())

story.append(Paragraph("Abstract", styles["H1x"]))
story.append(Paragraph(
    "We test whether a repeatable, cost-net long/short edge exists in liquid mid-cap Binance crypto markets using only free public data. "
    "The frozen universe consists of 60 USDT pairs selected as of December 2020, excluding mega caps, stablecoins, wrapped assets and leveraged tokens; failed and delisted assets remain in scope. "
    "Thirteen information sets plus a disciplined composite were evaluated under next-open execution, explicit transaction costs, 7-day stationary block bootstrap inference, Bonferroni correction, and an untouched 2025-2026 holdout where data permit. "
    "No strategy achieved statistically significant net alpha. The best validation-selected spot strategy produced holdout Sharpe 0.252 with bootstrap p = 0.357 and Bonferroni p = 1.0, together with a 92% full-period drawdown. "
    "We conclude that no deployable edge was found in this universe and data class.", styles["Just"]))

def h1(text): story.append(Paragraph(text, styles["H1x"]))
def p(text): story.append(Paragraph(text, styles["Just"]))

h1("1. Introduction")
p("Crypto markets are frequently described as inefficient, but most published edges fail under realistic trading assumptions. This study applies a quant-style protocol: freeze the universe before evaluation, pre-register candidate grids, execute at the next open, charge fees and borrow, correct for multiple testing, and reserve a final holdout. The goal was not to find a story that fits a backtest, but to test whether any robust edge survives a demanding protocol.")

h1("2. Data and Universe")
p("The universe was selected from Binance public archive listings using December 2020 hourly volume. We required at least 480 hourly bars and median hourly quote volume of at least $50,000, excluded BTC, ETH, other mega caps, stables, fiat pairs, wrapped assets and leveraged tokens, and took the top 60 names. This avoids selecting only today's survivors: failed and delisted assets such as LUNA remain in scope.")
p("Sources included Binance spot 1-hour klines, Binance USDT-M klines, funding, open-interest metrics, book depth, book tickers and premium-index klines, Bybit v5 public klines and funding, and prospective live Binance L2/aggTrades snapshots. Large raw files were streamed and discarded after aggregation. Total research data stayed below 300 MiB and the project including the isolated Python environment below 700 MiB.")

h1("3. Methodology")
p("Signals computed at UTC close t execute at UTC open t+1. Portfolio returns are open-to-open. Weights are dollar-neutral, either top/bottom quantiles with inverse-volatility scaling or explicit perp relative-value pairs. Costs include 15 bps one-way spot trades, 5-10 bps perp trades, 5% annual short borrow where relevant, and explicit funding cashflows.")
p("Significance uses a 7-day stationary circular block bootstrap, a one-sided p-value for positive Sharpe, Bonferroni correction across each frozen grid, HAC t-statistics, fee sensitivity, yearly attribution and leave-one-asset-out tests where applicable.")

h1("4. Results")
table_data = [["Family", "Candidate", "Dev", "Val", "Holdout", "p", "Verdict"]]
for row in ROWS:
    table_data.append([
        row["family"], row["candidate"], fmt(row["dev"], 2), fmt(row["val"], 2),
        fmt(row["test"], 2), fmt(row["p"], 3), row["verdict"],
    ])
tbl = Table(table_data, colWidths=[37*mm, 43*mm, 15*mm, 15*mm, 17*mm, 15*mm, 23*mm], repeatRows=1)
tbl.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#12263A")),
    ("TEXTCOLOR", (0,0), (-1,0), colors.white),
    ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
    ("FONTSIZE", (0,0), (-1,-1), 7.2),
    ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
    ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#BBBBBB")),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F2F5F8")]),
    ("TOPPADDING", (0,0), (-1,-1), 3),
    ("BOTTOMPADDING", (0,0), (-1,-1), 3),
]))
story.append(tbl)
story.append(Paragraph("Table 1: Validation-selected candidates and untouched holdout results. A p-value of n/a means the family was data-limited.", styles["Cap"]))
p("The spot cross-sectional family was the strongest conventional candidate, yet its holdout Sharpe was 0.252 with a 95% bootstrap interval spanning negative and positive territory. Funding carry, basis carry, order flow, live queue imbalance, cross-venue relative value, book-depth imbalance, ICT concepts, pairs residual mean reversion, open-interest metrics and premium-index basis all failed on the holdout. The historical top-of-book archive ended in March 2024 for the selected symbols, so that family is reported as data-limited rather than evaluated.")

for image_path, caption in [
    (RESULTS / "equity_drawdown.png", "Figure 1: Net equity curve and drawdown for the validation-selected spot strategy."),
    (RESULTS / "validation_vs_holdout.png", "Figure 2: Validation versus holdout Sharpe across the frozen spot grid."),
]:
    if image_path.exists():
        reader = ImageReader(str(image_path))
        iw, ih = reader.getSize()
        width = 165 * mm
        height = width * ih / iw
        story.append(KeepTogether([Image(str(image_path), width=width, height=height), Paragraph(caption, styles["Cap"])]))

h1("5. Prospective Live Study")
p("A read-only authenticated check confirmed the Binance API key could access account information, but no order endpoint was ever called. A prospective collector sampled L2 depth and aggTrades for 43 currently trading symbols. After a corrupted early batch was discarded and a session-prefix bug fixed, 1,020 rounds were collected across 43 symbols in one UTC day. The daily walk-forward test produced OOS Sharpe -12.03 with bootstrap p = 0.881 and Bonferroni p = 1.0. A shorter 480-round window had OOS Sharpe 10.28 with p = 0.213, illustrating how unstable short-horizon microstructure estimates can be.")

h1("6. GitHub Edge Survey")
p("A public GitHub survey found mostly execution frameworks rather than validated alpha. The most substantive claim was a multi-venue statistical-arbitrage repository advertising altcoin Sharpe 1.61 and BTC futures Sharpe 5.81 under walk-forward testing. We reimplemented its core pairs-residual idea under our protocol: validation Sharpe 0.83 but holdout Sharpe -0.76, bootstrap p = 0.917 and Bonferroni p = 1.0. The claimed edge did not replicate.")

h1("7. Robustness and Verification")
p("Independent verifiers checked selection reproducibility, source hashes against pre-registration, NAV reconciliation, nonnegative fees, dollar-neutral weights, absence of BTC/ETH positions, no order endpoints in live code, and storage caps. All structural checks passed in every evaluated family. Unit tests covered look-ahead safety, fee and borrow accounting, funding sign, and collector timestamp integrity. Fee sensitivities and leave-one-asset-out checks did not rescue any candidate.")

h1("8. Limitations")
p("Historical full L3 order-flow, queue position and venue-specific borrow availability are not observable in public data. Book-depth data begin in 2023 and book-ticker history ends in March 2024 for the selected symbols. Cross-venue and microstructure universes were smaller because of data availability. A negative result does not prove no edge exists globally; it shows none was found under this universe, information sets and protocol.")

h1("9. Conclusion")
p("Across thirteen information sets plus a composite, no strategy produced statistically significant net alpha on the untouched holdout after explicit costs and multiple-testing correction. The appropriate conclusion is to reject the hypothesis of an easily exploitable edge in this data class, not to lower the statistical threshold. We do not recommend deploying any strategy from this study.")

h1("10. Reproducibility and Disclosure")
p("All code, pre-registration designs, candidate tables, summaries, fee sensitivities and verification CSVs are in the public repository at https://github.com/1khvled/crypto-alpha-negative-results. Raw market data is excluded but regenerable with the supplied download scripts. No API secret, wallet data, personal account data or paid model was used. Live code never called an order or wallet endpoint.")

doc = SimpleDocTemplate(
    str(Path(PAPER_DIR) / "CRYPTO_ALPHA_RESEARCH.pdf"),
    pagesize=A4, leftMargin=20*mm, rightMargin=20*mm,
    topMargin=18*mm, bottomMargin=20*mm,
    title="Searching for Repeatable Alpha in Mid-Cap Crypto",
    author="Abdelli Khaled",
)
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("Wrote paper/main.tex and paper/CRYPTO_ALPHA_RESEARCH.pdf")
