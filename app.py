"""SpendSense AI - UI v6 (light, compact professional sizing).   Run:  python -m streamlit run app_v6.py"""
import html as _html
import io
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.features import category_month_matrix
from src.models import run_all
from src.preprocess import data_quality_report, load_and_clean

st.set_page_config(page_title="SpendSense AI", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

DEFAULT_CSV = "data/expenses.csv"
BLUE, TEAL, SLATE, ORANGE = "#3b82f6", "#14b8a6", "#94a3b8", "#fb923c"
ROSE, GREEN, VIOLET = "#fb7185", "#22c55e", "#8b5cf6"
MUTED, GRID = "#64748b", "#eef2f7"
CAT_COLORS = ["#fb923c", "#38bdf8", "#fb7185", "#818cf8", "#34d399", "#fbbf24", "#a78bfa", "#94a3b8"]
FONT = "'Inter','Segoe UI',system-ui,sans-serif"
UI_SCALE = 1.0        # <- master size knob: 0.9 = smaller everywhere, 1.1 = larger (scales all text and spacing)
NAV_SIZE = ".95rem"   # sidebar menu text size

PAGES = {  # menu label -> (page title, subtitle)
    "Dashboard": ("Dashboard Overview", "Your spending at a glance"),
    "Transactions": ("Transactions", "Search and review every transaction"),
    "Categories": ("Categories", "Where your money goes and how it changes"),
    "Segments": ("Segments", "Months grouped by spending behaviour"),
    "Unusual": ("Unusual Expenses", "Spending that stands out from your normal pattern"),
    "Recurring": ("Recurring Payments", "Bills and subscriptions that repeat"),
    "Forecast": ("Forecast", "What to expect next month"),
    "Recommendations": ("Recommendations", "Smart ways to save, based on your own data"),
}
NAV_ICONS = [
    "<rect width='7' height='9' x='3' y='3' rx='1'/><rect width='7' height='5' x='14' y='3' rx='1'/><rect width='7' height='9' x='14' y='12' rx='1'/><rect width='7' height='5' x='3' y='16' rx='1'/>",
    "<rect width='20' height='14' x='2' y='5' rx='2'/><line x1='2' x2='22' y1='10' y2='10'/>",
    "<path d='M12.586 2.586A2 2 0 0 0 11.172 2H4a2 2 0 0 0-2 2v7.172a2 2 0 0 0 .586 1.414l8.704 8.704a2.426 2.426 0 0 0 3.42 0l6.58-6.58a2.426 2.426 0 0 0 0-3.42z'/><circle cx='7.5' cy='7.5' r='1'/>",
    "<path d='M21.21 15.89A10 10 0 1 1 8 2.83'/><path d='M22 12A10 10 0 0 0 12 2v10z'/>",
    "<path d='m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3'/><path d='M12 9v4'/><path d='M12 17h.01'/>",
    "<path d='m17 2 4 4-4 4'/><path d='M3 11v-1a4 4 0 0 1 4-4h14'/><path d='m7 22-4-4 4-4'/><path d='M21 13v1a4 4 0 0 1-4 4H3'/>",
    "<path d='M22 12h-4l-3 9L9 3l-3 9H2'/>",
    "<path d='M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5'/><path d='M9 18h6'/><path d='M10 22h4'/>",
]
KPI_ICONS = {
    "wallet": "<path d='M19 7V4a1 1 0 0 0-1-1H5a2 2 0 0 0 0 4h15a1 1 0 0 1 1 1v4h-3a2 2 0 0 0 0 4h3a1 1 0 0 0 1-1v-2a1 1 0 0 0-1-1'/><path d='M3 5v14a2 2 0 0 0 2 2h15a1 1 0 0 0 1-1v-4'/>",
    "income": "<path d='M12 2v20'/><path d='M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6'/>",
    "piggy": "<path d='M19 5c-1.5 0-2.8 1.4-3 2-3.5-1.5-11-.3-11 5 0 1.8 0 3 2 4.5V20h4v-2h3v2h4v-4c1-.5 1.7-1 2-2h2v-4h-2c0-1-.5-1.5-1-2V5z'/><path d='M2 9v1c0 1.1.9 2 2 2h1'/><path d='M16 11h.01'/>",
    "trend": "<polyline points='22 7 13.5 15.5 8.5 10.5 2 17'/><polyline points='16 7 22 7 22 13'/>",
}


def _svg_uri(inner):
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' "
           f"stroke-linecap='round' stroke-linejoin='round'>{inner}</svg>")
    return "data:image/svg+xml," + quote(svg)


def _icon_css():
    out = ""
    for i, inner in enumerate(NAV_ICONS, start=1):
        uri = _svg_uri(inner)
        out += ('.st-key-navbtn_%d button::before{-webkit-mask-image:url("%s");mask-image:url("%s");}' % (i, uri, uri))
    return out


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html{font-size:calc(16px * __SCALE__) !important;}
html,body,.stApp,.stApp p,.stApp label,.stApp li,.stApp button,.stApp input,.stApp textarea,.stApp select,
[data-testid="stMarkdownContainer"] *,[data-testid="stCaptionContainer"] *{font-family:__FONT__;}
.stApp{background:linear-gradient(135deg,#d3e6ff 0%,#e8f1ff 30%,#f4f8fe 65%,#edf3fb 100%);background-attachment:fixed;color:#0f172a;font-size:.94rem;}
header[data-testid="stHeader"]{background:transparent;}
.stAppDeployButton,[data-testid="stAppDeployButton"],.stDeployButton{display:none !important;}
.block-container{padding-top:1.2rem;padding-bottom:2.5rem;max-width:1480px;}
#MainMenu,footer{visibility:hidden;}
[data-testid="stMarkdownContainer"] p{color:#0f172a;font-size:.94rem;}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"]{background:#ffffff;border-right:1px solid #e6ebf3;}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.3rem;}
.brand{display:flex;align-items:center;gap:.7rem;margin:.2rem 0 1.2rem;}
.brand .mark{width:2.25rem;height:2.25rem;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:1.05rem;color:#fff;background:linear-gradient(135deg,#f87171,#dc2626);box-shadow:0 4px 12px rgba(220,38,38,.32);}
.brand .nm{font-weight:700;font-size:1.15rem;color:#0f172a;letter-spacing:-.01em;line-height:1.15;}
.brand .nm small{display:block;font-weight:400;font-size:.74rem;color:#94a3b8;letter-spacing:0;margin-top:2px;}
.sb-h{color:#94a3b8;font-size:.68rem;font-weight:600;letter-spacing:.12em;text-transform:uppercase;margin:.4rem 0 .45rem;}
.sb-div{height:1px;background:#e8edf5;margin:1rem 0 .8rem;}
[class*="st-key-navbtn"]{width:100% !important;}
[class*="st-key-navbtn"] button{width:100%;display:flex;align-items:center;justify-content:flex-start;gap:.75rem;padding:.55rem .8rem;min-height:2.6rem;border-radius:9px;border:1px solid transparent;background:transparent;color:#475569;box-shadow:none;transition:all .15s;}
[class*="st-key-navbtn"] button::before{content:"";display:inline-block;flex:0 0 1.15rem;width:1.15rem;height:1.15rem;background-color:currentColor;-webkit-mask-repeat:no-repeat;mask-repeat:no-repeat;-webkit-mask-position:center;mask-position:center;-webkit-mask-size:contain;mask-size:contain;}
[class*="st-key-navbtn"] button p{font-size:__NAVSIZE__ !important;font-weight:500 !important;margin:0 !important;color:inherit !important;line-height:1.2 !important;}
[class*="st-key-navbtn"] button:hover{background:#f1f5f9;color:#0f172a;}
[class*="st-key-navbtn"] button[kind="primary"],[class*="st-key-navbtn"] button[data-testid="stBaseButton-primary"]{background:#eaf1ff;color:#1d4ed8;border-color:#d5e3ff;}
[class*="st-key-navbtn"] button[kind="primary"] p,[class*="st-key-navbtn"] button[data-testid="stBaseButton-primary"] p{font-weight:600 !important;}
section[data-testid="stSidebar"] [data-testid="stFileUploader"] label p,section[data-testid="stSidebar"] [data-testid="stSelectbox"] label p{font-size:.86rem;font-weight:600;color:#0f172a;}
[data-testid="stFileUploaderDropzone"],[data-testid="stFileUploader"] section{border:1.5px dashed #93c5fd !important;background:#f3f8ff !important;border-radius:11px !important;padding:.7rem !important;}
[data-testid="stFileUploaderDropzone"] button,[data-testid="stFileUploader"] section button{background:#2563eb !important;color:#fff !important;border:0 !important;font-weight:600 !important;font-size:.85rem !important;border-radius:8px !important;}
[data-testid="stFileUploaderDropzone"] small,[data-testid="stFileUploader"] small,[data-testid="stFileUploaderDropzone"] span{color:#64748b !important;font-size:.76rem !important;}
[data-baseweb="input"],[data-baseweb="select"]>div{background:#ffffff !important;border:1px solid #dbe3ef !important;border-radius:9px !important;}
[data-baseweb="input"] input,[data-baseweb="select"] *{color:#0f172a !important;font-size:.9rem !important;}
.src{margin-top:.7rem;padding:.65rem .8rem;border-radius:10px;background:#ecfdf5;border:1px solid #bbf7d0;color:#166534;font-size:.82rem;line-height:1.45;}
.src b{color:#14532d;}
.ver{margin-top:1rem;color:#a3b0c4;font-size:.72rem;}

/* ---------- page header ---------- */
.phead{display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;margin-bottom:1rem;}
.crumb{color:#94a3b8;font-size:.82rem;font-weight:500;}
.ptitle{font-size:1.65rem;font-weight:700;color:#0f172a;letter-spacing:-.02em;line-height:1.2;margin:.15rem 0 .15rem;}
.psub{color:#64748b;font-size:.92rem;}
.toprt{display:flex;align-items:center;gap:.6rem;padding-top:.3rem;}
.pill{display:inline-flex;align-items:center;gap:.5rem;border:1px solid #dbe3ef;border-radius:999px;padding:.4rem .85rem;color:#334155;background:#ffffff;font-weight:500;font-size:.8rem;box-shadow:0 1px 2px rgba(16,24,40,.05);}
.avatar{width:2.1rem;height:2.1rem;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;color:#fff;background:linear-gradient(135deg,#1e293b,#475569);}

/* ---------- KPI + cards ---------- */
.kc{display:flex;gap:.85rem;align-items:flex-start;background:#fff;border:1px solid #e8edf5;border-radius:13px;padding:1rem 1.1rem;box-shadow:0 1px 2px rgba(16,24,40,.04),0 4px 14px rgba(16,24,40,.05);height:6.9rem;}
.kc .ki{width:2.6rem;height:2.6rem;border-radius:10px;display:flex;align-items:center;justify-content:center;flex:0 0 2.6rem;}
.kc .km{flex:1;min-width:0;}
.kc .kl{color:#64748b;font-size:.8rem;font-weight:500;}
.kc .kvrow{display:flex;align-items:center;gap:.5rem;margin-top:.15rem;flex-wrap:wrap;}
.kc .kv{font-size:1.45rem;font-weight:700;color:#0f172a;letter-spacing:-.015em;line-height:1.2;}
.pillx{padding:.12rem .45rem;border-radius:6px;font-size:.72rem;font-weight:600;white-space:nowrap;}
.pillx.up{background:#dcfce7;color:#15803d;}.pillx.down{background:#fee2e2;color:#b91c1c;}
.kc .pt{color:#64748b;font-size:.76rem;margin-top:.3rem;}
.prog{height:5px;border-radius:99px;background:#e5e7eb;margin-top:.5rem;overflow:hidden;}
.prog i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,#4ade80,#16a34a);}
[class*="st-key-card"]{background:#ffffff;border:1px solid #e8edf5;border-radius:13px;padding:1.05rem 1.15rem .8rem;box-shadow:0 1px 2px rgba(16,24,40,.04),0 4px 14px rgba(16,24,40,.05);}
.ct{font-weight:600;color:#0f172a;font-size:1rem;letter-spacing:-.005em;margin-bottom:.1rem;}
.cs{color:#64748b;font-size:.8rem;margin-bottom:.4rem;}
[class*="st-key-card_tip"] p{font-size:.98rem;line-height:1.55;color:#1e293b;}

/* ---------- table, legend ---------- */
.tw{overflow-x:auto;border:1px solid #e8edf5;border-radius:10px;}
table.tx{width:100%;border-collapse:collapse;font-size:.86rem;}
table.tx th{background:#f8fafc;color:#475569;font-weight:600;font-size:.76rem;text-align:left;padding:.65rem .85rem;border-bottom:1px solid #e8edf5;border-right:1px solid #eef2f7;white-space:nowrap;}
table.tx td{padding:.7rem .85rem;color:#0f172a;border-bottom:1px solid #eef2f7;border-right:1px solid #f1f5f9;white-space:nowrap;}
table.tx tr:last-child td{border-bottom:0;}
table.tx th:last-child,table.tx td:last-child{border-right:0;}
table.tx td.r,table.tx th.r{text-align:right;}
.neg{color:#ef4444;font-weight:600;}.pos{color:#16a34a;font-weight:600;}
.stp{display:inline-flex;align-items:center;gap:.45rem;padding:.22rem .6rem;border-radius:7px;border:1px solid #e2e8f0;background:#fff;font-size:.78rem;font-weight:500;color:#334155;}
.stp i{width:7px;height:7px;border-radius:50%;display:inline-block;}
.lg{display:grid;grid-template-columns:1fr 1fr;gap:.5rem 1rem;margin:.2rem .1rem .4rem;}
.lg div{display:flex;align-items:center;gap:.5rem;color:#334155;font-size:.84rem;}
.lg i{width:.65rem;height:.65rem;border-radius:3px;flex:0 0 .65rem;}
.lg b{margin-left:auto;color:#64748b;font-weight:600;}
</style>
"""
CSS = CSS.replace("__FONT__", FONT).replace("__NAVSIZE__", NAV_SIZE).replace("__SCALE__", str(UI_SCALE))
CSS = "\n".join(l.strip() for l in CSS.splitlines() if l.strip())
st.markdown(CSS + "<style>" + _icon_css() + "</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner="Cleaning data and training models...")
def analyse(file_bytes, path):
    df = load_and_clean(io.BytesIO(file_bytes) if file_bytes else path)
    return df, run_all(df)


if "page" not in st.session_state:
    st.session_state["page"] = "Dashboard"


def _go(name):
    st.session_state["page"] = name


with st.sidebar:
    st.markdown('<div class="brand"><div class="mark">S</div><div class="nm">SpendSense AI<small>Smart expense intelligence</small></div></div>'
                '<div class="sb-h">Menu</div>', unsafe_allow_html=True)
    for i, _label in enumerate(PAGES, start=1):
        st.button(_label, key=f"navbtn_{i}", on_click=_go, args=(_label,),
                  type="primary" if st.session_state["page"] == _label else "secondary")
    st.markdown('<div class="sb-div"></div><div class="sb-h">Data source</div>', unsafe_allow_html=True)
    upload = st.file_uploader("Upload transactions CSV", type="csv",
                              help="Needs Date and Amount columns; Category, Note, Account and Income/Expense are used when present.")
    cur = st.selectbox("Currency symbol", ["₹", "$", "€", "£"], index=0)

page = st.session_state["page"]

if upload is None and not Path(DEFAULT_CSV).exists():
    st.error("No data found. Run `python generate_data.py` first, or upload a CSV in the sidebar.")
    st.stop()
try:
    df, res = analyse(upload.getvalue() if upload else None, DEFAULT_CSV)
except Exception as e:
    st.error(f"Could not process this file: {e}")
    st.stop()

exp = df[df["type"] == "Expense"]
monthly = res["monthly"]
q = data_quality_report(df)
with st.sidebar:
    _name = _html.escape(upload.name) if upload else "Sample data (data/expenses.csv)"
    st.markdown(f'<div class="src"><b>Using:</b> {_name}<br>{q["rows"]:,} transactions · {q["months_covered"]} months</div>'
                '<div class="ver">SpendSense AI · UI v6</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def money(x):
    return f"-{cur}{abs(x):,.0f}" if x < 0 else f"{cur}{x:,.0f}"


def short_money(x):
    return f"{cur}{x / 1e6:.2f}M" if abs(x) >= 1e6 else (f"{cur}{x / 1e3:.1f}K" if abs(x) >= 1e3 else f"{cur}{x:.0f}")


def rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def pct_change(new, old):
    return (new - old) / old * 100 if old else 0.0


def kpi(label, value, delta="", tone="flat", values=None, color=BLUE, uid=0, icon="trend", progress=None, caption=""):
    """values/uid kept for compatibility with older page code; the light design has no sparklines."""
    svg = (f"<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='{color}' stroke-width='2' stroke-linecap='round' "
           f"stroke-linejoin='round'>{KPI_ICONS.get(icon, KPI_ICONS['trend'])}</svg>")
    pill = f'<span class="pillx {tone}">{delta}</span>' if delta and tone in ("up", "down") else ""
    cap = caption or (delta if (delta and tone == "flat") else "")
    prog = (f'<div class="prog"><i style="width:{max(0, min(100, progress)):.1f}%"></i></div>' if progress is not None else "")
    capt = f'<div class="pt">{cap}</div>' if cap else ""
    return (f'<div class="kc"><div class="ki" style="background:{rgba(color, 0.12)}">{svg}</div><div class="km">'
            f'<div class="kl">{label}</div><div class="kvrow"><span class="kv">{value}</span>{pill}</div>{prog}{capt}</div></div>')


@contextmanager
def card(title, key, sub=""):
    with st.container(key=f"card_{key}"):
        st.markdown(f'<div class="ct">{title}</div>' + (f'<div class="cs">{sub}</div>' if sub else ""), unsafe_allow_html=True)
        yield


def style(fig, h=300, legend=True, legend_bottom=False):
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=h, margin=dict(l=4, r=4, t=8, b=4), font=dict(color=MUTED, size=12, family="Inter, Segoe UI, sans-serif"),
                      showlegend=legend,
                      legend=dict(orientation="h", y=(-0.14 if legend_bottom else 1.1), x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=12, color="#334155")),
                      hoverlabel=dict(bgcolor="#0f172a", font_color="#ffffff", font_size=12, bordercolor="#0f172a"))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, showline=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, showline=False, tickfont=dict(color=MUTED))
    return fig


def chart(fig, key):
    st.plotly_chart(fig, theme=None, key=key, config={"displayModeBar": False})


def html_table(frame, money_cols=(), pct_cols=(), right_cols=()):
    head = "".join(f'<th class="{"r" if c in right_cols else ""}">{_html.escape(str(c))}</th>' for c in frame.columns)
    rows = []
    for _, r in frame.iterrows():
        tds = []
        for c in frame.columns:
            v = r[c]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                s = "–"
            elif c in money_cols:
                s = money(v)
            elif c in pct_cols:
                s = f"{v:+.0f}%"
            elif hasattr(v, "strftime"):
                s = v.strftime("%d %b %Y")
            elif isinstance(v, (float, np.floating)):
                s = f"{v:,.2f}"
            else:
                s = _html.escape(str(v))
            tds.append(f'<td class="{"r" if c in right_cols else ""}">{s}</td>')
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return f'<div class="tw"><table class="tx"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def insight_sets():
    a = res["anomalies"]
    fl = a[a["is_anomaly"]]
    flagged = set(zip(fl["date"], fl["amount"].round(2), fl["category"], fl["note"]))
    rec = res["recurring"]
    return flagged, (set(rec["name"].astype(str).str.lower()) if len(rec) else set())


def tx_table(rows):
    flagged, rec_names = insight_sets()
    body = []
    for _, x in rows.iterrows():
        inc = x["type"] == "Income"
        desc = _html.escape((x["note"] if x["note"] else x["subcategory"] or x["category"])[:34])
        if inc:
            tag, dot = "Income", "#22c55e"
        elif (x["date"], round(x["amount"], 2), x["category"], x["note"]) in flagged:
            tag, dot = "Unusual", "#f59e0b"
        elif str(x["note"]).lower() in rec_names:
            tag, dot = "Recurring", "#3b82f6"
        else:
            tag, dot = "Regular", "#94a3b8"
        amt = f'<span class="pos">+{money(x["amount"])}</span>' if inc else f'<span class="neg">{money(x["amount"])}</span>'
        body.append(f'<tr><td>{desc}</td><td>{_html.escape(str(x["category"]))}</td><td>{amt}</td>'
                    f'<td><span class="stp"><i style="background:{dot}"></i>{tag}</span></td><td>{x["date"].strftime("%Y-%m-%d")}</td></tr>')
    return ('<div class="tw"><table class="tx"><thead><tr><th>Description</th><th>Category</th><th>Amount</th><th>Insight</th><th>Date</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def clip_range(m, rng):
    if rng == "6M":
        return m.tail(6)
    if rng == "YTD":
        return m[m.index.year == m.index[-1].year]
    return m


def page_dashboard():
    inc_t, exp_t = monthly["income"].sum(), monthly["expense"].sum()
    net, rate = inc_t - exp_t, ((inc_t - exp_t) / inc_t * 100 if inc_t else 0)
    last, prev = monthly["expense"].iloc[-1], (monthly["expense"].iloc[-2] if len(monthly) > 1 else 0)
    chg = pct_change(last, prev)
    inc_recent = monthly["income"].tail(3).mean()
    inc_prior = monthly["income"].iloc[-6:-3].mean() if len(monthly) >= 6 else 0
    inc_chg = pct_change(inc_recent, inc_prior) if inc_prior else 0.0
    fc = res["forecast"]

    k = st.columns(4, gap="medium")
    k[0].markdown(kpi("Total Expenses", money(exp_t), f"{'▲' if chg > 0 else '▼'} {abs(chg):.1f}%", "down" if chg > 0 else "up",
                      color=ORANGE, icon="wallet", caption=""), unsafe_allow_html=True)
    k[1].markdown(kpi("Total Income", money(inc_t), f"{'▲' if inc_chg >= 0 else '▼'} {abs(inc_chg):.1f}%", "up" if inc_chg >= 0 else "down",
                      color=GREEN, icon="income"), unsafe_allow_html=True)
    k[2].markdown(kpi("Net Savings", money(net), color=BLUE, icon="piggy", progress=rate, caption=f"{rate:.1f}% of income saved"), unsafe_allow_html=True)
    if fc:
        fchg = pct_change(fc["prediction"], last)
        k[3].markdown(kpi(f"Forecast {fc['next_month']}", money(fc["prediction"]), f"{'▲' if fchg > 0 else '▼'} {abs(fchg):.1f}%",
                          "down" if fchg > 0 else "up", color=VIOLET, icon="trend"), unsafe_allow_html=True)
    else:
        rec = res["recurring"]
        k[3].markdown(kpi("Recurring Payments", str(len(rec)), color=VIOLET, icon="trend", caption=money(rec["monthly_cost"].sum()) + " per month"),
                      unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1, 2.1], gap="medium")
    with c1:
        with card("Category Breakdown", "dist"):
            by = exp.groupby("category")["amount"].sum().sort_values(ascending=False)
            top = by.head(6).copy()
            if len(by) > 6:
                top["Others"] = by.iloc[6:].sum()
            colors = CAT_COLORS[:len(top)]
            fig = go.Figure(go.Pie(labels=list(top.index), values=list(top.values), hole=0.64, sort=False,
                                   marker=dict(colors=colors, line=dict(color="#ffffff", width=3)), textinfo="none",
                                   hovertemplate="%{label}<br>%{value:,.0f} (%{percent})<extra></extra>"))
            fig.add_annotation(text=f"<b>{short_money(top.sum())}</b><br><span style='font-size:11px;color:#64748b'>total spent</span>",
                               x=0.5, y=0.5, showarrow=False, font=dict(size=19, color="#0f172a"))
            chart(style(fig, 250, legend=False), "donut")
            pct = top / top.sum() * 100
            items = "".join(f'<div><i style="background:{c}"></i>{_html.escape(str(n))}<b>{p:.0f}%</b></div>' for n, c, p in zip(top.index, colors, pct))
            st.markdown(f'<div class="lg">{items}</div>', unsafe_allow_html=True)
    with c2:
        with st.container(key="card_trend"):
            h1, h2 = st.columns([2.2, 1.3])
            h1.markdown('<div class="ct">Expense Trends</div><div class="cs">Monthly spend in your top 3 categories</div>', unsafe_allow_html=True)
            with h2:
                rng = st.segmented_control("Range", ["6M", "YTD", "All"], default="All", key="trend_range", label_visibility="collapsed") or "All"
            mat = clip_range(category_month_matrix(df), rng)
            top3 = mat.sum().nlargest(3).index
            x = mat.index.to_timestamp()
            fig = go.Figure()
            for cat, c in zip(top3, [ORANGE, "#38bdf8", ROSE]):
                fig.add_trace(go.Scatter(x=x, y=mat[cat], name=cat, mode="lines", line=dict(color=c, width=2.6, shape="spline"),
                                         fill="tozeroy", fillcolor=rgba(c, 0.14)))
            fig.update_layout(hovermode="x unified")
            fig.update_yaxes(tickprefix=cur, tickformat="~s")
            chart(style(fig, 340, legend_bottom=True), "trend")

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    with card("Recent Transactions", "recent"):
        st.markdown(tx_table(df.sort_values("date", ascending=False).head(8)), unsafe_allow_html=True)


def page_transactions():
    f1, f2, f3 = st.columns([2.2, 1, 1], gap="medium")
    text = f1.text_input("Search", placeholder="Search by note or category...", label_visibility="collapsed")
    typ = f2.selectbox("Type", ["All types", "Expense", "Income"], label_visibility="collapsed")
    cat = f3.selectbox("Category", ["All categories"] + sorted(df["category"].unique()), label_visibility="collapsed")
    d = df
    if text:
        d = d[d["note"].str.contains(text, case=False, regex=False) | d["category"].str.contains(text, case=False, regex=False)]
    if typ in ("Expense", "Income"):
        d = d[d["type"] == typ]
    if cat != "All categories":
        d = d[d["category"] == cat]
    shown = d.sort_values("date", ascending=False).head(100)
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    with card("All transactions", "txall", f"Showing {len(shown)} of {len(d):,} matching transactions, newest first"):
        if shown.empty:
            st.info("No transactions match your search.")
        else:
            st.markdown(tx_table(shown), unsafe_allow_html=True)


def page_trends():
    mat = category_month_matrix(df)
    with card("Monthly spend by category", "tr1"):
        long = mat.copy()
        long.index = long.index.to_timestamp()
        long.index.name = "month"
        long = long.reset_index().melt(id_vars="month", var_name="category", value_name="amount")
        fig = px.bar(long, x="month", y="amount", color="category", color_discrete_sequence=CAT_COLORS)
        chart(style(fig, 340), "tr1")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with card("Spending by weekday", "tr2"):
            days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            wd = exp.groupby(exp["date"].dt.day_name())["amount"].sum().reindex(days).fillna(0)
            fig = go.Figure(go.Bar(x=[d[:3] for d in days], y=wd.values, marker_color=BLUE))
            chart(style(fig, 280, legend=False), "tr2")
    with c2:
        with card("Which categories are rising?", "tr3", "Average of last 3 months vs the 3 before"):
            if len(mat) >= 6:
                recent, prior = mat.iloc[-3:].mean(), mat.iloc[-6:-3].mean()
                chg = pd.DataFrame({"Category": mat.columns, "Before": prior.values, "Now": recent.values})
                chg["Change"] = (chg["Now"] - chg["Before"]) / chg["Before"].replace(0, np.nan) * 100
                chg = chg.sort_values("Change", ascending=False).head(8)
                st.markdown(html_table(chg, money_cols=("Before", "Now"), pct_cols=("Change",),
                                       right_cols=("Before", "Now", "Change")), unsafe_allow_html=True)
            else:
                st.info("Need at least 6 months of data.")


def page_segments():
    seg = res["segments"]
    with card("Spending behaviour segments (K-Means)", "sg1"):
        if seg is None:
            st.info("Need at least 8 months of data for segmentation.")
            return
        st.markdown(f'<div class="cs">Months grouped into {seg["k"]} behaviour types by how spending is spread across '
                    f'categories (silhouette {seg["silhouette"]:.2f}; higher = cleaner separation).</div>', unsafe_allow_html=True)
        s = monthly.copy()
        s["segment"] = seg["labels"].reindex(monthly.index).values
        s.index = s.index.to_timestamp()
        s.index.name = "month"
        fig = px.bar(s.reset_index(), x="month", y="expense", color="segment", color_discrete_sequence=[TEAL, BLUE, ORANGE])
        chart(style(fig, 320), "sg1")
    with card("Segment profiles", "sg2"):
        prof = seg["profile"][["segment", "months", "avg_spend", "top_categories"]].rename(
            columns={"segment": "Segment", "months": "Months", "avg_spend": "Avg monthly spend", "top_categories": "Top categories"})
        st.markdown(html_table(prof, money_cols=("Avg monthly spend",), right_cols=("Months", "Avg monthly spend")), unsafe_allow_html=True)


def page_unusual():
    a = res["anomalies"]
    fl = a[a["is_anomaly"]].sort_values("amount", ascending=False)
    with card("Unusual expenses (Isolation Forest)", "un1", f"{len(fl)} expenses stand out as unusually high for their category"):
        normal = a[~a["is_anomaly"]]
        if len(normal) > 4000:
            normal = normal.sample(4000, random_state=1)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=normal["date"], y=normal["amount"], mode="markers", name="Normal", marker=dict(size=5, color=BLUE, opacity=0.6)))
        fig.add_trace(go.Scatter(x=fl["date"], y=fl["amount"], mode="markers", name="Flagged", marker=dict(size=11, color=ORANGE)))
        fig.update_yaxes(type="log")
        chart(style(fig, 360), "un1")
    with card("Flagged transactions", "un2", "A flag means 'unusual for you', not 'wrong' - a planned laptop purchase is flagged too."):
        t = fl[["date", "category", "note", "amount", "cat_z"]].rename(
            columns={"date": "Date", "category": "Category", "note": "Note", "amount": "Amount", "cat_z": "Z-score"})
        st.markdown(html_table(t, money_cols=("Amount",), right_cols=("Amount", "Z-score")), unsafe_allow_html=True)


def page_recurring():
    r = res["recurring"]
    if r.empty:
        st.info("No clearly recurring payments found (need 3+ regular occurrences of the same payee/note).")
        return
    k = st.columns(3, gap="medium")
    k[0].markdown(kpi("Fixed monthly cost", money(r["monthly_cost"].sum()), "from recurring payments", "flat", monthly["expense"].tail(12), BLUE, 11), unsafe_allow_html=True)
    k[1].markdown(kpi("Recurring payments", str(len(r)), "detected automatically", "flat", monthly["expense"].tail(12), TEAL, 12), unsafe_allow_html=True)
    share = r["monthly_cost"].sum() / monthly["expense"].mean() * 100 if monthly["expense"].mean() else 0
    k[2].markdown(kpi("Share of spending", f"{share:.0f}%", "fixed vs average monthly spend", "flat", monthly["expense"].tail(12), BLUE, 13), unsafe_allow_html=True)
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    with card("Recurring payments", "rc1"):
        t = r[["name", "category", "frequency", "typical_amount", "occurrences", "last_paid", "next_expected", "monthly_cost"]].rename(columns={
            "name": "Payment", "category": "Category", "frequency": "Frequency", "typical_amount": "Typical amount",
            "occurrences": "Times", "last_paid": "Last paid", "next_expected": "Next expected", "monthly_cost": "Per month"})
        st.markdown(html_table(t, money_cols=("Typical amount", "Per month"), right_cols=("Typical amount", "Times", "Per month")), unsafe_allow_html=True)


def page_forecast():
    fc = res["forecast"]
    if fc is None:
        st.info("Need at least ~12 months of data to forecast.")
        return
    m = fc["metrics"]
    k = st.columns(3, gap="medium")
    last = monthly["expense"].iloc[-1]
    k[0].markdown(kpi(f"Predicted for {fc['next_month']}", money(fc["prediction"]), f"{pct_change(fc['prediction'], last):+.1f}% vs latest month",
                      "flat", list(monthly["expense"].tail(11)) + [fc["prediction"]], BLUE, 21), unsafe_allow_html=True)
    k[1].markdown(kpi("Likely range", f"{money(fc['low'])} - {money(fc['high'])}", "10th-90th percentile of trees", "flat",
                      monthly["expense"].tail(12), TEAL, 22), unsafe_allow_html=True)
    k[2].markdown(kpi("Typical error (MAE)", money(m["rf_mae"]), f"on last {m['test_months']} unseen months", "flat",
                      monthly["expense"].tail(12), BLUE, 23), unsafe_allow_html=True)
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    with card("Expense history and forecast (Random Forest)", "fc1"):
        hist = monthly["expense"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist.index.to_timestamp(), y=hist.values, name="Actual", mode="lines+markers",
                                 line=dict(color=BLUE, width=3, shape="spline")))
        fig.add_trace(go.Scatter(x=[fc["next_month"].to_timestamp()], y=[fc["prediction"]], name="Forecast", mode="markers",
                                 marker=dict(size=12, color=ORANGE, symbol="diamond"),
                                 error_y=dict(type="data", symmetric=False, array=[fc["high"] - fc["prediction"]],
                                              arrayminus=[fc["prediction"] - fc["low"]], color=ORANGE)))
        chart(style(fig, 340), "fc1")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with card("Honest evaluation", "fc2", f"Tested on the last {m['test_months']} months the model never saw (lower is better)"):
            ev = pd.DataFrame({"Model": ["Random Forest", "Same as last month", "3-month average"],
                               "MAE": [m["rf_mae"], m["naive_mae"], m["rolling_mae"]]})
            st.markdown(html_table(ev, money_cols=("MAE",), right_cols=("MAE",)), unsafe_allow_html=True)
            if m["rf_mae"] >= min(m["naive_mae"], m["rolling_mae"]):
                st.warning("The Random Forest does not beat a simple baseline on this data. Treat the forecast cautiously.")
            st.caption("Monthly spend is noisy (one-off purchases), so large errors are normal with ~2 years of data.")
    with c2:
        with card("Which inputs matter most?", "fc3"):
            imp = fc["importances"].sort_values()
            fig = go.Figure(go.Bar(x=imp.values, y=list(imp.index), orientation="h", marker_color=BLUE))
            chart(style(fig, 270, legend=False), "fc3")


def page_tips():
    if not res["tips"]:
        st.info("Not enough data for recommendations yet.")
        return
    for i, t in enumerate(res["tips"]):
        with st.container(key=f"card_tip{i}"):
            st.markdown(t)


FUNCS = {"Dashboard": page_dashboard, "Transactions": page_transactions, "Categories": page_trends, "Segments": page_segments,
         "Unusual": page_unusual, "Recurring": page_recurring, "Forecast": page_forecast, "Recommendations": page_tips}

title, sub = PAGES[page]
st.markdown(f'<div class="phead"><div><div class="crumb">SpendSense / {page}</div><div class="ptitle">{title}</div><div class="psub">{sub}</div></div>'
            f'<div class="toprt"><span class="pill">Data through {q["date_to"].strftime("%d %b %Y")}</span>'
            '<span class="avatar"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
            'stroke-linecap="round" stroke-linejoin="round"><path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg></span></div></div>',
            unsafe_allow_html=True)
FUNCS[page]()