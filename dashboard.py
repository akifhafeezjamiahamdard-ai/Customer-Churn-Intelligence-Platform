
"""
AI-Driven Customer Churn Prediction & Customer Intelligence Platform
=====================================================================
dashboard.py  ->  the Streamlit user interface ("spatial" glass UI).

All machine learning lives in main.py. This file only DISPLAYS it, so the
dashboard, the what-if simulator and the CSV/PDF reports always use the same
preprocessing and the same model.

Run:  streamlit run dashboard.py

Tabs
  Overview        executive KPIs, workflow, AI business insights, charts, watchlist
  Prediction      enter any customer profile -> full intelligence report
  Customer 360    pick an existing customer -> full profile + explanation + actions
  What-If         change contract / services / price and see the model's new prediction
  High Risk       command center: search, filters, sorting, summary, CSV export
  Analytics       interactive charts (bar, donut, heatmap, box, histogram)
  Model           model comparison, ROC, confusion matrix, metrics in simple words
  Action Center   retention ROI planner, batch scoring, customer risk report
"""

import os
import re
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main as engine  # the ML pipeline

st.set_page_config(page_title="Customer Intelligence Platform", page_icon="🤖",
                   layout="wide", initial_sidebar_state="expanded")


# =============================================================================
# 1. THEME - colours, small helpers
# =============================================================================
def _streamlit_version():
    try:
        return tuple(int(x) for x in st.__version__.split(".")[:2])
    except Exception:
        return (1, 0)


# newer Streamlit uses width="stretch", older uses use_container_width=True
W = {"width": "stretch"} if _streamlit_version() >= (1, 50) else {"use_container_width": True}

C = dict(blue="#22d3ee", indigo="#818cf8", violet="#a78bfa", red="#fb7185",
         green="#34d399", amber="#fbbf24", text="#e8eefc", muted="#9fb0c6")
RISK_COLORS = {"Low Risk": C["green"], "Medium Risk": C["amber"], "High Risk": C["red"]}   # 🟢 🟡 🔴
RISK_ICON = {"Low Risk": "🟢", "Medium Risk": "🟡", "High Risk": "🔴"}
PRIORITY_COLORS = {"Low": "#64748b", "Medium": "#38bdf8", "High": "#fb923c", "Urgent": "#f43f5e"}
PRIORITY_ICON = {"Low": "⚪", "Medium": "🔵", "High": "🟠", "Urgent": "🚨"}
REC_COLORS = {"LOW": "#64748b", "MEDIUM": "#38bdf8", "HIGH": "#fb923c", "URGENT": "#f43f5e"}
SEG_PALETTE = [C["blue"], C["violet"], C["amber"], C["green"], C["red"]]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&family=DM+Sans:wght@400;500;700&display=swap');
:root{--line:rgba(255,255,255,.12);--txt:#e8eefc;--mut:#9fb0c6;--cyan:#22d3ee;--indigo:#818cf8;--violet:#a78bfa;
--red:#fb7185;--green:#34d399;--amber:#fbbf24;--glass:rgba(255,255,255,.055);--deep:#0a1424;}

/* ---------- space background + slow ambient glows ---------- */
.stApp{color:var(--txt);font-family:'DM Sans',sans-serif;
background:radial-gradient(1000px 620px at 6% -8%,rgba(34,211,238,.17),transparent 60%),
radial-gradient(900px 600px at 100% 0%,rgba(167,139,250,.19),transparent 60%),
radial-gradient(800px 520px at 50% 118%,rgba(251,113,133,.10),transparent 60%),#050b18;}
.stApp:before,.stApp:after{content:"";position:fixed;border-radius:50%;filter:blur(40px);pointer-events:none;z-index:0;}
.stApp:before{width:520px;height:520px;left:-160px;top:34%;background:radial-gradient(circle,rgba(34,211,238,.13),transparent 66%);animation:drift 28s ease-in-out infinite alternate;}
.stApp:after{width:600px;height:600px;right:-200px;top:8%;background:radial-gradient(circle,rgba(167,139,250,.15),transparent 66%);animation:drift 34s ease-in-out infinite alternate-reverse;}
.stApp p,.stApp label,.stApp li,.stApp input,.stApp textarea,.stApp button,.stMarkdown{font-family:'DM Sans',sans-serif;}
h1,h2,h3,h4,.hero h1,.kpi .v,.sec b,.brand,.pid{font-family:'Sora',sans-serif!important;letter-spacing:-.02em;}
[data-testid="stHeader"]{background:transparent;}
footer{visibility:hidden;}
.block-container{max-width:1450px;padding-top:1.4rem;padding-bottom:3rem;position:relative;z-index:1;}
[data-testid="stSidebar"]{background:rgba(8,16,30,.72);backdrop-filter:blur(24px);border-right:1px solid var(--line);}

/* ---------- glass surfaces ---------- */
.card,.kpi,.watch,.insight,.rec,.tile,.mini{background:linear-gradient(160deg,rgba(255,255,255,.085),rgba(255,255,255,.03));
border:1px solid var(--line);backdrop-filter:blur(22px) saturate(150%);
box-shadow:0 18px 50px rgba(0,0,0,.35),inset 0 1px 0 rgba(255,255,255,.12);}
.card{border-radius:26px;padding:22px;margin:6px 0 16px;}
.lift{transition:transform .25s ease,box-shadow .25s ease,border-color .25s ease;}
.lift:hover{transform:translateY(-4px);box-shadow:0 26px 60px rgba(0,0,0,.45),inset 0 1px 0 rgba(255,255,255,.18);border-color:rgba(255,255,255,.22);}
div[data-testid="stPlotlyChart"]{background:linear-gradient(160deg,rgba(255,255,255,.06),rgba(255,255,255,.02));border:1px solid var(--line);
border-radius:24px;padding:8px;backdrop-filter:blur(18px);box-shadow:0 16px 44px rgba(0,0,0,.3),inset 0 1px 0 rgba(255,255,255,.08);}
div[data-testid="stDataFrame"]{border-radius:20px;overflow:hidden;border:1px solid var(--line);box-shadow:0 16px 44px rgba(0,0,0,.3);}
div[data-testid="stMetric"]{background:linear-gradient(160deg,rgba(255,255,255,.08),rgba(255,255,255,.025));border:1px solid var(--line);
border-radius:20px;padding:14px 16px;backdrop-filter:blur(18px);box-shadow:0 12px 34px rgba(0,0,0,.28),inset 0 1px 0 rgba(255,255,255,.1);}
div[data-testid="stMetricValue"]{font-family:'Sora',sans-serif;font-weight:700;}
div[data-testid="stExpander"]{background:rgba(255,255,255,.04);border:1px solid var(--line);border-radius:18px;}

/* ---------- floating tab bar (only the tab LIST is the glass pill) ---------- */
[role="tablist"],div[data-baseweb="tab-list"]{position:sticky;top:3.4rem;z-index:40;gap:4px;padding:6px;border-radius:999px;overflow-x:auto;
background:rgba(8,16,30,.74);border:1px solid var(--line)!important;backdrop-filter:blur(24px) saturate(160%);
box-shadow:0 14px 40px rgba(0,0,0,.4),inset 0 1px 0 rgba(255,255,255,.1);}
[role="tab"],button[data-baseweb="tab"]{border-radius:999px!important;padding:9px 18px!important;white-space:nowrap;background:transparent;transition:background .2s;}
[role="tab"]:hover{background:rgba(255,255,255,.07);}
[role="tab"][aria-selected="true"],button[data-baseweb="tab"][aria-selected="true"]{background:linear-gradient(135deg,#22d3ee,#818cf8 60%,#a78bfa)!important;box-shadow:0 8px 24px rgba(129,140,248,.45);}
[role="tab"][aria-selected="true"] p,button[data-baseweb="tab"][aria-selected="true"] p{color:#06101d!important;font-weight:700;}
.react-aria-SelectionIndicator,div[data-baseweb="tab-highlight"],div[data-baseweb="tab-border"]{display:none!important;}

/* ---------- inputs + buttons ---------- */
.stButton>button,.stDownloadButton>button{background:linear-gradient(135deg,#22d3ee,#818cf8 55%,#a78bfa);color:#06101d;border:none;font-weight:700;
border-radius:14px;padding:.6rem 1rem;transition:all .2s;box-shadow:0 8px 24px rgba(129,140,248,.3);}
.stButton>button:hover,.stDownloadButton>button:hover{color:#06101d;transform:translateY(-2px);box-shadow:0 14px 34px rgba(129,140,248,.5);}
div[data-baseweb="select"]>div,.stTextInput input,.stNumberInput input{background:rgba(255,255,255,.05)!important;border:1px solid var(--line)!important;border-radius:14px!important;}

/* ---------- hero (spatial orbit) ---------- */
.hero{position:relative;display:grid;grid-template-columns:1.5fr .9fr;gap:20px;overflow:hidden;border-radius:34px;padding:34px 40px;margin-bottom:22px;
background:linear-gradient(125deg,rgba(34,211,238,.15),rgba(129,140,248,.12) 48%,rgba(167,139,250,.17));border:1px solid var(--line);
backdrop-filter:blur(26px) saturate(150%);box-shadow:0 34px 90px rgba(0,0,0,.5),inset 0 1px 0 rgba(255,255,255,.16),inset 0 -1px 0 rgba(255,255,255,.04);}
.eyebrow{font-size:11px;letter-spacing:.2em;color:var(--cyan);font-weight:700;}
.hero h1{font-size:40px;line-height:1.12;margin:8px 0 10px;color:#fff;font-weight:800;}
.grad{background:linear-gradient(90deg,#67e8f9,#818cf8,#c084fc);-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.hero p{color:#b9c6da;max-width:560px;font-size:15px;margin:0 0 16px;}
.pill{display:inline-flex;align-items:center;gap:7px;padding:6px 13px;margin:0 8px 6px 0;border-radius:999px;font-size:12.5px;color:#e2e8f0;
background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.14);backdrop-filter:blur(8px);}
.dot{width:8px;height:8px;border-radius:50%;background:#34d399;box-shadow:0 0 0 0 rgba(52,211,153,.7);animation:pulse 2s infinite;}
.orbit{position:relative;min-height:230px;}
.orbit .r{position:absolute;left:50%;top:50%;border-radius:50%;border:1px dashed rgba(255,255,255,.17);transform:translate(-50%,-50%);}
.r1{width:130px;height:130px;}
.r2{width:210px;height:210px;animation:spin 40s linear infinite;}
.r3{width:290px;height:290px;border-color:rgba(167,139,250,.24);animation:spin 70s linear infinite reverse;}
.core{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);width:78px;height:78px;border-radius:50%;display:grid;place-items:center;font-size:32px;
background:radial-gradient(circle at 30% 30%,#67e8f9,#818cf8 60%,#7c3aed);box-shadow:0 0 60px rgba(129,140,248,.65),inset 0 2px 6px rgba(255,255,255,.4);}
.fchip{position:absolute;padding:9px 14px;border-radius:16px;background:rgba(255,255,255,.09);border:1px solid rgba(255,255,255,.2);backdrop-filter:blur(14px);
font-size:11.5px;color:#cbd5e1;box-shadow:0 14px 34px rgba(0,0,0,.38);animation:float 7s ease-in-out infinite;}
.fchip b{display:block;font-family:'Sora',sans-serif;font-size:19px;color:#fff;}
.fc1{left:0;top:6%;}.fc2{right:0;top:38%;animation-delay:-2.3s;}.fc3{left:10%;bottom:0;animation-delay:-4.6s;}

/* ---------- top bar, sections ---------- */
.topbar{display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;padding:10px 18px;border-radius:18px;background:rgba(255,255,255,.05);
border:1px solid var(--line);backdrop-filter:blur(18px);}
.topbar .L{display:flex;align-items:center;gap:10px;font-family:'Sora',sans-serif;font-weight:700;font-size:15px;}
.topbar .L span,.brand span{width:32px;height:32px;border-radius:11px;display:flex;align-items:center;justify-content:center;background:linear-gradient(135deg,#22d3ee,#a78bfa);}
.topbar .R{display:flex;align-items:center;gap:14px;color:var(--mut);font-size:13px;}
.av{width:36px;height:36px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:13px;color:#06101d;background:linear-gradient(135deg,#fbbf24,#fb7185);}
.alert{display:flex;gap:12px;align-items:center;padding:14px 20px;margin-bottom:18px;border-radius:20px;font-size:14px;color:#fde2e4;
background:linear-gradient(100deg,rgba(251,113,133,.22),rgba(251,113,133,.05));border:1px solid rgba(251,113,133,.38);backdrop-filter:blur(16px);}
.sec{margin:30px 0 12px;padding-left:14px;border-left:4px solid var(--cyan);}
.sec b{font-size:21px;color:#f8fafc;}.sec div{color:var(--mut);font-size:13px;margin-top:2px;}
.brand{display:flex;align-items:center;gap:10px;font-weight:800;font-size:17px;margin-bottom:6px;}

/* ---------- KPI cards ---------- */
.grid{display:grid;grid-template-columns:repeat(var(--n),1fr);gap:14px;}
.kpi{position:relative;overflow:hidden;border-radius:24px;padding:18px 18px 16px;min-height:134px;transition:transform .25s,border-color .25s;}
.kpi:hover{transform:translateY(-5px) scale(1.01);border-color:var(--a);}
.kpi:before{content:"";position:absolute;left:0;top:0;right:0;height:3px;background:linear-gradient(90deg,var(--a),transparent);}
.kpi:after{content:"";position:absolute;right:-30px;bottom:-40px;width:130px;height:130px;border-radius:50%;background:var(--a);opacity:.14;filter:blur(20px);}
.kpi .ic{width:36px;height:36px;border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:18px;
background:color-mix(in srgb,var(--a) 20%,transparent);border:1px solid color-mix(in srgb,var(--a) 42%,transparent);}
.kpi .l{color:#a9b9cf;font-size:12.5px;font-weight:500;margin-top:11px;}
.kpi .v{font-size:27px;font-weight:800;margin-top:3px;color:#f8fafc;}
.kpi .s{color:var(--a);font-size:12px;margin-top:4px;}

/* ---------- workflow strip ---------- */
.flow{display:flex;flex-wrap:wrap;align-items:center;gap:6px;padding:16px 18px;border-radius:24px;background:rgba(255,255,255,.04);border:1px solid var(--line);backdrop-filter:blur(18px);}
.step{display:flex;align-items:center;gap:8px;padding:8px 13px;border-radius:14px;font-size:12.5px;background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.12);}
.step i{font-style:normal;width:20px;height:20px;border-radius:50%;display:grid;place-items:center;font-size:10.5px;font-weight:800;color:#06101d;background:linear-gradient(135deg,#22d3ee,#a78bfa);}
.arrow{color:#64748b;font-size:14px;}

/* ---------- profile / customer 360 ---------- */
.profile{text-align:center;}
.av.big{width:64px;height:64px;font-size:20px;margin:0 auto 10px;font-family:'Sora',sans-serif;box-shadow:0 10px 30px rgba(251,113,133,.35);}
.pid{font-size:20px;font-weight:800;}.psub{color:var(--mut);font-size:12.5px;margin-bottom:12px;}
.ring{width:158px;height:158px;border-radius:50%;margin:6px auto 10px;display:grid;place-items:center;
background:conic-gradient(var(--c) calc(var(--p)*1%),rgba(255,255,255,.09) 0);box-shadow:0 0 40px color-mix(in srgb,var(--c) 30%,transparent);}
.ringin{width:124px;height:124px;border-radius:50%;background:var(--deep);display:flex;flex-direction:column;align-items:center;justify-content:center;box-shadow:inset 0 2px 8px rgba(0,0,0,.5);}
.ringin b{font-family:'Sora',sans-serif;font-size:30px;line-height:1;}.ringin span{font-size:10.5px;color:var(--mut);margin-top:4px;}
.badge{display:inline-block;padding:4px 12px;border-radius:999px;font-size:12px;font-weight:700;color:var(--b);
background:color-mix(in srgb,var(--b) 16%,transparent);border:1px solid color-mix(in srgb,var(--b) 45%,transparent);}
.mini{border-radius:22px;padding:16px 18px;min-height:128px;}
.mini .l{color:var(--mut);font-size:12px;letter-spacing:.04em;}.mini .v{font-family:'Sora',sans-serif;font-size:24px;font-weight:800;margin:6px 0;}
.pbar{height:8px;border-radius:9px;background:rgba(255,255,255,.1);overflow:hidden;margin-top:8px;}
.pbar i{display:block;height:100%;border-radius:9px;background:linear-gradient(90deg,var(--c),color-mix(in srgb,var(--c) 40%,#fff));}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:12px;}
.tile{border-radius:18px;padding:12px 15px;}.tile .l{color:var(--mut);font-size:11.5px;}.tile .v{font-weight:700;font-size:15px;margin-top:3px;}

/* ---------- lists, insights, recommendations ---------- */
.item{border-radius:16px;padding:11px 15px;margin:8px 0;background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.09);border-left:3px solid rgba(34,211,238,.7);}
.item.up{border-left-color:#fb7185;background:rgba(251,113,133,.07);}.item.down{border-left-color:#34d399;background:rgba(52,211,153,.07);}.item.act{border-left-color:#a78bfa;}
.item .val{float:right;color:var(--mut);font-size:12px;}
.mbar{height:5px;border-radius:5px;background:rgba(255,255,255,.08);margin-top:8px;overflow:hidden;}
.mbar i{display:block;height:100%;border-radius:5px;}
.item.up .mbar i{background:linear-gradient(90deg,#fb7185,#f43f5e);}.item.down .mbar i{background:linear-gradient(90deg,#34d399,#22d3ee);}
.note{color:var(--mut);font-size:12.5px;line-height:1.55;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.07);border-radius:14px;padding:10px 14px;margin:8px 0 14px;}
.sim-banner{display:flex;gap:10px;align-items:center;padding:12px 16px;border-radius:16px;margin:8px 0 14px;font-size:13px;color:#fde68a;
background:linear-gradient(100deg,rgba(251,191,36,.16),rgba(251,191,36,.04));border:1px solid rgba(251,191,36,.32);}
.insight{border-radius:20px;padding:16px 18px;font-size:14px;line-height:1.55;min-height:128px;border-left:4px solid var(--violet);}
.insight .t{color:var(--mut);font-size:11.5px;letter-spacing:.06em;margin-bottom:6px;text-transform:uppercase;}
.rec{border-radius:20px;padding:15px 18px;margin:10px 0;border-left:4px solid var(--a);}
.rec .top{display:flex;gap:12px;align-items:center;margin-bottom:8px;font-size:15px;}
.rec .row{font-size:13px;color:#c3cfdf;margin:3px 0;}.rec .row span{display:inline-block;min-width:104px;color:var(--mut);font-size:11.5px;letter-spacing:.04em;text-transform:uppercase;}
.delta{border-radius:24px;padding:22px;text-align:center;min-height:240px;display:flex;flex-direction:column;justify-content:center;
background:linear-gradient(160deg,color-mix(in srgb,var(--c) 18%,transparent),rgba(255,255,255,.03));border:1px solid color-mix(in srgb,var(--c) 45%,transparent);}
.delta .big{font-family:'Sora',sans-serif;font-size:40px;font-weight:800;color:var(--c);}.delta .cap{color:var(--mut);font-size:12.5px;}
.watch{border-radius:22px;padding:16px;border-color:rgba(251,113,133,.28);}
.watch .av{width:32px;height:32px;margin-bottom:8px;font-size:12px;}
.watch .bar{height:7px;border-radius:9px;background:rgba(255,255,255,.1);margin:10px 0 8px;overflow:hidden;}
.watch .bar i{display:block;height:100%;background:linear-gradient(90deg,#fbbf24,#fb7185);}
.watch .meta{color:var(--mut);font-size:12px;line-height:1.7;}
.chip{display:inline-block;background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.12);border-radius:10px;padding:7px 11px;margin:4px 4px 0 0;font-size:12px;}
.footer{text-align:center;color:#64748b;font-size:11px;padding:28px 0 4px;}

@keyframes pulse{70%{box-shadow:0 0 0 9px rgba(52,211,153,0);}100%{box-shadow:0 0 0 0 rgba(52,211,153,0);}}
@keyframes float{50%{transform:translateY(-9px);}}
@keyframes spin{to{transform:translate(-50%,-50%) rotate(360deg);}}
@keyframes drift{to{transform:translate(70px,-50px) scale(1.15);}}
@media (max-width:1100px){.grid{grid-template-columns:repeat(2,1fr);}}
@media (max-width:900px){.hero{grid-template-columns:1fr;padding:24px;}.orbit{display:none;}.hero h1{font-size:30px;}.tiles{grid-template-columns:repeat(2,1fr);}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

_ACCENTS = [C["blue"], C["red"], C["amber"], C["violet"], C["green"], "#f472b6"]


def style(fig, h=380, title=None):
    """Apply the shared dark / transparent Plotly look."""
    fig.update_layout(
        template="plotly_dark", title=dict(text=title, font=dict(family="Sora", size=15)), height=h,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=C["text"], family="DM Sans"), legend_title="",
        colorway=[C["blue"], C["violet"], C["red"], C["amber"], C["green"]],
        hoverlabel=dict(bgcolor="#0b1a2e", bordercolor="#334155", font_size=13),
        margin=dict(l=14, r=14, t=54, b=14))
    fig.update_xaxes(gridcolor="rgba(148,163,184,.08)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,.08)", zeroline=False)
    return fig


def show(fig, key):
    st.plotly_chart(fig, key=key, **W)


def kpi_grid(items):
    """KPI cards in one CSS grid, so every card has the same height."""
    cards = "".join(
        f'<div class="kpi" style="--a:{_ACCENTS[i % len(_ACCENTS)]}"><div class="ic">{icon}</div>'
        f'<div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'
        for i, (icon, label, value, sub) in enumerate(items))
    st.markdown(f'<div class="grid" style="--n:{len(items)}">{cards}</div>', unsafe_allow_html=True)


def pad_axis(fig, values, low=0.0, high_factor=1.25):
    """Leave headroom so the text labels outside the bars are not cut off."""
    values = [float(v) for v in values] or [1.0]
    hi_v, lo_v = max(values), min(values)
    span = max(hi_v - min(lo_v, low), 1.0)
    upper = max(hi_v * high_factor, hi_v + 0.16 * span, 1.0)
    lower = min(low, lo_v * high_factor, lo_v - 0.16 * span) if lo_v < 0 else low
    fig.update_xaxes(range=[lower, upper])


def section(title, sub=""):
    st.markdown(f'<div class="sec"><b>{title}</b><div>{sub}</div></div>', unsafe_allow_html=True)


def badge(text, color):
    return f'<span class="badge" style="--b:{color}">{text}</span>'


def ring_html(percent, color, label):
    return (f'<div class="ring" style="--p:{percent:.1f};--c:{color}"><div class="ringin">'
            f'<b>{percent:.0f}%</b><span>{label}</span></div></div>')


def months(n):
    n = int(round(float(n)))
    return f"{n} month" + ("" if n == 1 else "s")


def md_bold(text):
    """Turn **bold** into <b>bold</b> (insights come from main.py as plain text)."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


# =============================================================================
# 2. LOAD THE PIPELINE (cached) AND BUILD THE CURRENT VIEW
# =============================================================================
@st.cache_resource(show_spinner="Training models on the customer data...")
def load_bundle():
    return engine.run_pipeline()


try:
    bundle = load_bundle()
except FileNotFoundError as err:
    st.error(f"📁 {err}")
    st.stop()
except Exception as err:  # keep the app readable instead of showing a traceback
    st.error(f"Could not start the platform: {err}")
    st.stop()

cmp_df = bundle["comparison"]
main_metrics = cmp_df.loc[engine.MAIN_MODEL]
acc, auc = main_metrics["Accuracy"], main_metrics["ROC-AUC"]

with st.sidebar:
    st.markdown('<div class="brand"><span>🤖</span>Customer Intelligence</div>', unsafe_allow_html=True)
    st.caption("Risk thresholds")
    high_t = st.slider("High-risk threshold", 0.40, 0.90, engine.HIGH_MIN, 0.05)
    med_t = st.slider("Medium-risk threshold", 0.10, high_t - 0.05, engine.LOW_MAX, 0.05)
    st.caption("Thresholds apply to every risk level shown in the platform.")
    st.divider()
    st.markdown("### 🎛️ Scope")
    scope = st.radio("Customers to analyse", ["All customers", "Unseen test customers only"],
                     help="Test customers were never used for training, so their predictions are the most honest.")
    st.markdown("### 🔎 Dataset filter")
    all_contracts = sorted(bundle["df"].Contract.unique())
    all_internet = sorted(bundle["df"].InternetService.unique())
    f_contract = st.multiselect("Contract", all_contracts, default=all_contracts)
    f_internet = st.multiselect("Internet", all_internet, default=all_internet)
    st.divider()
    st.caption(f"🧠 Main model: {engine.MAIN_MODEL}\n\n🏆 Best ROC-AUC: {bundle['best_model']}\n\n"
               f"👥 {len(bundle['df']):,} customers • {len(bundle['feature_columns'])} features")

# one table holds everything we show: probability, risk, priority, segment, signals, actions
scored = bundle["results"].copy()
scored["RiskLevel"] = engine.risk_levels(scored["LeavingProbability"], med_t, high_t)
if scope.startswith("Unseen"):
    scored = scored[scored["DataSplit"].str.startswith("Test")]
fdf = scored[scored.Contract.isin(f_contract) & scored.InternetService.isin(f_internet)]
if fdf.empty:
    st.warning("No customers match the sidebar filters. Select at least one contract and one internet type.")
    st.stop()

total, left = len(fdf), int((fdf.Churn == "Yes").sum())
rate = left / total * 100
rev_loss = fdf.loc[fdf.Churn == "Yes", "MonthlyCharges"].sum()
high_df = fdf[fdf.RiskLevel == "High Risk"]
urgent_df = fdf[fdf.RetentionPriority == "Urgent"]
SEG_NAMES = sorted(bundle["segment_summary"]["Segment"])
PRICE_CORR = float(np.corrcoef(bundle["df"]["MonthlyCharges"],
                               (bundle["df"][engine.INTERNET_ADDONS] == "Yes").sum(axis=1))[0, 1])
PRICE_NOTE = ("⚠️ <b>Price what-ifs are the least reliable.</b> In this dataset the monthly bill moves together with the services a "
              f"customer has (correlation {PRICE_CORR:.2f} with the number of add-ons), so the Logistic Regression can give price "
              "a negative weight and show risk <i>rising</i> after a price cut. Use contract, support and payment levers for decisions.")
SEG_COLORS = {name: SEG_PALETTE[i % len(SEG_PALETTE)] for i, name in enumerate(SEG_NAMES)}


# =============================================================================
# 3. HEADER: top bar, hero, alert, KPI cards
# =============================================================================
st.markdown(f"""<div class="topbar"><div class="L"><span>🤖</span>Customer Intelligence</div>
<div class="R"><span>📅 {datetime.now():%d %b %Y}</span><span>🧠 {engine.MAIN_MODEL}</span><div class="av">AD</div></div></div>
<div class="hero"><div>
<div class="eyebrow">AI-DRIVEN CUSTOMER INTELLIGENCE PLATFORM</div>
<h1>Know who is about to leave, <span class="grad">why, and what to do next.</span></h1>
<p>Churn prediction, retention priority, customer segments and a what-if simulator in one place.</p>
<span class="pill"><span class="dot"></span>Model live</span><span class="pill">🧩 {len(bundle["feature_columns"])} features</span>
<span class="pill">📈 AUC {auc:.2f}</span><span class="pill">👥 {len(bundle["df"]):,} customers</span></div>
<div class="orbit"><div class="r r3"></div><div class="r r2"></div><div class="r r1"></div><div class="core">🛰️</div>
<div class="fchip fc1">High risk<b>{len(high_df):,}</b></div><div class="fchip fc2">Urgent priority<b>{len(urgent_df):,}</b></div>
<div class="fchip fc3">Leaving rate<b>{rate:.1f}%</b></div></div></div>""", unsafe_allow_html=True)

st.markdown(f'<div class="alert">🚨 <span><b>{len(high_df):,} customers</b> are at high risk of leaving, putting '
            f'<b>${high_df.MonthlyCharges.sum():,.0f}</b> of monthly revenue at risk. '
            f'Open the <b>High Risk</b> tab to plan outreach.</span></div>', unsafe_allow_html=True)

kpi_grid([
    ("👥", "Total customers", f"{total:,}", "In current filter"),
    ("⚠️", "Customers leaving", f"{left:,}", f"${rev_loss / 1000:,.0f}K monthly revenue lost"),
    ("📈", "Leaving rate", f"{rate:.1f}%", f"Dataset avg {(bundle['df'].Churn == 'Yes').mean() * 100:.1f}%"),
    ("🎯", "Model accuracy", f"{acc * 100:.1f}%",
     f"Prec {main_metrics['Precision'] * 100:.0f}% · Recall {main_metrics['Recall'] * 100:.0f}%"),
    ("🔴", "High-risk customers", f"{len(high_df):,}", f"{len(high_df) / total * 100:.1f}% of customers"),
    ("🚨", "Urgent retention", f"{len(urgent_df):,}", "Priority score 75 or more"),
])
st.write("")

tabs = st.tabs(["🏠 Overview", "🎯 Prediction", "🧬 Customer 360", "🧪 What-If", "🔴 High Risk",
                "📊 Analytics", "📈 Model", "🚀 Action Center"])


# =============================================================================
# 4. REUSABLE CHART HELPERS
# =============================================================================
def leave_rate(s):
    return (s == "Yes").mean() * 100


def rate_by(col, data=None):
    d = fdf if data is None else data
    r = d.groupby(col)["Churn"].apply(leave_rate).reset_index(name="Leaving Rate")
    return r.sort_values("Leaving Rate")


def rate_bar(col, title, key, h=340):
    r = rate_by(col)
    fig = px.bar(r, x="Leaving Rate", y=col, orientation="h", text="Leaving Rate", color="Leaving Rate",
                 color_continuous_scale=["#38bdf8", "#818cf8", "#fb4d64"])
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
    fig.update_coloraxes(showscale=False)
    fig.update_layout(xaxis_title="Leaving rate (%)", yaxis_title="")
    pad_axis(fig, r["Leaving Rate"])
    show(style(fig, h, title), key)


def donut(labels, values, colors, center, title, key, h=340):
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=.7, sort=False,
                           marker=dict(colors=colors, line=dict(color="#050b18", width=3)), textinfo="percent"))
    fig.add_annotation(text=center, showarrow=False, font=dict(size=19, family="Sora"))
    show(style(fig, h, title), key)


def gauge(value_pct, color, title, key, h=250):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value_pct, number=dict(suffix="%", font=dict(size=40, family="Sora")),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=color), bgcolor="rgba(255,255,255,.06)", borderwidth=0,
                   steps=[dict(range=[0, med_t * 100], color="rgba(52,211,153,.16)"),
                          dict(range=[med_t * 100, high_t * 100], color="rgba(251,191,36,.16)"),
                          dict(range=[high_t * 100, 100], color="rgba(251,113,133,.18)")])))
    show(style(fig, h, title), key)


def pick_customer(prefix, intro):
    """Search box + selectbox listing customers (highest retention priority first)."""
    st.caption(intro)
    ordered = fdf.sort_values("RetentionPriorityScore", ascending=False)
    query = st.text_input("🔎 Search customer ID", key=f"{prefix}_q", placeholder="e.g. 7590-VHVEG")
    if query:
        ordered = ordered[ordered.customerID.str.contains(query, case=False, na=False, regex=False)]
    if ordered.empty:
        st.info("No customer matches this search. Clear the search box or change the sidebar filters.")
        return None
    labels = dict(zip(ordered.customerID,
                      ordered.customerID + "  ·  " + ordered.RetentionPriority + " priority  ·  "
                      + (ordered.LeavingProbability * 100).round(0).astype(int).astype(str) + "% risk"))
    cid = st.selectbox("Select customer", list(labels), format_func=labels.get, key=f"{prefix}_sel")
    return fdf[fdf.customerID == cid].iloc[0]


# =============================================================================
# 5. CUSTOMER INTELLIGENCE BLOCKS (used by Prediction, Customer 360, High Risk)
# =============================================================================
def render_summary(a):
    """Customer ID, probability, risk level, retention priority, segment, tenure, contract ..."""
    c = a["customer"]
    cid = c.get("customerID", "Custom profile")
    rc, pc = RISK_COLORS[a["risk_level"]], PRIORITY_COLORS[a["priority_level"]]
    initials = cid[:2].upper() if "customerID" in c else "CP"
    left_col, right_col = st.columns([1, 2.3])
    left_col.markdown(
        f'<div class="card profile lift"><div class="av big">{initials}</div><div class="pid">{cid}</div>'
        f'<div class="psub">{c["Contract"]} · {c["InternetService"]}</div>'
        f'{ring_html(a["probability"] * 100, rc, "leaving probability")}'
        f'{badge(RISK_ICON[a["risk_level"]] + " " + a["risk_level"], rc)}</div>', unsafe_allow_html=True)
    with right_col:
        m1, m2, m3 = st.columns(3)
        m1.markdown(f'<div class="mini lift"><div class="l">RISK LEVEL</div><div class="v" style="color:{rc}">{a["risk_level"]}</div>'
                    f'<div class="l">Average customer: {(bundle["df"].Churn == "Yes").mean() * 100:.1f}%</div></div>',
                    unsafe_allow_html=True)
        m2.markdown(f'<div class="mini lift"><div class="l">RETENTION PRIORITY</div>'
                    f'<div class="v" style="color:{pc}">{PRIORITY_ICON[a["priority_level"]]} {a["priority_level"]}</div>'
                    f'<div class="l">Score {a["priority_score"]:.1f} / 100</div>'
                    f'<div class="pbar" style="--c:{pc}"><i style="width:{a["priority_score"]:.0f}%"></i></div></div>',
                    unsafe_allow_html=True)
        m3.markdown(f'<div class="mini lift"><div class="l">CUSTOMER SEGMENT</div>'
                    f'<div class="v" style="font-size:16px;line-height:1.35;color:{SEG_COLORS.get(a["segment"], C["blue"])}">{a["segment"]}</div>'
                    f'<div class="l">K-Means segment</div></div>', unsafe_allow_html=True)
        tiles = [("Tenure", months(c["tenure"])), ("Contract", c["Contract"]),
                 ("Internet service", c["InternetService"]), ("Monthly charges", f'${c["MonthlyCharges"]:.2f}'),
                 ("Total charges", f'${c["TotalCharges"]:,.2f}'), ("Payment method", c["PaymentMethod"])]
        st.markdown('<div class="tiles">' + "".join(
            f'<div class="tile lift"><div class="l">{label}</div><div class="v">{value}</div></div>'
            for label, value in tiles) + '</div>', unsafe_allow_html=True)


def render_priority_breakdown(a, uid):
    with st.expander("How is the Retention Priority Score calculated?"):
        parts = a["priority_parts"]
        names = list(engine.PRIORITY_WEIGHTS)
        fig = go.Figure([
            go.Bar(y=names, x=[engine.PRIORITY_WEIGHTS[n] for n in names], orientation="h", name="Maximum points",
                   marker_color="rgba(255,255,255,.08)"),
            go.Bar(y=names, x=[parts[n] for n in names], orientation="h", name="This customer",
                   marker_color=PRIORITY_COLORS[a["priority_level"]],
                   text=[f"{parts[n]:.1f}" for n in names], textposition="inside")])
        fig.update_layout(barmode="overlay", xaxis_title="Points", yaxis=dict(autorange="reversed"))
        show(style(fig, 300, f"Score {a['priority_score']:.1f} = sum of five business factors"), f"pb_{uid}")
        st.markdown('<div class="note">The score blends the model\'s leaving probability (50 points) with customer value, '
                    'early tenure, contract risk and other risk indicators (50 points together). '
                    'Levels: 0-29 Low, 30-49 Medium, 50-74 High, 75-100 Urgent.</div>', unsafe_allow_html=True)


def render_ml_explanation(a):
    section("🔬 ML model explanation", "Step 6 · actual feature contributions from the Logistic Regression")
    st.markdown('<div class="note"><b>Positive</b> contribution pushes the prediction toward the customer <b>leaving</b>. '
                '<b>Negative</b> contribution pushes it toward <b>staying</b>. Only the customer\'s active features are shown; '
                'the baseline category of each feature (for example Month-to-month contract) has no separate weight. '
                'This describes model behaviour and does not prove cause.</div>', unsafe_allow_html=True)
    pos, neg = a["positive_factors"], a["negative_factors"]
    peak = max([abs(v) for v in list(pos.Contribution) + list(neg.Contribution)] + [1e-9])
    x1, x2 = st.columns(2)
    for col, data, cls, icon, head in [(x1, pos, "up", "🔴", "Pushing toward leaving"),
                                       (x2, neg, "down", "🟢", "Pushing toward staying")]:
        col.markdown(f"**{head}**")
        if data.empty:
            col.info("No active factors in this direction.")
        for _, f in data.iterrows():
            width = abs(f["Contribution"]) / peak * 100
            col.markdown(f'<div class="item {cls}">{icon} <b>{f["Label"]}</b><span class="val">{f["Contribution"]:+.3f}</span>'
                         f'<div class="mbar"><i style="width:{width:.0f}%"></i></div></div>', unsafe_allow_html=True)


def render_signals_and_recommendations(a):
    section("🔍 Business risk signals", "Step 7 · rule based, not machine learning")
    st.markdown('<div class="note">These are <b>predefined business indicators</b>. They are <b>not</b> AI explanations '
                'and they do <b>not</b> prove why the customer will leave.</div>', unsafe_allow_html=True)
    if a["signals"]:
        st.markdown("".join(f'<span class="chip">🔹 {s}</span>' for s in a["signals"]), unsafe_allow_html=True)
    else:
        st.info("No rule-based risk signals found for this customer.")

    section("💡 Smart retention recommendations", "Step 9 · what the business can do")
    for r in a["recommendations"]:
        color = REC_COLORS[r["Priority"]]
        st.markdown(f'<div class="rec lift" style="--a:{color}"><div class="top">{badge(r["Priority"], color)}'
                    f'<b>{r["Action"]}</b></div><div class="row"><span>Reason</span>{r["Reason"]}</div>'
                    f'<div class="row"><span>Expected goal</span>{r["Goal"]} <i style="color:#64748b">(not guaranteed)</i></div></div>',
                    unsafe_allow_html=True)


def render_whatif(customer, uid):
    """Interactive What-If Retention Simulator (a model simulation, NOT a guarantee)."""
    base = engine.normalize_customer(customer)
    has_net = base["InternetService"] != "No"
    key = lambda name: f"wi_{uid}_{name}"
    start = dict(contract=base["Contract"], security=base["OnlineSecurity"], support=base["TechSupport"],
                 payment=base["PaymentMethod"], monthly=float(base["MonthlyCharges"]))
    for name, value in start.items():
        st.session_state.setdefault(key(name), value)

    def apply_preset(name):
        if name == "reset":
            for n, v in start.items():
                st.session_state[key(n)] = v
        if name in ("contract", "bundle"):
            st.session_state[key("contract")] = "Two year"
        if name in ("protect", "bundle") and has_net:
            st.session_state[key("security")] = "Yes"
            st.session_state[key("support")] = "Yes"
        if name in ("autopay", "bundle"):
            st.session_state[key("payment")] = "Credit card (automatic)"
        if name == "price":
            st.session_state[key("monthly")] = round(start["monthly"] * 0.9, 1)

    section("🧪 What-if retention simulator", "Step 10 · change the customer's profile and watch the model's prediction move")
    st.markdown('<div class="sim-banner">⚠️ <span><b>Model simulation, not a guarantee.</b> It shows how this model\'s prediction '
                'changes if the inputs change. It does not prove the customer will actually stay.</span></div>',
                unsafe_allow_html=True)

    p = st.columns(6)
    for col, (label, name) in zip(p, [("🏆 Full bundle", "bundle"), ("📄 2-year contract", "contract"), ("🛡️ Add protection", "protect"),
                                      ("💳 Auto-pay", "autopay"), ("💰 10% price cut ⚠️", "price"), ("↩️ Reset", "reset")]):
        col.button(label, key=key("btn_" + name), on_click=apply_preset, args=(name,), **W)

    c1, c2, c3 = st.columns(3)
    new_contract = c1.selectbox("Contract", engine.CONTRACT_OPTIONS, key=key("contract"))
    new_payment = c2.selectbox("Payment method", engine.PAYMENT_OPTIONS, key=key("payment"))
    new_monthly = c3.slider("Monthly charges ($)", 0.0, 150.0, step=0.5, key=key("monthly"))
    c4, c5 = st.columns(2)
    sec_options = ["Yes", "No"] if has_net else ["No internet service"]
    new_security = c4.selectbox("Online security", sec_options, key=key("security"), disabled=not has_net)
    new_support = c5.selectbox("Tech support", sec_options, key=key("support"), disabled=not has_net)
    if not has_net:
        st.caption("This customer has no internet service, so online security and tech support cannot be added.")

    changes = {}
    if new_contract != base["Contract"]:
        changes["Contract"] = new_contract
    if new_payment != base["PaymentMethod"]:
        changes["PaymentMethod"] = new_payment
    if abs(new_monthly - base["MonthlyCharges"]) > 1e-9:
        changes["MonthlyCharges"] = new_monthly
    if has_net and new_security != base["OnlineSecurity"]:
        changes["OnlineSecurity"] = new_security
    if has_net and new_support != base["TechSupport"]:
        changes["TechSupport"] = new_support

    if "MonthlyCharges" in changes:
        st.markdown(f'<div class="sim-banner"><span>{PRICE_NOTE}</span></div>', unsafe_allow_html=True)
    sim = engine.what_if_simulation(base, changes, bundle, med_t, high_t)
    diff = sim["RiskChangePercentagePoints"]
    d_color = C["green"] if diff < -0.005 else C["red"] if diff > 0.005 else C["muted"]
    d_text = "No change yet" if abs(diff) <= 0.005 else f"{diff:+.1f} pts"

    st.markdown('<div class="flow"><div class="step"><i>1</i>Current profile</div><span class="arrow">→</span>'
                '<div class="step"><i>2</i>Current leaving probability</div><span class="arrow">→</span>'
                '<div class="step"><i>3</i>Current risk level</div><span class="arrow">→</span>'
                '<div class="step"><i>4</i>Simulated changes</div><span class="arrow">→</span>'
                '<div class="step"><i>5</i>Risk difference</div></div>', unsafe_allow_html=True)
    g1, g2, g3 = st.columns([1.1, 0.8, 1.1])
    with g1:
        gauge(sim["CurrentRiskPercent"], RISK_COLORS[sim["CurrentRiskLevel"]], "Current leaving probability", key("g_now"))
        st.markdown(f'{badge(RISK_ICON[sim["CurrentRiskLevel"]] + " " + sim["CurrentRiskLevel"], RISK_COLORS[sim["CurrentRiskLevel"]])} '
                    f'{badge("Priority: " + sim["CurrentPriority"] + f" ({sim['CurrentPriorityScore']:.0f})", PRIORITY_COLORS[sim["CurrentPriority"]])}',
                    unsafe_allow_html=True)
    with g2:
        st.markdown(f'<div class="delta" style="--c:{d_color}"><div class="cap">Risk change (simulated − current)</div>'
                    f'<div class="big">{d_text}</div><div class="cap">{sim["CurrentRiskPercent"]:.1f}% → {sim["NewRiskPercent"]:.1f}%</div></div>',
                    unsafe_allow_html=True)
    with g3:
        gauge(sim["NewRiskPercent"], RISK_COLORS[sim["NewRiskLevel"]], "Simulated leaving probability", key("g_new"))
        st.markdown(f'{badge(RISK_ICON[sim["NewRiskLevel"]] + " " + sim["NewRiskLevel"], RISK_COLORS[sim["NewRiskLevel"]])} '
                    f'{badge("Priority: " + sim["NewPriority"] + f" ({sim['NewPriorityScore']:.0f})", PRIORITY_COLORS[sim["NewPriority"]])}',
                    unsafe_allow_html=True)
    for note in sim["Notes"]:
        st.caption(note)

    # effect of every standard retention lever, one at a time (this was the original simulator)
    levers = {"Move to 1-year contract": {"Contract": "One year"}, "Move to 2-year contract": {"Contract": "Two year"},
              "Switch to automatic card payment": {"PaymentMethod": "Credit card (automatic)"},
              "Give a 10% price cut ⚠️": {"MonthlyCharges": base["MonthlyCharges"] * 0.9}}
    if has_net:
        levers["Add tech support"] = {"TechSupport": "Yes"}
        levers["Add online security"] = {"OnlineSecurity": "Yes"}
    impact = pd.DataFrame({"Action": list(levers),
                           "Change": [engine.what_if_simulation(base, ch, bundle, med_t, high_t)["RiskChangePercentagePoints"]
                                      for ch in levers.values()]}).sort_values("Change", ascending=False)
    fig = px.bar(impact, x="Change", y="Action", orientation="h", text="Change", color="Change",
                 color_continuous_scale=[C["green"], "#334155", C["red"]], color_continuous_midpoint=0)
    fig.update_traces(texttemplate="%{text:+.1f} pts", textposition="outside", cliponaxis=False)
    fig.update_coloraxes(showscale=False)
    fig.update_layout(xaxis_title="Change in leaving probability (percentage points)", yaxis_title="")
    pad_axis(fig, impact["Change"], low=0.0, high_factor=1.3)
    show(style(fig, 340, "Estimated effect of each action on its own"), key("impact"))
    st.markdown(f'<div class="note">{PRICE_NOTE}</div>', unsafe_allow_html=True)
    best = impact[~impact.Action.str.contains("price")].iloc[-1]   # price lever is excluded: it is unreliable
    if best.Change < 0:
        st.success(f"Best single lever: **{best.Action}** lowers the estimated risk by about {abs(best.Change):.1f} points "
                   f"(to {sim['CurrentRiskPercent'] + best.Change:.1f}%). These are model estimates, not guaranteed outcomes.")
    else:
        st.info("None of these actions lowers the estimated risk for this profile.")


def render_intelligence(a, uid, with_whatif=True):
    """The complete customer intelligence report for one analysed customer."""
    render_summary(a)
    render_priority_breakdown(a, uid)
    render_ml_explanation(a)
    render_signals_and_recommendations(a)
    cid = a["customer"].get("customerID", "custom_profile")
    try:
        st.download_button("📄 Download customer report (PDF)", engine.build_customer_pdf(a),
                           f"customer_report_{cid}.pdf", "application/pdf", key=f"pdf_{uid}", **W)
    except ImportError:
        st.caption("PDF export needs the fpdf2 package:  pip install fpdf2")
    except Exception as err:
        st.caption(f"PDF report is not available for this customer ({err}).")
    if with_whatif:
        render_whatif(a["customer"], uid)


# =============================================================================
# 6. TAB: OVERVIEW
# =============================================================================
with tabs[0]:
    section("🧭 How the platform thinks", "From raw customer data to a recommended action")
    steps = ["📥 Customer data", "🧹 Data processing", "🧠 Machine learning", "📈 Leaving probability", "🚦 Risk level",
             "🔬 ML explanation", "🔍 Business signals", "🎯 Retention priority", "💡 Recommended action", "🧪 What-if simulation"]
    st.markdown('<div class="flow">' + '<span class="arrow">→</span>'.join(
        f'<div class="step"><i>{n}</i>{s}</div>' for n, s in enumerate(steps, 1)) + '</div>', unsafe_allow_html=True)

    section("🤖 AI Business Insights", "Calculated automatically from the current data (patterns, not proof of cause)")
    insights = engine.generate_business_insights(fdf)
    if insights:
        st.markdown(f'<div class="grid" style="--n:{len(insights)}">' + "".join(
            f'<div class="insight lift"><div class="t">{item["icon"]} {item["title"]}</div>{md_bold(item["text"])}</div>'
            for item in insights) + '</div>', unsafe_allow_html=True)
    else:
        st.info("Not enough customers in the current filter to generate insights.")

    section("📊 Customer base at a glance")
    o1, o2, o3 = st.columns(3)
    with o1:
        donut(["Stayed", "Leaving"], [total - left, left], [C["blue"], C["red"]], f"<b>{rate:.1f}%</b><br>leaving",
              "Stayed vs leaving", "ov_status")
    with o2:
        counts = fdf.RiskLevel.value_counts().reindex(engine.RISK_LEVELS).fillna(0)
        donut(engine.RISK_LEVELS, counts.values, [RISK_COLORS[r] for r in engine.RISK_LEVELS],
              f"<b>{len(high_df):,}</b><br>high risk", "Risk distribution", "ov_risk")
    with o3:
        pc = fdf.RetentionPriority.value_counts().reindex(engine.PRIORITY_LEVELS).fillna(0).reset_index()
        pc.columns = ["Priority", "Customers"]
        fig = px.bar(pc, x="Priority", y="Customers", color="Priority", text="Customers",
                     color_discrete_map=PRIORITY_COLORS, category_orders={"Priority": engine.PRIORITY_LEVELS})
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Customers")
        show(style(fig, 340, "Retention priority distribution"), "ov_priority")

    r1, r2, r3 = st.columns(3)
    with r1:
        rate_bar("Contract", "Leaving rate by contract", "ov_contract")
    with r2:
        rate_bar("InternetService", "Leaving rate by internet service", "ov_internet")
    with r3:
        rate_bar("PaymentMethod", "Leaving rate by payment method", "ov_payment")

    s1, s2 = st.columns([1, 1.4])
    with s1:
        seg_counts = fdf.CustomerSegment.value_counts()
        donut(list(seg_counts.index), seg_counts.values, [SEG_COLORS.get(n, C["blue"]) for n in seg_counts.index],
              f"<b>{len(seg_counts)}</b><br>segments", "Customer segment distribution", "ov_segments", 360)
    with s2:
        seg_rate = rate_by("CustomerSegment")
        fig = px.bar(seg_rate, x="Leaving Rate", y="CustomerSegment", orientation="h", text="Leaving Rate",
                     color="CustomerSegment", color_discrete_map=SEG_COLORS)
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
        fig.update_layout(showlegend=False, xaxis_title="Leaving rate (%)", yaxis_title="")
        pad_axis(fig, seg_rate["Leaving Rate"])
        show(style(fig, 360, "Leaving rate by customer segment"), "ov_segrate")

    section("🚨 Watchlist", "Customers with the highest Retention Priority Score: contact these first")
    watch = fdf.nlargest(4, "RetentionPriorityScore")
    for col, (_, r) in zip(st.columns(4), watch.iterrows()):
        col.markdown(f'<div class="watch lift"><div class="av">{r.customerID[:2]}</div><b>{r.customerID}</b>'
                     f'<div class="bar"><i style="width:{r.LeavingProbability * 100:.0f}%"></i></div>'
                     f'<div class="meta"><b style="color:{RISK_COLORS[r.RiskLevel]}">{r.LeavingProbability * 100:.0f}% risk</b> • '
                     f'{PRIORITY_ICON[r.RetentionPriority]} {r.RetentionPriority} ({r.RetentionPriorityScore:.0f})<br>'
                     f'{r.Contract} • ${r.MonthlyCharges:.0f}/month • {months(r.tenure)}</div></div>', unsafe_allow_html=True)

    section("🌡️ Risk landscape", "How risk is spread and where it concentrates")
    v1, v2, v3 = st.columns(3)
    fig = px.histogram(fdf.assign(Probability=fdf.LeavingProbability * 100), x="Probability", color="RiskLevel", nbins=30,
                       category_orders={"RiskLevel": engine.RISK_LEVELS}, color_discrete_map=RISK_COLORS)
    fig.update_layout(xaxis_title="Leaving probability (%)", yaxis_title="Customers", bargap=.05)
    with v1:
        show(style(fig, 380, "Leaving probability distribution"), "ov_hist")
    hm = fdf.assign(Tenure=pd.cut(fdf.tenure, [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"]))
    hm = hm.pivot_table(index="Contract", columns="Tenure", values="Churn", observed=False, aggfunc=leave_rate)
    fig = px.imshow(hm, text_auto=".0f", aspect="auto", color_continuous_scale=["#0c2238", "#818cf8", "#fb7185"])
    fig.update_coloraxes(showscale=False)
    fig.update_layout(xaxis_title="Tenure (months)", yaxis_title="")
    with v2:
        show(style(fig, 380, "Leaving rate (%) by contract and tenure"), "ov_hm1")
    band = fdf.assign(Tenure=pd.cut(fdf.tenure, [-1, 6, 12, 24, 48, 72], labels=["0-6", "7-12", "13-24", "25-48", "49-72"]),
                      Bill=pd.cut(fdf.MonthlyCharges, [-1, 35, 60, 85, 200], labels=["$0-35", "$35-60", "$60-85", "$85+"]))
    hm2 = band.pivot_table(index="Bill", columns="Tenure", values="Churn", observed=False, aggfunc=leave_rate)
    fig = px.imshow(hm2, text_auto=".0f", aspect="auto", color_continuous_scale=["#0c2238", "#818cf8", "#fb7185"])
    fig.update_coloraxes(showscale=False)
    fig.update_layout(xaxis_title="Tenure (months)", yaxis_title="Monthly bill")
    with v3:
        show(style(fig, 380, "Leaving rate (%) by bill and tenure"), "ov_hm2")


# =============================================================================
# 7. TAB: PREDICTION (any customer profile)
# =============================================================================
YN, YNI = ["Yes", "No"], ["Yes", "No", "No internet service"]
FORM_DEFAULTS = dict(gender="Male", SeniorCitizen=0, Partner="Yes", Dependents="Yes", tenure=12, PhoneService="Yes",
                     MultipleLines="Yes", InternetService="DSL", OnlineSecurity="Yes", OnlineBackup="Yes",
                     DeviceProtection="Yes", TechSupport="Yes", StreamingTV="Yes", StreamingMovies="Yes",
                     Contract="Month-to-month", PaperlessBilling="Yes", PaymentMethod="Electronic check",
                     MonthlyCharges=70.0)
EXAMPLES = {
    "risk": dict(gender="Female", Partner="No", Dependents="No", tenure=3, InternetService="Fiber optic",
                 OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No", TechSupport="No", StreamingTV="Yes",
                 StreamingMovies="Yes", Contract="Month-to-month", PaperlessBilling="Yes",
                 PaymentMethod="Electronic check", MonthlyCharges=95.0),
    "loyal": dict(Partner="Yes", Dependents="Yes", tenure=60, InternetService="DSL", OnlineSecurity="Yes",
                  OnlineBackup="Yes", DeviceProtection="Yes", TechSupport="Yes", StreamingTV="No", StreamingMovies="No",
                  Contract="Two year", PaperlessBilling="No", PaymentMethod="Credit card (automatic)", MonthlyCharges=65.0),
}
for _name, _value in FORM_DEFAULTS.items():
    st.session_state.setdefault(f"pf_{_name}", _value)


def load_example(name):
    for field, value in {**FORM_DEFAULTS, **EXAMPLES[name]}.items():
        st.session_state[f"pf_{field}"] = value


with tabs[1]:
    section("🎯 Predict leaving risk", "Enter any customer profile (or load an example) and run the model")
    e1, e2, _ = st.columns([1, 1, 2])
    e1.button("⚠️ Load at-risk example", key="ex_risk", on_click=load_example, args=("risk",), **W)
    e2.button("💎 Load loyal example", key="ex_loyal", on_click=load_example, args=("loyal",), **W)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.selectbox("Gender", ["Male", "Female"], key="pf_gender")
        st.selectbox("Senior citizen", [0, 1], key="pf_SeniorCitizen")
        st.selectbox("Partner", YN, key="pf_Partner")
        st.selectbox("Dependents", YN, key="pf_Dependents")
        st.number_input("Tenure (months)", 0, 72, key="pf_tenure")
    with col_b:
        st.selectbox("Phone service", YN, key="pf_PhoneService")
        st.selectbox("Multiple lines", ["Yes", "No", "No phone service"], key="pf_MultipleLines")
        st.selectbox("Internet service", ["DSL", "Fiber optic", "No"], key="pf_InternetService")
        st.selectbox("Online security", YNI, key="pf_OnlineSecurity")
        st.selectbox("Online backup", YNI, key="pf_OnlineBackup")
    with col_c:
        st.selectbox("Device protection", YNI, key="pf_DeviceProtection")
        st.selectbox("Tech support", YNI, key="pf_TechSupport")
        st.selectbox("Streaming TV", YNI, key="pf_StreamingTV")
        st.selectbox("Streaming movies", YNI, key="pf_StreamingMovies")
        st.selectbox("Contract", engine.CONTRACT_OPTIONS, key="pf_Contract")
    d1, d2, d3 = st.columns(3)
    d1.selectbox("Paperless billing", YN, key="pf_PaperlessBilling")
    d2.selectbox("Payment method", engine.PAYMENT_OPTIONS, key="pf_PaymentMethod")
    d3.number_input("Monthly charges ($)", 0.0, 150.0, step=1.0, key="pf_MonthlyCharges")

    if st.button("🔮 Predict customer risk", key="predict_btn", **W):
        profile = {f: st.session_state[f"pf_{f}"] for f in engine.RAW_FEATURES if f != "TotalCharges"}
        profile["TotalCharges"] = profile["MonthlyCharges"] * profile["tenure"]
        st.session_state["pred_customer"] = engine.normalize_customer(profile)  # fixes impossible combinations

    if "pred_customer" in st.session_state:
        st.divider()
        custom = st.session_state["pred_customer"]
        analysis = engine.analyze_customer(custom, bundle, med_t, high_t)
        uid = "pred" + str(abs(hash(tuple(sorted((k_, str(v_)) for k_, v_ in custom.items())))) % 10 ** 8)
        render_intelligence(analysis, uid)
    else:
        st.info("Fill in the profile and press **Predict customer risk** to see the full intelligence report.")


# =============================================================================
# 8. TAB: CUSTOMER 360
# =============================================================================
with tabs[2]:
    section("🧬 Customer 360° profile", "Everything the platform knows about one customer")
    row = pick_customer("c360", "Customers are listed with the highest retention priority first.")
    if row is not None:
        render_intelligence(engine.analyze_customer(row, bundle, med_t, high_t), "c360_" + row.customerID)


# =============================================================================
# 9. TAB: WHAT-IF SIMULATOR
# =============================================================================
with tabs[3]:
    section("🧪 What-if retention simulator", "Pick a customer, change the plan, see the model's new prediction")
    row = pick_customer("whatif", "Start from any existing customer.")
    if row is not None:
        a_now = engine.analyze_customer(row, bundle, med_t, high_t)
        st.markdown(f'<div class="card">👤 <b>{row.customerID}</b> • {row.Contract} • {row.InternetService} • '
                    f'{row.PaymentMethod} • ${row.MonthlyCharges:.2f}/month • {months(row.tenure)} '
                    f'&nbsp;{badge(a_now["risk_level"], RISK_COLORS[a_now["risk_level"]])}</div>', unsafe_allow_html=True)
        render_whatif(a_now["customer"], "tab_" + row.customerID)


# =============================================================================
# 10. TAB: HIGH-RISK COMMAND CENTER
# =============================================================================
with tabs[4]:
    section("🔴 High-risk customer command center", "Search, filter, sort and export the customers who need attention")
    f1, f2, f3, f4 = st.columns(4)
    search = f1.text_input("🔎 Search customer ID", key="hr_search", placeholder="Search…")
    sel_risk = f2.multiselect("Risk level", engine.RISK_LEVELS, default=["High Risk"], key="hr_risk")
    sel_prio = f3.multiselect("Retention priority", engine.PRIORITY_LEVELS, default=engine.PRIORITY_LEVELS, key="hr_prio")
    seg_opts = sorted(fdf.CustomerSegment.unique())
    sel_seg = f4.multiselect("Customer segment", seg_opts, default=seg_opts, key="hr_seg")
    g1, g2, g3, g4 = st.columns(4)
    con_opts, net_opts = sorted(fdf.Contract.unique()), sorted(fdf.InternetService.unique())
    sel_con = g1.multiselect("Contract", con_opts, default=con_opts, key="hr_con")
    sel_net = g2.multiselect("Internet service", net_opts, default=net_opts, key="hr_net")
    sort_map = {"Leaving probability": "LeavingProbability", "Retention priority score": "RetentionPriorityScore",
                "Monthly charges": "MonthlyCharges", "Tenure": "tenure"}
    sort_by = g3.selectbox("Sort by", list(sort_map), key="hr_sort")
    ascending = g4.radio("Order", ["Highest first", "Lowest first"], horizontal=True, key="hr_order") == "Lowest first"

    flt = fdf[fdf.RiskLevel.isin(sel_risk) & fdf.RetentionPriority.isin(sel_prio) & fdf.CustomerSegment.isin(sel_seg)
              & fdf.Contract.isin(sel_con) & fdf.InternetService.isin(sel_net)]
    if search:
        flt = flt[flt.customerID.str.contains(search, case=False, na=False, regex=False)]
    flt = flt.sort_values(sort_map[sort_by], ascending=ascending)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total high-risk", f"{len(high_df):,}", help="All customers above the high-risk threshold in the current scope")
    m2.metric("High-risk %", f"{len(high_df) / total * 100:.1f}%")
    m3.metric("Avg risk (in view)", f"{flt.LeavingProbability.mean() * 100:.1f}%" if len(flt) else "–")
    m4.metric("Avg monthly $ (view)", f"${flt.MonthlyCharges.mean():.2f}" if len(flt) else "–")
    m5.metric("Urgent (in view)", f"{int((flt.RetentionPriority == 'Urgent').sum()):,}")
    st.caption(f"Showing {len(flt):,} of {total:,} customers. Scope: {scope.lower()}.")

    if flt.empty:
        st.warning("No customers match these filters. Clear the search box or widen the filters.")
    else:
        table = pd.DataFrame({
            "Customer ID": flt.customerID, "Risk %": (flt.LeavingProbability * 100).round(1),
            "Risk level": flt.RiskLevel.map(lambda r: f"{RISK_ICON[r]} {r}"),
            "Priority score": flt.RetentionPriorityScore,
            "Priority": flt.RetentionPriority.map(lambda r: f"{PRIORITY_ICON[r]} {r}"),
            "Segment": flt.CustomerSegment, "Contract": flt.Contract, "Internet": flt.InternetService,
            "Tenure": flt.tenure, "Monthly $": flt.MonthlyCharges, "Payment": flt.PaymentMethod,
            "Top recommended action": flt.TopAction})
        st.dataframe(table, hide_index=True, height=440, column_config={
            "Risk %": st.column_config.ProgressColumn("Risk %", min_value=0, max_value=100, format="%.1f%%"),
            "Priority score": st.column_config.ProgressColumn("Priority score", min_value=0, max_value=100, format="%.1f"),
            "Monthly $": st.column_config.NumberColumn(format="$%.2f")}, **W)
        st.download_button("⬇️ Download this list (CSV)", engine.build_risk_report(flt).to_csv(index=False),
                           "high_risk_customers.csv", "text/csv", key="hr_csv")

        st.divider()
        section("🔍 Inspect a customer from this list", "Full explanation, signals and recommended actions")
        top_ids = flt.customerID.head(500).tolist()
        sel = st.selectbox("Customer", top_ids, key="hr_inspect",
                           help="The first 500 customers of the current list are selectable here.")
        chosen = flt[flt.customerID == sel].iloc[0]
        render_intelligence(engine.analyze_customer(chosen, bundle, med_t, high_t), "hr_" + sel, with_whatif=False)
        st.caption("Open the Customer 360 or What-If tab to simulate retention actions for this customer.")


# =============================================================================
# 11. TAB: ANALYTICS CENTER
# =============================================================================
with tabs[5]:
    section("📊 Analytics center", "Interactive views of who leaves, and where risk concentrates")
    a1, a2 = st.columns(2)
    with a1:
        rate_bar("Contract", "Contract", "an_contract")
    with a2:
        rate_bar("InternetService", "Internet service", "an_internet")
    a3, a4 = st.columns(2)
    with a3:
        rate_bar("PaymentMethod", "Payment method", "an_payment")
    with a4:
        rate_bar("TechSupport", "Tech support", "an_support")

    section("🔬 Explore any feature", "Compare stayed vs left for any category")
    cat_cols = engine.CATEGORICAL_FEATURES + ["CustomerSegment", "RiskLevel", "RetentionPriority"]
    pick = st.selectbox("Compare stayed vs left by", cat_cols, index=cat_cols.index("Contract"), key="an_pick")
    ct = (pd.crosstab(fdf[pick], fdf.Churn, normalize="index") * 100).reset_index().melt(
        id_vars=pick, var_name="Status", value_name="Percentage")
    ct["Status"] = ct.Status.map({"No": "Stayed", "Yes": "Left"})
    fig = px.bar(ct, x=pick, y="Percentage", color="Status", barmode="group", text_auto=".1f",
                 color_discrete_map={"Stayed": C["blue"], "Left": C["red"]})
    show(style(fig, 400, f"Stayed vs left by {pick}"), "an_explore")

    section("⏳ Tenure and monthly charges")
    n1, n2 = st.columns(2)
    outcome = fdf.assign(Outcome=fdf.Churn.map({"No": "Stayed", "Yes": "Left"}))
    fig = px.histogram(outcome, x="tenure", color="Outcome", nbins=36, barmode="overlay", opacity=.7,
                       color_discrete_map={"Stayed": C["blue"], "Left": C["red"]})
    fig.update_layout(xaxis_title="Tenure (months)", yaxis_title="Customers")
    with n1:
        show(style(fig, 380, "Tenure distribution"), "an_tenure")
    tb = fdf.assign(Band=pd.cut(fdf.tenure, [-1, 6, 12, 24, 48, 72], labels=["0-6", "7-12", "13-24", "25-48", "49-72"]))
    tb = tb.groupby("Band", observed=False)["Churn"].apply(leave_rate).reset_index(name="Leaving Rate")
    fig = px.bar(tb, x="Band", y="Leaving Rate", text="Leaving Rate", color="Leaving Rate",
                 color_continuous_scale=["#38bdf8", "#818cf8", "#fb4d64"])
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_coloraxes(showscale=False)
    fig.update_layout(xaxis_title="Tenure band (months)", yaxis_title="Leaving rate (%)")
    with n2:
        show(style(fig, 380, "Leaving rate by tenure band"), "an_tenure_rate")
    n3, n4 = st.columns(2)
    fig = px.box(outcome, x="Outcome", y="MonthlyCharges", color="Outcome",
                 color_discrete_map={"Stayed": C["blue"], "Left": C["red"]})
    with n3:
        show(style(fig, 380, "Monthly charges by outcome"), "an_box")
    fig = px.histogram(fdf, x="MonthlyCharges", color="RiskLevel", nbins=30, category_orders={"RiskLevel": engine.RISK_LEVELS},
                       color_discrete_map=RISK_COLORS)
    fig.update_layout(xaxis_title="Monthly charges ($)", yaxis_title="Customers")
    with n4:
        show(style(fig, 380, "Monthly charges by risk level"), "an_charges_risk")

    section("🧩 Customer segments", "K-Means groups customers by tenure and monthly charges")
    seg = (fdf.groupby("CustomerSegment").agg(
        Customers=("customerID", "count"), AvgTenure=("tenure", "mean"), AvgMonthly=("MonthlyCharges", "mean"),
        AvgTotal=("TotalCharges", "mean"), LeavingRate=("Churn", leave_rate)).round(1).reset_index())
    st.dataframe(seg.rename(columns={"CustomerSegment": "Segment", "AvgTenure": "Avg tenure", "AvgMonthly": "Avg monthly $",
                                     "AvgTotal": "Avg total $", "LeavingRate": "Leaving rate %"}),
                 hide_index=True, **W)
    sg1, sg2 = st.columns(2)
    fig = px.bar(seg.sort_values("LeavingRate"), x="LeavingRate", y="CustomerSegment", orientation="h", text="LeavingRate",
                 color="CustomerSegment", color_discrete_map=SEG_COLORS)
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
    fig.update_layout(showlegend=False, xaxis_title="Leaving rate (%)", yaxis_title="")
    pad_axis(fig, seg["LeavingRate"])
    with sg1:
        show(style(fig, 360, "Leaving rate by segment"), "an_seg_rate")
    shm = fdf.pivot_table(index="CustomerSegment", columns="Contract", values="Churn", observed=False, aggfunc=leave_rate)
    fig = px.imshow(shm, text_auto=".0f", aspect="auto", color_continuous_scale=["#0c2238", "#818cf8", "#fb7185"])
    fig.update_coloraxes(showscale=False)
    fig.update_layout(xaxis_title="", yaxis_title="")
    with sg2:
        show(style(fig, 360, "Leaving rate (%) by segment and contract"), "an_seg_heat")

    section("🚦 Risk levels and retention priority")
    rk1, rk2 = st.columns(2)
    rc = (pd.crosstab(fdf.Contract, fdf.RiskLevel, normalize="index") * 100).reindex(columns=engine.RISK_LEVELS).reset_index()
    rc = rc.melt(id_vars="Contract", var_name="Risk level", value_name="Share")
    fig = px.bar(rc, x="Contract", y="Share", color="Risk level", color_discrete_map=RISK_COLORS, text_auto=".0f",
                 category_orders={"Risk level": engine.RISK_LEVELS})
    fig.update_layout(yaxis_title="% of customers", xaxis_title="")
    with rk1:
        show(style(fig, 380, "Risk levels by contract"), "an_risk_contract")
    pp = fdf.groupby(["CustomerSegment", "RetentionPriority"]).size().reset_index(name="Customers")
    fig = px.bar(pp, x="CustomerSegment", y="Customers", color="RetentionPriority", color_discrete_map=PRIORITY_COLORS,
                 category_orders={"RetentionPriority": engine.PRIORITY_LEVELS})
    fig.update_layout(xaxis_title="", yaxis_title="Customers")
    with rk2:
        show(style(fig, 380, "Retention priority by segment"), "an_prio_seg")


# =============================================================================
# 12. TAB: MODEL PERFORMANCE
# =============================================================================
with tabs[6]:
    section("📈 Model performance", "How good are the predictions, and how do the three models compare?")
    st.markdown(f'<div class="card">🏆 Best model by <b>ROC-AUC</b>: <b>{bundle["best_model"]}</b>. '
                f'<b>{engine.MAIN_MODEL}</b> stays the main model because its prediction can be explained feature by feature, '
                f'which Random Forest and Gradient Boosting cannot do as simply. All three models used the <b>same</b> '
                f'{bundle["n_train"]:,}/{bundle["n_test"]:,} train/test split.</div>', unsafe_allow_html=True)

    st.markdown(f"**{engine.MAIN_MODEL} on the unseen test set**")
    q = st.columns(5)
    for col, metric in zip(q, ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]):
        value = main_metrics[metric]
        col.metric(metric, f"{value:.3f}" if metric == "ROC-AUC" else f"{value * 100:.1f}%")
    st.caption("Accuracy alone can mislead when most customers stay. Precision, Recall and F1 show how well the model finds the customers who really leave.")

    section("🆚 Model comparison")
    best = bundle["best_model"]
    st.dataframe(cmp_df.round(4).reset_index().assign(Model=lambda d: d.Model.map(lambda m: f"🏆 {m}" if m == best else m)),
                 hide_index=True, **W)
    long = cmp_df.reset_index().melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Metric", y="Score", color="Model", barmode="group", text_auto=".2f",
                 color_discrete_sequence=[C["blue"], C["violet"], C["amber"]])
    fig.update_layout(yaxis_range=[0, 1.05])
    mc1, mc2 = st.columns(2)
    with mc1:
        show(style(fig, 400, "Metrics by model"), "md_compare")
    roc = go.Figure()
    for name, colour in zip(bundle["probas"], [C["blue"], C["violet"], C["amber"]]):
        fpr, tpr, _ = roc_curve(bundle["y_test"], bundle["probas"][name])
        roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name} (AUC {cmp_df.loc[name, 'ROC-AUC']:.3f})",
                                 line=dict(color=colour, width=3)))
    roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random guess", line=dict(color=C["muted"], dash="dash")))
    roc.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
    with mc2:
        show(style(roc, 400, "ROC curves"), "md_roc")

    section("🧮 Confusion matrix", "Change the model or the decision threshold and see what happens")
    cm1, cm2 = st.columns([1, 2])
    chosen_model = cm1.selectbox("Model", list(bundle["probas"]), key="md_model")
    threshold = cm1.slider("Decision threshold", 0.10, 0.90, engine.DECISION_THRESHOLD, 0.05, key="md_thr",
                           help="A customer is predicted to leave when probability is at or above this value.")
    live = engine.compute_metrics(bundle["y_test"], bundle["probas"][chosen_model], threshold)
    cm1.markdown(f"Precision **{live['Precision'] * 100:.1f}%**  \nRecall **{live['Recall'] * 100:.1f}%**  \n"
                 f"F1 **{live['F1 Score']:.3f}**  \nAccuracy **{live['Accuracy'] * 100:.1f}%**")
    cm = engine.confusion(bundle["y_test"], bundle["probas"][chosen_model], threshold)
    fig = px.imshow(cm, text_auto=True, x=["Predicted stayed", "Predicted left"], y=["Actually stayed", "Actually left"],
                    color_continuous_scale=["#0c1c2f", "#818cf8"])
    fig.update_coloraxes(showscale=False)
    fig.update_traces(textfont=dict(size=24, color="#ffffff"))
    with cm2:
        show(style(fig, 360, f"Confusion matrix · {chosen_model} · threshold {threshold:.2f}"), "md_cm")

    section("🏷️ Strongest drivers in the explainable model", "Logistic Regression coefficients")
    coef = engine.get_global_coefficients(bundle)
    coef = pd.concat([coef.nlargest(10, "Coefficient"), coef.nsmallest(10, "Coefficient")]).sort_values("Coefficient")
    fig = px.bar(coef, x="Coefficient", y="Label", orientation="h", color="Coefficient",
                 color_continuous_scale=[C["green"], "#334155", C["red"]], color_continuous_midpoint=0)
    fig.update_coloraxes(showscale=False)
    fig.update_layout(yaxis_title="")
    show(style(fig, 560, "Red increases leaving risk, green reduces it"), "md_coef")

    section("📖 The metrics in simple words")
    tn, fp, fn, tp = engine.confusion(bundle["y_test"], bundle["probas"][engine.MAIN_MODEL]).ravel()
    words = [("Accuracy", f"Out of every 100 customers, the model gets about {main_metrics['Accuracy'] * 100:.0f} right. "
                          "It can look good even for a weak model, because most customers stay."),
             ("Precision", f"When the model says a customer will leave, it is right about {main_metrics['Precision'] * 100:.0f}% of the time. "
                           "Low precision means wasted retention offers."),
             ("Recall", f"Of all customers who really left, the model catches about {main_metrics['Recall'] * 100:.0f}%. "
                        "Low recall means we miss customers we could have saved."),
             ("F1 score", "One number that balances precision and recall. It is more honest than accuracy for imbalanced data."),
             ("ROC-AUC", f"The chance ({main_metrics['ROC-AUC'] * 100:.0f}%) that a customer who left gets a higher risk score than one who stayed. "
                         "0.5 is a coin flip, 1.0 is perfect."),
             ("Confusion matrix", f"Test results: {tp} leaving customers caught, {fn} missed, {fp} false alarms, {tn} correctly left alone.")]
    st.markdown('<div class="grid" style="--n:3">' + "".join(
        f'<div class="insight lift"><div class="t">{title}</div>{text}</div>' for title, text in words) + '</div>',
        unsafe_allow_html=True)

    section("🛡️ How the pipeline avoids mistakes")
    st.markdown(f'<div class="note">• The scaler learns only from the <b>{bundle["n_train"]:,} training</b> customers, so test data never leaks into training.<br>'
                f'• The same encoding function builds training data, dashboard predictions, what-if scenarios and explanations.<br>'
                f'• Rows removed during cleaning: <b>{bundle["rows_removed"]}</b> (blank TotalCharges).<br>'
                f'• Segmentation quality (silhouette): <b>{bundle["segmenter"]["silhouette"]:.2f}</b>.<br>'
                f'• Predictions are probabilities, not certainties, and the model finds patterns, not causes.</div>', unsafe_allow_html=True)


# =============================================================================
# 13. TAB: ACTION CENTER (ROI planner, batch scoring, report)
# =============================================================================
with tabs[7]:
    section("💼 Retention ROI planner", "Estimate whether a campaign for high-risk customers pays off")
    s1, s2, s3 = st.columns(3)
    cost = s1.slider("Offer cost per customer ($)", 0, 300, 60, 5)
    succ = s2.slider("Offer success rate (%)", 5, 80, 30, 5)
    months = s3.slider("Months of revenue kept if saved", 3, 24, 12)
    n = len(high_df)
    avg_m = high_df.MonthlyCharges.mean() if n else 0
    spend, saved = n * cost, n * succ / 100 * avg_m * months
    net = saved - spend
    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Customers targeted", f"{n:,}")
    o2.metric("Campaign cost", f"${spend:,.0f}")
    o3.metric("Expected revenue saved", f"${saved:,.0f}")
    o4.metric("Net gain", f"${net:,.0f}", f"{(net / spend * 100) if spend else 0:.0f}% ROI")
    fig = go.Figure(go.Bar(x=["Campaign cost", "Revenue saved", "Net gain"], y=[spend, saved, net],
                           marker_color=[C["red"], C["blue"], C["green"] if net >= 0 else C["red"]],
                           text=[f"${v:,.0f}" for v in (spend, saved, net)], textposition="outside"))
    show(style(fig, 340, "Campaign economics"), "ac_roi")
    st.caption("Based on the high-risk customers in the current view. Cost and success rate are your own assumptions.")

    section("📥 Customer risk report", "Download the scored customers with risk, priority, segment, signals and actions")
    rep = engine.build_risk_report(fdf)
    r1c, r2c, r3c = st.columns(3)
    r1c.metric("Customers in report", f"{len(rep):,}")
    r2c.metric("High risk", f"{int((rep.RiskLevel == 'High Risk').sum()):,}")
    r3c.metric("Urgent priority", f"{int((rep.RetentionPriority == 'Urgent').sum()):,}")
    st.dataframe(rep.head(15), hide_index=True, **W)
    st.download_button("⬇️ Download full customer risk report (CSV)", rep.to_csv(index=False),
                       "customer_risk_report.csv", "text/csv", key="ac_report")
    st.caption("For a single-customer PDF report, open the Customer 360 tab.")

    section("📤 Batch scoring", "Upload a customer CSV to score everyone at once")
    template = bundle["df"][["customerID"] + engine.RAW_FEATURES].head(5)
    st.download_button("⬇️ Download CSV template", template.to_csv(index=False), "customer_template.csv", "text/csv", key="ac_tpl")
    upload = st.file_uploader("Upload customer CSV", type="csv")
    if upload:
        try:
            raw = pd.read_csv(upload)
        except Exception as err:
            st.error(f"Could not read this file as a CSV: {err}")
            raw = None
        if raw is not None:
            missing = [c for c in engine.RAW_FEATURES if c not in raw.columns]
            if missing:
                st.error("Missing columns: " + ", ".join(missing) + ". Use the template above.")
            else:
                if "customerID" not in raw.columns:
                    raw.insert(0, "customerID", [f"ROW-{i + 1}" for i in range(len(raw))])
                out = engine.score_customers(raw, bundle, med_t, high_t)
                if out.empty:
                    st.warning("No complete rows were found after cleaning. Check for blank cells.")
                else:
                    out["LeavingProbability"] = (out["LeavingProbability"] * 100).round(1)
                    b1, b2, b3 = st.columns(3)
                    b1.metric("Customers scored", f"{len(out):,}")
                    b2.metric("High risk", f"{int((out.RiskLevel == 'High Risk').sum()):,}")
                    b3.metric("Average risk", f"{out.LeavingProbability.mean():.1f}%")
                    out = out.sort_values("LeavingProbability", ascending=False)
                    st.dataframe(out, hide_index=True, **W)
                    st.download_button("⬇️ Download scored file", out.to_csv(index=False), "scored_customers.csv",
                                       "text/csv", key="ac_scored")

st.markdown('<div class="footer">🤖 AI-Driven Customer Intelligence Platform • Python + Scikit-learn + Streamlit + Plotly<br>'
            'Predictions are model estimates, not guarantees. Business signals are rule-based, not causal explanations.</div>',
            unsafe_allow_html=True)








