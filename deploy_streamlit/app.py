import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import streamlit.components.v1 as components

from layar import frame
from layar.config import EXAMPLES, NAV
from layar.searcher import load

st.set_page_config(page_title="Layar Film", layout="wide", initial_sidebar_state="collapsed")

CSS = """
<style>
#MainMenu, header, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none !important; }
.stApp { background: #efe9dc; }
.block-container { padding: 1.1rem 2rem 1rem; max-width: 1500px; }
html, body, [class*="st-"], button, input, select { font-family: "Helvetica Neue", Arial, sans-serif; }
.brand { font-family: Impact, Haettenschweiler, "Arial Narrow Bold", sans-serif; font-size: 2.1rem; letter-spacing: 0.04em; text-transform: uppercase; color: #151210; line-height: 1; margin: 0; }
.brand b { color: #e4412b; font-weight: 400; }
.brand small { display: block; font-family: "Helvetica Neue", Arial, sans-serif; font-size: 0.68rem; letter-spacing: 0.16em; color: #6b6558; margin-top: 4px; }
.hero { text-align: center; padding: 0.9rem 0 0.2rem; }
.hero .title { font-family: Impact, Haettenschweiler, "Arial Narrow Bold", sans-serif; font-weight: 400; font-size: clamp(2.2rem, 5vw, 4rem); line-height: 1.02; text-transform: uppercase; letter-spacing: 0.02em; color: #151210; margin: 0; padding: 0; }
.hero .title em { font-style: normal; background: #e4412b; color: #efe9dc; padding: 0 0.18em; }
.hero p { color: #4a4438; max-width: 640px; margin: 0.7rem auto 0; font-size: 1rem; }
div[data-testid="stRadio"] > div[role="radiogroup"] { gap: 0; justify-content: flex-end; flex-wrap: nowrap; }
label[data-testid="stRadioOption"] { background: transparent; border: 2px solid #151210; margin: 0 0 0 -2px; padding: 0.45rem 1rem; cursor: pointer; }
label[data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) { display: none !important; }
label[data-testid="stRadioOption"] p { font-size: 0.78rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; color: #151210; }
label[data-testid="stRadioOption"]:has(input:checked) { background: #151210; }
label[data-testid="stRadioOption"]:has(input:checked) p { color: #efe9dc; }
div[data-testid="stVerticalBlock"] { gap: 0.55rem; }
div[data-testid="stForm"] { border: 0; padding: 0; background: transparent; }
div[data-testid="stForm"] input { background: #f6efdd; color: #151210; border: 3px solid #151210; border-radius: 0; font-size: 1.1rem; padding: 0.8rem 1rem; }
div[data-testid="stForm"] input:focus { box-shadow: 6px 6px 0 #e4412b; border-color: #151210; }
div[data-testid="stForm"] [data-testid="stTextInputRootElement"] { border-radius: 0 !important; height: 3rem; background: #f6efdd !important; border: 3px solid #151210 !important; box-shadow: none !important; }
div[data-testid="stForm"] [data-testid="stTextInputRootElement"] > div { background: transparent !important; border: 0 !important; border-radius: 0 !important; }
div[data-testid="stForm"] input { background: #f6efdd; color: #151210; border: 3px solid #151210; border-radius: 0; font-size: 1.1rem; padding: 0.8rem 1rem; }
div[data-testid="stForm"] input:focus { box-shadow: 6px 6px 0 #e4412b; border-color: #151210; }
div[data-testid="stForm"] [data-baseweb="input"], div[data-testid="stForm"] [data-baseweb="base-input"] { border-radius: 0; background: transparent; border: 0; }
div[data-testid="stFormSubmitButton"] button { width: 100%; padding-left: 0; padding-right: 0; background: #e4412b; color: #efe9dc; border: 3px solid #151210; border-radius: 0; font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase; padding: 0.78rem 0; white-space: nowrap; box-shadow: 4px 4px 0 #151210; }
div[data-testid="stFormSubmitButton"] button:hover { background: #151210; color: #efe9dc; border-color: #151210; }
.stButton > button { width: 100%;  background: #f6efdd; color: #151210; border: 2px solid #151210; border-radius: 0; font-size: 0.86rem; font-weight: 600; text-align: left; justify-content: flex-start; padding: 0.35rem 0.8rem; }
.stButton > button:hover { background: #151210; color: #efe9dc; border-color: #151210; }
div[data-testid="stSelectbox"] > div > div { background: #f6efdd; border: 2px solid #151210; border-radius: 0; }
label p { font-size: 0.74rem !important; font-weight: 700 !important; letter-spacing: 0.1em; text-transform: uppercase; color: #4a4438 !important; }
iframe { border: 3px solid #151210 !important; background: #151210; }
.state { font-size: 0.82rem; color: #4a4438; margin: 0.4rem 0 0.2rem; }
.warn { background: #f6efdd; border: 2px solid #151210; border-left: 8px solid #f0b429; padding: 0.6rem 0.9rem; font-size: 0.86rem; color: #151210; margin: 0.6rem 0; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Menyiapkan indeks pencarian...")
def get_searcher():
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            token = st.secrets.get("HF_TOKEN")
        except Exception:
            token = None
    return load(token)


@st.cache_data(show_spinner=False, max_entries=200)
def run_search(query, k):
    return get_searcher().search(query, k)


def info(searcher):
    from src.semantic import MODEL_NAME, RRF_K

    return {"model": MODEL_NAME, "rrf_k": RRF_K, "docs": searcher.n_docs, "chunks": int(len(searcher.chunks))}


def set_query(text, gt=None):
    st.session_state.query = text
    st.session_state.gt_id = gt
    st.session_state.nav = NAV[0]


def go(mode, searcher, result=None, gt=None, gt_id=None, height=800, scrolling=False):
    data = {"docs": searcher.meta, "info": info(searcher), "result": result, "evalRows": searcher.eval_rows(),
            "gt": gt, "gtQuery": gt_id, "hero": mode == "wall" and result is None}
    html = frame.build(mode, data)
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        components.html(html, height=height, scrolling=scrolling)


st.session_state.setdefault("nav", NAV[0])
st.session_state.setdefault("query", "")
st.session_state.setdefault("gt_id", None)

searcher = get_searcher()

HEADER_CSS = """
<style>
div[data-testid="stForm"] div[data-testid="stElementContainer"], div[data-testid="stForm"] div[data-testid="stColumn"] > div, div[data-testid="stFormSubmitButton"], div[data-testid="stFormSubmitButton"] button { width: 100% !important; }
div[data-testid="stForm"] div[data-testid="stColumn"]:last-child { flex: 0 0 96px !important; width: 96px !important; min-width: 96px !important; }
div[data-testid="stForm"] div[data-testid="stColumn"]:first-child { flex: 1 1 auto !important; width: auto !important; }
div[data-testid="stForm"] div[data-testid="stHorizontalBlock"] { align-items: stretch; gap: 0.5rem; }
div[data-testid="stForm"] [data-baseweb="input"], div[data-testid="stForm"] [data-baseweb="base-input"] { border-radius: 0 !important; height: 3rem; }
div[data-testid="stForm"] [data-baseweb="input"] { background: #f6efdd !important; border: 3px solid #151210 !important; box-shadow: none !important; }
div[data-testid="stForm"] [data-baseweb="base-input"] { border: 0 !important; background: transparent !important; }
div[data-testid="stForm"] input { border: 0 !important; border-radius: 0 !important; box-shadow: none !important; height: 100%; padding: 0 0.9rem !important; font-size: 1rem; background: transparent !important; }
div[data-testid="stForm"] [data-testid="stTextInputRootElement"]:focus-within { box-shadow: 4px 4px 0 #e4412b !important; }
div[data-testid="stFormSubmitButton"] button { height: 3rem !important; min-height: 3rem; border: 3px solid #151210 !important; border-radius: 0 !important; box-shadow: none !important; padding: 0 !important; background: #e4412b; color: #efe9dc; font-weight: 800; letter-spacing: 0.1em; }
div[data-testid="stFormSubmitButton"] button:hover { background: #151210; color: #efe9dc; }
div[data-testid="stForm"] div[data-testid="stTextInput"] > div { margin: 0; }
div[data-testid="stSelectbox"] > div > div { border: 3px solid #151210 !important; border-radius: 0 !important; min-height: 3rem; background: #f6efdd !important; }
.st-key-hdr { position: fixed; top: 0; left: 0; right: 0; z-index: 50; background: #efe9dc; border-bottom: 1px solid rgba(21, 18, 16, 0.22); padding: 0.5rem 1.8rem 0; }
.st-key-hdr, .st-key-hdr * { pointer-events: auto !important; }
.st-key-hdr div[data-testid="stHorizontalBlock"] { align-items: center; }
.hbrand { display: flex; align-items: center; transform: translateY(-8px); gap: 12px; margin: 0 !important; padding: 0; font-family: Impact, Haettenschweiler, "Arial Narrow Bold", sans-serif; font-size: 2.1rem !important; line-height: 1 !important; letter-spacing: 0.02em; text-transform: uppercase; color: #151210; }
.hbrand .dot { position: relative; flex: none; width: 36px; height: 28px; }
.hbrand .dot::before { content: ""; position: absolute; left: 14px; top: 6px; width: 22px; height: 22px; border-radius: 50%; background: #151210; }
.hbrand .dot::after { content: ""; position: absolute; left: 0; top: 0; width: 28px; height: 28px; border-radius: 50%; background: #e4412b; }
.hbrand span.name { font-weight: 400; }
.stButton > button p { color: inherit !important; }
.st-key-hdr .stButton > button:hover { box-shadow: inset 0 -4px 0 rgba(228, 65, 43, 0.45) !important; background: transparent !important; }
.hbrand small { font-family: "Helvetica Neue", Arial, sans-serif; font-size: 0.78rem !important; font-weight: 700; letter-spacing: 0.14em; color: #6b6558; margin-left: 12px; text-transform: none; }
.st-key-hdr .stButton > button { height: 3.2rem; width: 100%; justify-content: center; background: transparent !important; border: 0 !important; border-radius: 0 !important; box-shadow: none; font-size: 0.86rem; font-weight: 800; letter-spacing: 0.12em; text-transform: uppercase; padding: 0 0.4rem; color: #151210; }
.st-key-hdr, .st-key-hdr > div, .st-key-hdr div[data-testid="stHorizontalBlock"] { width: 100%; max-width: none; }
.st-key-hdr div[data-testid="stHorizontalBlock"] { gap: 0; flex-wrap: nowrap; }
.st-key-hdr div[data-testid="stColumn"] { flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; }
.st-key-hdr div[data-testid="stColumn"]:nth-child(1) { flex: 1 1 auto !important; }
.st-key-hdr div[data-testid="stColumn"]:nth-child(2) { width: 150px !important; }
.st-key-hdr div[data-testid="stColumn"]:nth-child(3) { width: 230px !important; }
.st-key-hdr div[data-testid="stColumn"]:nth-child(4) { width: 150px !important; }
.st-key-hdr div[data-testid="stColumn"]:nth-child(5) { width: 160px !important; }
.st-key-hdr div[data-testid="stElementContainer"]:has(.stButton), .st-key-hdr .stButton { width: 100% !important; }
.st-key-hdr .stButton > button p { font-size: 0.86rem !important; font-weight: 800 !important; letter-spacing: 0.12em !important; display: block; white-space: nowrap; margin: 0 !important; line-height: 1 !important; }
.st-key-hdr .stButton [data-testid="stMarkdownContainer"] { line-height: 1 !important; }
.st-key-hdr .stButton > button, .st-key-hdr .stButton > button > div { display: flex; align-items: center; justify-content: center; }
.st-key-hdr div[data-testid="stColumn"] .stButton > button { margin: 0; }
.block-container { padding-top: 5.6rem; }
</style>
"""

BG_CSS = """
<style>
div[data-testid="stElementContainer"]:has(> iframe[data-testid="stIFrame"]) { position: static; height: 0 !important; min-height: 0; margin: 0; }
iframe[data-testid="stIFrame"] { position: fixed !important; inset: 0; width: 100vw !important; height: 100vh !important; z-index: -1; border: 0 !important; pointer-events: auto !important; }
html, body { background: #efe9dc; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stMainBlockContainer"] { background: transparent !important; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], .block-container, div[data-testid="stVerticalBlock"], div[data-testid="stHorizontalBlock"], div[data-testid="stElementContainer"], div[data-testid="stLayoutWrapper"] { pointer-events: none; }
div[data-testid="stForm"], div[data-testid="stTextInput"], div[data-testid="stFormSubmitButton"], div[data-testid="stSelectbox"], .stButton, .warn, .hero { pointer-events: auto; }
.stButton > button { background: #efe9dc; }
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] { overscroll-behavior: none; }
@media (min-height: 521px) { [data-testid="stMain"] { overflow-y: hidden !important; } }
"""

HERO_CSS = BG_CSS + """
[data-testid="stMainBlockContainer"].block-container { max-width: 660px !important; width: 100%; margin: min(8vh, 80px) auto 0 !important; padding: 5.6rem 1rem 0 !important; }
@media (max-height: 720px) {
  [data-testid="stMainBlockContainer"].block-container { margin-top: 0.4rem !important; padding-top: 4.4rem !important; }
  .stButton > button { height: 3rem; }
  .hero .title { gap: 8px; }
}
div[data-testid="stElementContainer"]:has(.hero), div[data-testid="stElementContainer"]:has(.stButton), div[data-testid="stElementContainer"]:has(.stButton) .stButton { width: 100% !important; }
.stButton > button { height: 3.5rem; width: 100%; justify-content: center; text-align: center; padding: 0.4rem 0.8rem; }
.stButton > button p { font-size: 0.9rem !important; line-height: 1.35 !important; margin: 0 !important; }
.stButton > button p { white-space: normal; line-height: 1.15; }
div[data-testid="stHorizontalBlock"] { gap: 0.6rem; }
.hero { padding: min(2vh, 20px) 0 1.4rem; text-align: center; }
.hero .kick { display: inline-block; margin-bottom: 14px; padding: 3px 14px; background: #f0b429; color: #151210; border: 2px solid #151210; font-size: 0.68rem; font-weight: 800; letter-spacing: 0.22em; text-transform: uppercase; }
.hero .title, .hero .title * { font-family: Impact, Haettenschweiler, "Arial Narrow Bold", sans-serif !important; font-weight: 400 !important; text-transform: uppercase; letter-spacing: 0.03em; }
.hero .title { display: flex; flex-direction: column; align-items: center; gap: 12px; font-size: clamp(2.2rem, min(5.4vw, 9vh), 4rem); line-height: 1; margin: 0; padding: 0; white-space: nowrap; }
.hero .title b { position: relative; background: #151210; color: #efe9dc; padding: 0.3em 0.4em; }
.hero .title b::before, .hero .title b::after { content: ""; position: absolute; left: 6px; right: 6px; height: 6px; background: repeating-linear-gradient(90deg, #efe9dc 0 9px, transparent 9px 18px); }
.hero .title b::before { top: 5px; }
.hero .title b::after { bottom: 5px; }
.hero .title em { display: inline-block; font-style: normal; background: #e4412b; color: #f6efdd; padding: 0.06em 0.4em 0.1em; transform: rotate(-2deg); box-shadow: 6px 6px 0 #151210; border: 3px solid #151210; }
</style>
"""

PAGE_CSS = BG_CSS + """
[data-testid="stMainBlockContainer"].block-container { padding-top: 4.4rem !important; }
</style>
"""

RESULT_CSS = BG_CSS + """
.block-container { max-width: 100%; }
.warn { max-width: 720px; }
.stButton > button { height: 2.6rem; font-size: 0.74rem; padding: 0.2rem 0.5rem; }
</style>
"""


def pick_nav(index):
    leaving_results = index == 0 and st.session_state.nav == NAV[0]
    st.session_state.nav = NAV[index]
    if leaving_results:
        st.session_state.query = ""
        st.session_state.gt_id = None


def header():
    active = NAV.index(st.session_state.nav)
    st.markdown(f"<style>.st-key-nav{active} button {{ box-shadow: inset 0 -4px 0 #e4412b !important; }}</style>", unsafe_allow_html=True)
    with st.container(key="hdr"):
        cols = st.columns([4.2, 1.2, 2, 1.2, 1.4])
        with cols[0]:
            st.markdown('<div class="hbrand"><span class="dot"></span><span class="name">Layar Film</span></div>', unsafe_allow_html=True)
        for i, label in enumerate(NAV):
            cols[i + 1].button(label, key=f"nav{i}", on_click=pick_nav, args=(i,))


def search_form(ratio=(5, 1)):
    with st.form("cari", border=False, clear_on_submit=False):
        c1, c2 = st.columns(list(ratio))
        text = c1.text_input("Query", value=st.session_state.query, placeholder="contoh: film tentang bertahan hidup setelah wabah", label_visibility="collapsed")
        sent = c2.form_submit_button("Cari")
    if sent:
        st.session_state.query = text
        st.session_state.gt_id = None
        st.rerun()


def test_picker(tests, labels):
    chosen = st.selectbox("Query uji evaluasi", [None] + [t["id"] for t in tests],
                          format_func=lambda v: "Query uji evaluasi: pilih salah satu" if v is None else labels[v], key="pick", label_visibility="collapsed")
    if chosen and chosen != st.session_state.gt_id:
        match = next(t for t in tests if t["id"] == chosen)
        set_query(match["query"], chosen)
        st.rerun()


st.markdown(HEADER_CSS, unsafe_allow_html=True)
header()
nav_now = st.session_state.nav
query = st.session_state.query.strip()
tests = searcher.test_queries()
labels = {t["id"]: f"{t['id']} ({t['set']}): {t['query']}" for t in tests}

if nav_now == NAV[0] and not query:
    st.markdown(HERO_CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><span class="kick">Mesin pencari film &middot; 300 artikel</span><div class="title"><b>Cari film lewat</b><em>ceritanya</em></div></div>', unsafe_allow_html=True)
    search_form()
    cols = st.columns(3)
    for i, example in enumerate(EXAMPLES):
        cols[i % 3].button(example, key=f"ex{i}", on_click=set_query, args=(example,))
    go("wall", searcher, None, None, None, height=2)
elif nav_now == NAV[0]:
    st.markdown(RESULT_CSS, unsafe_allow_html=True)
    row = st.columns([5, 3, 2])
    with row[0]:
        search_form((4, 1))
    with row[1]:
        test_picker(tests, labels)
    result = run_search(query, 10)
    gt = None
    if st.session_state.gt_id:
        gt = next(t["relevant"] for t in tests if t["id"] == st.session_state.gt_id)
    if result["note"]:
        st.markdown(f'<div class="warn">{result["note"]}</div>', unsafe_allow_html=True)
    go("wall", searcher, result, gt, st.session_state.gt_id, height=2)
elif nav_now == NAV[1]:
    st.markdown(PAGE_CSS, unsafe_allow_html=True)
    go("compare", searcher, run_search(query, 10) if query else None, height=2)
elif nav_now == NAV[2]:
    st.markdown(PAGE_CSS, unsafe_allow_html=True)
    go("eval", searcher, height=2)
else:
    st.markdown(PAGE_CSS, unsafe_allow_html=True)
    go("how", searcher, height=2)
