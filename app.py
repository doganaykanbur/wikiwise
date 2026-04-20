"""
WikiTool RAG — Streamlit UI
Run: streamlit run app.py
"""

import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.scraper import scrape_any_wiki
from src.chunker import create_chunks
from src.vector_store import VectorStore
from src.keyword_retriever import KeywordRetriever
from src.hybrid_retriever import HybridRetriever
from src.answer_generator import AnswerGenerator
from src.agentic_rag import agentic_answer
from src.query_rewriter import QueryRewriter


# ─── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="WikiTool",
    page_icon="📚",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─── CSS ──────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    [data-testid="collapsedControl"] { display: none; }

    .main { background: linear-gradient(160deg, #0d0b1e 0%, #1b1440 40%, #1a1333 100%); }

    /* ── Header ──────────────────────────────── */
    .hdr { text-align: center; margin-bottom: 1.6rem; }
    .hdr-title {
        font-size: 2.3rem; font-weight: 800;
        background: linear-gradient(135deg, #7c8cf8, #a96bdb);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hdr-badge {
        display: inline-block;
        background: rgba(124,140,248,.12); color: #8b9cf7;
        font-size: .68rem; font-weight: 700;
        padding: .18rem .65rem; border-radius: 10px;
        border: 1px solid rgba(124,140,248,.22);
        margin-left: .5rem; vertical-align: middle;
    }
    .hdr-sub { color: #5e6284; font-size: .92rem; margin-top: .25rem; }

    /* ── Top bar (status + actions) ──────────── */
    .top-bar {
        display: flex; align-items: center; justify-content: space-between;
        margin-bottom: .8rem; padding: 0 .1rem;
    }
    .status-dot {
        display: inline-block; width: 7px; height: 7px; border-radius: 50%;
        background: #48bb78; box-shadow: 0 0 6px #48bb78; margin-right: .45rem;
        animation: pulse 2s infinite;
    }
    @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.35} }
    .status-txt { color: #5e6284; font-size: .8rem; }
    .top-actions { display: flex; gap: .6rem; align-items: center; }
    .top-actions a {
        color: #6670a8!important; font-size: .78rem; text-decoration: none;
        cursor: pointer; transition: color .2s;
    }
    .top-actions a:hover { color: #9ba3e0!important; text-decoration: underline; }

    /* ── Chat bubbles ────────────────────────── */
    .q-row { margin-bottom: .3rem; }
    .q-label { color: #8b9cf7; font-weight: 700; font-size: .92rem; }
    .a-card {
        background: linear-gradient(135deg, #15132d, #1a1838);
        padding: 1.2rem 1.4rem; border-radius: 14px;
        border: 1px solid rgba(124,140,248,.15);
        color: #cccce0; font-size: .95rem; line-height: 1.8;
        max-width: 720px;
        box-shadow: 0 4px 18px rgba(0,0,0,.22);
        margin-bottom: .5rem;
    }
    .a-card strong, .a-card b { color: #b8bfff; }

    /* ── Source chips ─────────────────────────── */
    .chips { margin-bottom: 1.2rem; }
    .chip {
        display: inline-block;
        background: rgba(124,140,248,.07); color: #7880b8;
        font-size: .74rem; padding: .22rem .7rem; border-radius: 14px;
        border: 1px solid rgba(124,140,248,.14);
        margin: .2rem .2rem .2rem 0; transition: background .2s;
    }
    .chip:hover { background: rgba(124,140,248,.16); }
    .chip a { color: inherit!important; text-decoration: none; }

    /* ── Buttons ──────────────────────────────── */
    .stButton>button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: #fff; font-weight: 700; padding: .6rem 1.2rem;
        border-radius: 12px; border: none; font-size: .92rem;
        transition: all .25s;
        box-shadow: 0 3px 12px rgba(102,126,234,.35);
    }
    .stButton>button:hover {
        transform: translateY(-1px);
        box-shadow: 0 5px 20px rgba(102,126,234,.5);
    }

    /* ── Inputs ───────────────────────────────── */
    .stTextInput>div>div>input {
        background: rgba(255,255,255,.06)!important;
        border: 2px solid rgba(124,140,248,.22)!important;
        border-radius: 12px; color: #ddddf0!important; font-size: .95rem;
    }
    .stTextInput>div>div>input::placeholder { color: rgba(160,160,200,.45)!important; }
    .stTextInput>div>div>input:focus {
        border-color: #7c8cf8!important;
        box-shadow: 0 0 10px rgba(124,140,248,.2)!important;
    }

    /* ── Skeleton ─────────────────────────────── */
    .skel-box {
        background: linear-gradient(135deg,#15132d,#1a1838);
        padding: 1.2rem 1.4rem; border-radius: 14px;
        border: 1px solid rgba(124,140,248,.1);
        max-width: 720px; margin-bottom: .5rem;
    }
    .skel {
        height: 13px; border-radius: 6px;
        background: linear-gradient(90deg,rgba(124,140,248,.06) 25%,rgba(124,140,248,.16) 50%,rgba(124,140,248,.06) 75%);
        background-size: 200% 100%; animation: shim 1.4s infinite; margin-bottom: .65rem;
    }
    .skel:last-child { width: 55%; }
    @keyframes shim { 0%{background-position:200% 0} 100%{background-position:-200% 0} }

    /* ── Alerts ───────────────────────────────── */
    .stAlert {
        background: rgba(124,140,248,.06)!important;
        border-left: 3px solid #7c8cf8!important;
        border-radius: 10px; color: #b8b8d2!important;
    }

    .footer { text-align: center; color: #2e3050; font-size: .72rem; padding: 2rem 0 .8rem; }
</style>
""", unsafe_allow_html=True)


# ─── Config defaults ─────────────────────────────────────────────────────────

ALPHA, BETA, TOP_K = 0.5, 0.5, 15


# ─── Init helpers ─────────────────────────────────────────────────────────────

def _init_url(url):
    st.info("📥 Wiki okunuyor...")
    data = scrape_any_wiki(url)
    chunks = data['chunks'] if data.get('chunks') else create_chunks(data, url)
    st.info("🔍 İndeks oluşturuluyor...")
    vs = VectorStore(); vs.add_chunks(chunks)
    kw = KeywordRetriever(); kw.build_index(chunks)
    h = HybridRetriever(vector_store=vs, keyword_retriever=kw, alpha=ALPHA, beta=BETA)
    return h, AnswerGenerator(), len(chunks)





def _clean_section(name: str) -> str:
    """Remove leftover [] from section names for display."""
    import re
    return re.sub(r"\[\s*\]", "", name).strip()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    # ── Header ────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="hdr">'
        '<div><span class="hdr-title">📚 WikiTool</span>'
        '<span class="hdr-badge">Mistral · Ollama</span></div>'
        '<div class="hdr-sub">Wiki linkini yapıştır, soruyu sor, yapay zeka cevaplasın.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # ── Landing (not loaded) ──────────────────────────────────────────────
    if "rag_ok" not in st.session_state:
        url = st.text_input("url", placeholder="örn: https://en.wikipedia.org/wiki/Breaking_Bad",
                            label_visibility="collapsed")
        st.button("🚀 Yükle ve Başla", type="primary", use_container_width=True, key="load_btn")

        if st.session_state.get("load_btn"):
            if not url.strip():
                st.warning("Lütfen bir wiki linki yapıştırın.")
                st.stop()
            try:
                with st.spinner("Hazırlanıyor..."):
                    h, g, n = _init_url(url)
                    st.session_state.update(rag_ok=True, h=h, g=g, n=n, url=url, hist=[])
                    st.rerun()
            except Exception as e:
                st.error(f"Yüklenemedi: {e}")
        st.stop()

    # ── Loaded state ──────────────────────────────────────────────────────
    h = st.session_state.h
    g = st.session_state.g
    url = st.session_state.url

    # Top bar: status + change/clear links
    col_s, col_a = st.columns([3, 2])
    with col_s:
        st.markdown(
            '<span><span class="status-dot"></span>'
            '<span class="status-txt">Bilgi tabanı hazır</span></span>',
            unsafe_allow_html=True)
    with col_a:
        bc1, bc2 = st.columns(2)
        with bc1:
            if st.button("↻ Kaynak değiştir", key="chg", type="secondary"):
                st.session_state.clear(); st.rerun()
        with bc2:
            if st.button("🗑 Sohbeti temizle", key="clr", type="secondary"):
                st.session_state.hist = []; st.rerun()

    # ── Chat history ──────────────────────────────────────────────────────
    for e in st.session_state.get("hist", []):
        st.markdown(f'<div class="q-row"><span class="q-label">🙋 {e["q"]}</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="a-card">{e["a"]}</div>', unsafe_allow_html=True)
        if e.get("chips"):
            st.markdown(e["chips"], unsafe_allow_html=True)

    # ── Question input (always at bottom) ─────────────────────────────────
    question = st.text_input("q", placeholder="Sorunuzu yazın...", label_visibility="collapsed")
    ask = st.button("🔎 Cevapla", type="primary", use_container_width=True, key="ask_btn")

    if ask and question.strip():
        skel = st.markdown(
            '<div class="skel-box">'
            '<div class="skel" style="width:92%"></div>'
            '<div class="skel" style="width:78%"></div>'
            '<div class="skel" style="width:55%"></div></div>',
            unsafe_allow_html=True)

        try:
            if "fandom.com" in url:
                base = "/".join(url.split("/")[:3])
                resp = agentic_answer(
                    question=question, hybrid_retriever=h, answer_generator=g,
                    scraper_func=scrape_any_wiki, wiki_base_url=base,
                    confidence_threshold=0.7, max_iterations=1)
            else:
                rw = QueryRewriter(g.ollama_client)
                exp = rw.rewrite_query(question)
                res = h.query(exp, top_k=TOP_K)
                resp = g.generate_answer(question, res)
                resp["retrieved_chunks"] = res

            skel.empty()

            # Build source chips
            chips_html = ""
            if resp.get("sources"):
                chips = ""
                for s in resp["sources"]:
                    t = _clean_section(s.get("page_title", ""))
                    sec = _clean_section(s.get("section_header", ""))
                    href = s.get("source_url", "#")
                    label = t + (f" — {sec}" if sec else "")
                    chips += f'<span class="chip"><a href="{href}" target="_blank">📄 {label}</a></span> '
                chips_html = f'<div class="chips">{chips}</div>'

            st.session_state.hist.append({"q": question, "a": resp["answer"], "chips": chips_html})
            st.rerun()
        except Exception as e:
            skel.empty()
            st.error(f"Hata: {e}")
    elif ask:
        st.warning("Lütfen bir soru yazın.")

    st.markdown('<div class="footer">WikiTool · Ollama + Mistral</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
