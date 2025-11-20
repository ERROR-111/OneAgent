import os
import streamlit as st
from langchain_community.utilities import GoogleSerperAPIWrapper
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

st.set_page_config(page_title="One Agent", page_icon="🔎", layout="centered")

def _load_css_from_static(fname: str):
    """Load a CSS file from the `static/` folder next to this script."""
    base = os.path.dirname(__file__)
    path = os.path.join(base, "static", fname)
    try:
        with open(path, "r", encoding="utf-8") as f:
            css = f.read()
        st.markdown(f"<style>\n{css}\n</style>", unsafe_allow_html=True)
    except Exception:
        # silently ignore missing CSS in case user hasn't created files
        pass

# Sidebar: theme toggle
st.sidebar.title("Appearance")
dark_mode = st.sidebar.checkbox("Dark mode", value=False)
# Load chosen CSS
if dark_mode:
    _load_css_from_static("frontend_dark.css")
else:
    _load_css_from_static("frontend_light.css")

st.title("🔎 One Agent")
st.write("Interface")

if "api_key" not in st.session_state:
    st.session_state["api_key"] = os.environ.get("SERPER_API_KEY", "")
if "history" not in st.session_state:
    st.session_state["history"] = []

# Sentiment analyzer (VADER)
analyzer = SentimentIntensityAnalyzer()

# Agent presets (moved to module-level so rendering can reuse colors)
AGENTS = {
    "General": {
        "prefix": "",
        "description": "A general-purpose assistant that returns concise, factual answers.",
        "color": "#7f8c8d"
    },
    "Financial Expert": {
        "prefix": "You are a financial expert. Answer concisely with financial considerations, risks, and citations when possible.",
        "description": "Provides finance-focused answers and highlights risks. Not financial advice.",
        "color": "#16a085"
    },
    "Medical Expert": {
        "prefix": "You are a medical expert. Provide evidence-based, cautious information and recommend consulting a licensed professional when appropriate.",
        "description": "Provides medical information; NOT a substitute for professional medical advice.",
        "color": "#c0392b"
    },
    "Technology Expert": {
        "prefix": "You are a technology expert. Focus on technical accuracy, relevant standards, and succinct implementation guidance.",
        "description": "Technical and developer-focused answers.",
        "color": "#2980b9"
    },
    "Legal Expert": {
        "prefix": "You are a legal expert. Provide general legal information, note jurisdiction differences, and advise consulting a lawyer for binding advice.",
        "description": "General legal information only; not legal advice.",
        "color": "#8e44ad"
    }
}

# which agents are considered sensitive (don't show internal prefix)
SENSITIVE_AGENTS = {"Medical Expert", "Legal Expert", "Financial Expert"}


def render_sentiment_bar(compound: float) -> str:
    """Return an HTML snippet for a horizontal sentiment bar for a compound score in [-1, 1]."""
    # clamp just in case
    if compound is None:
        compound = 0.0
    compound = max(-1.0, min(1.0, float(compound)))
    # map -1..1 to 0..100
    percent = int(round((compound + 1) / 2 * 100))

    # choose color for bar and label
    if compound >= 0.05:
        color = "#2ecc71"  # green
        label_color = "#0b6e2b"
        text_label = "Positive"
    elif compound <= -0.05:
        color = "#e74c3c"  # red
        label_color = "#7a1f1a"
        text_label = "Negative"
    else:
        color = "#95a5a6"  # gray
        label_color = "#5a6368"
        text_label = "Neutral"

    # HTML for a compact bar with colored label
    html = f"""
<div style="display:flex;align-items:center;gap:10px;font-family:Inter,Segoe UI,Roboto,Helvetica,Arial,sans-serif">
  <div style="flex:1;background:#eeeeee;border-radius:10px;height:14px;overflow:hidden;box-shadow:inset 0 1px 2px rgba(0,0,0,0.06)">
    <div style="width:{percent}%;background:{color};height:100%;border-radius:10px"></div>
  </div>
  <div style="min-width:140px;text-align:right;font-size:13px;color:#222">{compound:+.2f} &nbsp; <span style='font-weight:700;color:{label_color};padding:4px 8px;border-radius:8px;background:rgba(0,0,0,0.03)'> {text_label} </span></div>
</div>
"""
    return html


def render_bias_objectivity(subjectivity: float, bias_score: float, objectivity: float, bias_label: str) -> str:
    """Return HTML showing objectivity percentage and a colored bias label pill."""
    try:
        subj_pct = int(round(max(0.0, min(1.0, float(subjectivity))) * 100))
    except Exception:
        subj_pct = 0
    try:
        obj_pct = int(round(max(0.0, min(1.0, float(objectivity))) * 100))
    except Exception:
        obj_pct = 100

    # bias color
    if bias_label == "High":
        bias_color = "#c0392b"  # deep red
    elif bias_label == "Medium":
        bias_color = "#e67e22"  # orange
    else:
        bias_color = "#2ecc71"  # green

    html = f"""
<div style="display:flex;gap:12px;align-items:center;font-size:13px;margin-top:6px">
  <div style="color:#333">Objectivity: <strong>{obj_pct}%</strong></div>
  <div style="color:#333">Subjectivity: <strong>{subj_pct}%</strong></div>
  <div style="margin-left:auto"><span style="background:{bias_color};color:#fff;padding:6px 10px;border-radius:999px;font-weight:700">{bias_label} bias</span></div>
</div>
"""
    return html

with st.form("search_form"):
    api_key_input = st.text_input("Serper API Key", value=st.session_state["api_key"], type="password")
    agent = st.selectbox("Agent", options=list(AGENTS.keys()), index=0, help="Choose an expert persona to tailor the response")
    agent_description = AGENTS.get(agent, {}).get("description", "")
    agent_color = AGENTS.get(agent, {}).get("color", "#777")
    if agent_description:
        st.caption(agent_description)
        # show a small colored pill next to description
        pill_html = f"<div style='margin-top:6px'><span style='background:{agent_color};color:#fff;padding:6px 10px;border-radius:999px;font-weight:700'>{agent}</span></div>"
        st.markdown(pill_html, unsafe_allow_html=True)
    query = st.text_input("Search query", value="")
    submitted = st.form_submit_button("Search")

    if submitted:
        if not query.strip():
            st.warning("Please enter a search query.")
        else:
            if api_key_input:
                os.environ["SERPER_API_KEY"] = api_key_input
                st.session_state["api_key"] = api_key_input

            try:
                with st.spinner("Running search..."):
                    search = GoogleSerperAPIWrapper()
                    # prepend agent prefix to the query so persona affects search output
                    prefix = AGENTS.get(agent, {}).get("prefix", "")
                    full_query = f"{prefix}\n\n{query}" if prefix else query
                    result = search.run(full_query)

                # perform sentiment analysis on the result
                try:
                    text = result if isinstance(result, str) else str(result)
                    scores = analyzer.polarity_scores(text)
                    compound = scores.get("compound", 0.0)
                    if compound >= 0.05:
                        label = "Positive"
                    elif compound <= -0.05:
                        label = "Negative"
                    else:
                        label = "Neutral"

                    # TextBlob for subjectivity/objectivity and basic bias heuristic
                    try:
                        blob = TextBlob(text)
                        polarity = float(blob.sentiment.polarity)
                        subjectivity = float(blob.sentiment.subjectivity)
                        objectivity = max(0.0, 1.0 - subjectivity)
                        bias_score = abs(polarity) * subjectivity
                        # bias label thresholds: 0.4+ high, 0.2+ medium, else low
                        if bias_score >= 0.4:
                            bias_label = "High"
                        elif bias_score >= 0.2:
                            bias_label = "Medium"
                        else:
                            bias_label = "Low"
                    except Exception:
                        polarity = 0.0
                        subjectivity = 0.0
                        objectivity = 1.0
                        bias_score = 0.0
                        bias_label = "Low"
                except Exception:
                    scores = {"compound": 0.0}
                    compound = 0.0
                    label = "Unknown"
                    polarity = 0.0
                    subjectivity = 0.0
                    objectivity = 1.0
                    bias_score = 0.0
                    bias_label = "Low"

                # store in history (most recent first)
                # store selected agent and the actual sent query along with result
                st.session_state["history"].insert(0, {"query": query, "sent_query": full_query, "agent": agent, "result": result, "sentiment": {"label": label, "compound": compound, "details": scores, "polarity": polarity, "subjectivity": subjectivity, "objectivity": objectivity, "bias_score": bias_score, "bias_label": bias_label}})
                st.success("Search complete")
            except Exception as e:
                st.error(f"Error running search: {e}")

st.markdown("---")

if st.session_state["history"]:
    st.subheader("Recent searches")
    for i, item in enumerate(st.session_state["history"]):
        with st.expander(f"{i+1}. {item['query']}"):
            # show which agent was used with colored pill and color the result block
            agent_used = item.get("agent", "General")
            agent_color = AGENTS.get(agent_used, {}).get("color", "#777")
            pill_html = f"<div style='display:flex;align-items:center;gap:8px;margin-bottom:6px'><span style='background:{agent_color};color:#fff;padding:6px 10px;border-radius:999px;font-weight:700'>{agent_used}</span></div>"
            st.markdown(pill_html, unsafe_allow_html=True)
            # show the actual query that was sent (with agent prefix)
            sent_query = item.get("sent_query")
            if sent_query:
                st.markdown("**Sent query:**")
                # obfuscate internal agent prompt for sensitive agents
                if agent_used in SENSITIVE_AGENTS:
                    # show an obfuscated indicator and the original user query only
                    user_query = item.get("query", "")
                    obf = "[AGENT PREFIX REMOVED FOR PRIVACY]\n\n" + user_query
                    st.code(obf, language="")
                else:
                    st.code(sent_query, language="")
            # render the result inside a left-colored border for quick scanning
            try:
                result_html = f"<div style='border-left:6px solid {agent_color};padding:10px 12px;margin-bottom:6px;background:rgba(0,0,0,0.02)'>" + (item["result"] if isinstance(item["result"], str) else str(item["result"])) + "</div>"
                st.markdown(result_html, unsafe_allow_html=True)
            except Exception:
                st.write(item["result"])
            # Show sentiment
            sentiment = item.get("sentiment", {})
            label = sentiment.get("label", "Unknown")
            compound = sentiment.get("compound", 0.0)
            cols = st.columns([1, 4])
            with cols[0]:
                if st.button("Copy result", key=f"copy_{i}"):
                    st.experimental_set_query_params(_copied=item["query"])  # small UX trick
            with cols[1]:
                # render visual sentiment bar
                try:
                    bar_html = render_sentiment_bar(compound)
                    st.markdown(bar_html, unsafe_allow_html=True)
                    # show bias/objectivity details if present
                    subj = sentiment.get("subjectivity", None)
                    bias_score = sentiment.get("bias_score", None)
                    obj = sentiment.get("objectivity", None)
                    bias_label = sentiment.get("bias_label", "Low")
                    if subj is not None:
                        details_html = render_bias_objectivity(subj, bias_score, obj, bias_label)
                        st.markdown(details_html, unsafe_allow_html=True)
                except Exception:
                    st.markdown(f"**Sentiment:** {label}  —  `compound={compound:.2f}`")

    if st.button("Clear history"):
        st.session_state["history"] = []
else:
    st.info("No searches yet — enter a query above to get started.")

st.markdown(
    """
    ---
    **Tips:**
    - Set `SERPER_API_KEY` in your environment to avoid entering it each time.
    - The key can also be entered in the top field (kept in the session only).
    """
)
