# Terminal 1 - Install streamlit

import streamlit as st
import pandas as pd
import numpy as np
import requests
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Telecom Incident Copilot",
    page_icon="📡",
    layout="wide"
)

# ─────────────────────────────────────────
# KNOWLEDGE BASE (from your notebook 03)
# ─────────────────────────────────────────
knowledge_base = {
    "router": {
        "root_cause": "Router configuration or DHCP failure",
        "resolution": [
            "Verify router status",
            "Restart DHCP service",
            "Validate IP pool",
            "Check firmware version"
        ],
        "priority": "Medium"
    },
    "fiber": {
        "root_cause": "Fiber signal degradation",
        "resolution": [
            "Inspect fiber cable",
            "Check optical power",
            "Validate ONT status"
        ],
        "priority": "High"
    },
    "vpn": {
        "root_cause": "Authentication or tunnel failure",
        "resolution": [
            "Verify credentials",
            "Check VPN gateway",
            "Restart tunnel"
        ],
        "priority": "High"
    },
    "dns": {
        "root_cause": "DNS service unavailable",
        "resolution": [
            "Restart DNS service",
            "Check DNS records",
            "Validate upstream resolver"
        ],
        "priority": "Medium"
    },
    "5g": {
        "root_cause": "5G signal or tower configuration issue",
        "resolution": [
            "Check tower sector status",
            "Verify band configuration",
            "Inspect antenna alignment"
        ],
        "priority": "High"
    },
    "billing": {
        "root_cause": "Billing system sync failure",
        "resolution": [
            "Check billing API status",
            "Verify account records",
            "Escalate to billing team"
        ],
        "priority": "Medium"
    },
    "authentication": {
        "root_cause": "Auth service or LDAP failure",
        "resolution": [
            "Check LDAP connectivity",
            "Verify user credentials",
            "Restart auth service"
        ],
        "priority": "High"
    },
    "network": {
        "root_cause": "Network connectivity issue",
        "resolution": [
            "Check network interfaces",
            "Verify routing tables",
            "Test connectivity with ping"
        ],
        "priority": "Medium"
    },
    "wifi": {
        "root_cause": "WiFi access point or signal issue",
        "resolution": [
            "Restart access point",
            "Check WiFi channel",
            "Verify SSID configuration"
        ],
        "priority": "Low"
    },
    "ssl": {
        "root_cause": "SSL certificate expired or misconfigured",
        "resolution": [
            "Renew SSL certificate",
            "Verify certificate chain",
            "Update expiry date"
        ],
        "priority": "High"
    },
    "api": {
        "root_cause": "API endpoint timeout or failure",
        "resolution": [
            "Check API server status",
            "Verify endpoint URL",
            "Review API logs"
        ],
        "priority": "Medium"
    },
    "mpls": {
        "root_cause": "MPLS circuit or path failure",
        "resolution": [
            "Check MPLS path status",
            "Verify label switching",
            "Contact ISP for circuit check"
        ],
        "priority": "High"
    }
}

def get_resolution(ticket):
    text = ticket.lower()
    for key in knowledge_base:
        if key in text:
            return knowledge_base[key]
    return {
        "root_cause": "Unknown - needs manual investigation",
        "resolution": ["Escalate to L2 support", "Manual investigation required"],
        "priority": "Low"
    }

# ─────────────────────────────────────────
# VLLM CALL
# ─────────────────────────────────────────
def call_vllm(description, category, root_cause):
    try:
        prompt = f"""You are a Telecom Support Expert.

Ticket: {description}
Category: {category}
Root Cause: {root_cause}

Give:
1. Detailed root cause explanation (2 lines)
2. Step by step resolution (4-5 steps)
3. Escalation level: L1 / L2 / L3
Keep it technical and concise."""

        response = requests.post(
            "http://localhost:8000/v1/chat/completions",
            json={
                "model": "Qwen/Qwen2-7B-Instruct",
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a Telecom Support Expert with 10 years experience."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "max_tokens": 400,
                "temperature": 0.3
            },
            timeout=60
        )
        return response.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"⚠️ vLLM not connected. Using knowledge base only.\nError: {str(e)}"

# ─────────────────────────────────────────
# LOAD MODEL & DATA (cached)
# ─────────────────────────────────────────
@st.cache_resource
def load_resources():
    df = pd.read_csv("tickets.csv")
    embedder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    embeddings = embedder.encode(df["description"].tolist())
    kmeans = KMeans(n_clusters=8, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(embeddings)
    return df, embedder, kmeans, embeddings

# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────
st.title("📡 Telecom Incident Intelligence Copilot")
st.caption("AI-powered ticket clustering • Duplicate detection • Resolution engine")
st.divider()

# Load
with st.spinner("🔄 Loading AI models..."):
    df, embedder, kmeans, embeddings = load_resources()

st.success(f"✅ {len(df)} tickets loaded | Clustering ready | Knowledge base active")

# ─────────────────────────────────────────
# INPUT SECTION
# ─────────────────────────────────────────
st.subheader("🎫 New Ticket Input")

col1, col2 = st.columns([1, 2])

with col1:
    ticket_id = st.text_input("Ticket ID", value="T999")
    team = st.selectbox("Team / Domain", [
        "Telecom", "BFSI", "Airline",
        "Retail", "Healthcare", "Manufacturing"
    ])

with col2:
    description = st.text_area(
        "Problem Description",
        placeholder="e.g. Router XR200 blinking red after firmware update...",
        height=120
    )

analyze_btn = st.button(
    "🔍 Analyze Ticket",
    type="primary",
    use_container_width=True
)

# ─────────────────────────────────────────
# ANALYSIS OUTPUT
# ─────────────────────────────────────────
if analyze_btn and description.strip():

    with st.spinner("🤖 Analyzing ticket..."):

        # Embed & cluster
        new_emb = embedder.encode([description])
        cluster_id = int(kmeans.predict(new_emb)[0])

        # Similarity
        sims = cosine_similarity(new_emb, embeddings)[0]
        top_idx = sims.argsort()[-3:][::-1]
        confidence = round(float(sims[top_idx[0]]) * 100, 1)

        # Knowledge base
        result = get_resolution(description)

        # vLLM
        ai_response = call_vllm(
            description,
            f"Cluster {cluster_id}",
            result["root_cause"]
        )

    st.divider()
    st.subheader("📊 Analysis Results")

    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🔢 Cluster", f"#{cluster_id}")
    col2.metric("📈 Confidence", f"{confidence}%")
    col3.metric("⚠️ Priority", result["priority"])
    col4.metric("🔗 Similar Tickets", "3")

    st.divider()

    # Two columns layout
    left, right = st.columns(2)

    with left:
        # Root cause & resolution
        st.subheader("🔍 Root Cause")
        st.info(result["root_cause"])

        st.subheader("🛠️ Resolution Steps")
        for i, step in enumerate(result["resolution"], 1):
            st.write(f"**{i}.** {step}")

        # Similar tickets
        st.subheader("🔁 Similar Past Tickets")
        for idx in top_idx:
            sim_pct = round(float(sims[idx]) * 100, 1)
            with st.expander(
                f"🎫 {df.iloc[idx]['ticket_id']} — {sim_pct}% match"
            ):
                st.write(f"**Team:** {df.iloc[idx]['team']}")
                st.write(f"**Issue:** {df.iloc[idx]['description']}")

    with right:
        st.subheader("🤖 AI Resolution (vLLM)")
        st.markdown(ai_response)

elif analyze_btn and not description.strip():
    st.warning("⚠️ Please enter a problem description!")

# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.header("📂 Ticket Database")
    st.metric("Total Tickets", len(df))
    st.metric("Teams", df["team"].nunique())
    st.metric("Clusters", 8)

    st.divider()
    st.subheader("📊 Tickets by Team")
    team_counts = df["team"].value_counts()
    for team_name, count in team_counts.items():
        st.write(f"• **{team_name}**: {count}")

    st.divider()
    st.subheader("🔍 Browse Tickets")
    filter_team = st.selectbox(
        "Filter by team",
        ["All"] + df["team"].unique().tolist()
    )
    if filter_team == "All":
        st.dataframe(
            df[["ticket_id", "team", "description"]],
            height=250
        )
    else:
        st.dataframe(
            df[df["team"] == filter_team][
                ["ticket_id", "team", "description"]
            ],
            height=250
        )
