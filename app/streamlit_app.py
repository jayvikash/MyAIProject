import streamlit as st
import pandas as pd
from ai_agents import resolve_incident, critique_resolution
from utils import create_vector_index, search_similar_incident
import os

st.set_page_config(page_title="GenAI Troubleshooter", layout="wide")

st.title("🧠 GenAI Troubleshooting Assistant (Local - Hugging Face Mode)")

st.info("This assistant runs entirely using open-source Hugging Face models — no API key needed.")

# Load incidents
if os.path.exists("data/incidents/incidents.csv"):
    df = pd.read_csv("data/incidents/incidents.csv")
else:
    st.error("Please run data_generator.py first to generate incidents.")
    st.stop()

# Build FAISS index
index, _ = create_vector_index(df)

query = st.text_area("📝 Enter your incident description:", height=120)

if st.button("🔍 Analyze Incident"):
    if query.strip():
        with st.spinner("Analyzing..."):
            similar = search_similar_incident(query, df, index)
            st.subheader("🔎 Similar Past Incidents")
            st.table(similar)

            resolution = resolve_incident(query)
            st.subheader("🧩 Proposed Resolution")
            st.write(resolution)

            critique = critique_resolution(query, resolution)
            st.subheader("💬 Resolution Critique")
            st.write(critique)
    else:
        st.warning("Please enter an incident description.")
