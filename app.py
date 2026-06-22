import streamlit as st
import requests

st.set_page_config(
    page_title="CareerLens",
    layout="wide"
)

st.markdown("""
    <h1 style='text-align: center; color: #4CAF50;'>
        🔎 CareerLens
    </h1>
    <p style='text-align: center; font-size:18px;'>
        AI-powered Job Recommendation System using Hybrid ML
    </p>
    <hr>
""", unsafe_allow_html=True)

col1, col2 = st.columns([3, 1])

with col1:
    query = st.text_input(
        "Enter your skills or job role",
        placeholder="For eg. Python"
    )

with col2:
    st.write("")
    search = st.button("🔍 Find Jobs")

if search and query:

    with st.spinner("Finding best job matches..."):

        res = requests.get(
            f"http://127.0.0.1:8000/recommend?query={query}"
        )

        data = res.json()["results"]

    st.subheader("Top Job Recommendations")

    for job in data:

        with st.container():
            st.markdown(f"""
            <div style="
                background-color:#111;
                padding:15px;
                border-radius:10px;
                margin-bottom:10px;
                border:1px solid #333;
            ">
                <h3 style="color:#4CAF50;">{job['title']}</h3>
                <p><b>Company:</b> {job['company']}</p>
                <p><b>Match Score:</b> {round(job['score'], 2)}</p>
            </div>
            """, unsafe_allow_html=True)

with st.sidebar:
    st.title("About System")

    st.write("""
    - Hybrid ML Model
    - TF-IDF + BERT Embeddings
    - Cosine Similarity Ranking
    """)