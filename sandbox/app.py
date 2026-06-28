"""
sandbox/app.py — Streamlit sandbox for HuggingFace Spaces.
Accepts ≤100 candidates JSON/JSONL, runs the ranker, shows ranked output.
Required by submission_spec Section 10.5.

Deploy to HuggingFace Spaces:
  1. Create a new Space (Streamlit SDK)
  2. Upload this file as app.py
  3. Upload requirements.txt
  That's it.
"""

import json
import math
import csv
import io
from datetime import datetime

import streamlit as st
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False

# ─────────────────────────────────────────
# COPY OF SCORING LOGIC (self-contained)
# ─────────────────────────────────────────
TODAY = datetime.today().date()

CONSULTING_FIRMS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mphasis", "hexaware", "mindtree", "ltimindtree",
}
RETRIEVAL_SKILLS = {
    "elasticsearch", "opensearch", "faiss", "pinecone", "weaviate", "qdrant",
    "milvus", "chroma", "vector database", "vector search", "hybrid search",
    "information retrieval", "bm25", "dense retrieval", "semantic search",
    "sentence-transformers", "sentence transformers", "bge", "e5 embeddings",
}
EMBEDDING_SKILLS = {
    "embeddings", "word embeddings", "sentence embeddings", "text embeddings",
    "openai embeddings", "huggingface", "transformers", "bert", "roberta",
}
RANKING_SKILLS = {
    "ranking", "recommendation system", "recommender", "reranking", "re-ranking",
    "learning to rank", "ndcg", "mrr", "xgboost ranking", "ltr",
}
LLM_SKILLS = {
    "llm", "large language model", "gpt", "llama", "mistral", "fine-tuning",
    "finetuning", "lora", "qlora", "peft", "rag", "retrieval augmented",
}
PYTHON_SKILLS = {"python", "pytorch", "tensorflow", "numpy", "pandas", "scikit-learn"}
GOOD_TITLES = {
    "ai engineer", "ml engineer", "machine learning engineer",
    "applied scientist", "nlp engineer", "research engineer",
    "data scientist", "senior ai engineer", "senior ml engineer",
}
BAD_TITLES = [
    "marketing", "sales", "accountant", "civil engineer", "mechanical engineer",
    "hr manager", "operations manager", "customer support", "graphic designer",
    "content writer", "business analyst", "project manager",
]
TARGET_LOCATIONS = {
    "pune", "noida", "delhi", "new delhi", "gurgaon", "gurugram",
    "hyderabad", "mumbai", "bangalore", "bengaluru",
}
PREFERRED_LOCS = {"pune", "noida", "delhi", "new delhi", "gurgaon", "gurugram"}

JD_TEXT = """
Senior AI Engineer — Founding Team. Production experience with embeddings-based retrieval systems.
Vector databases: Pinecone, Weaviate, Qdrant, FAISS, Elasticsearch. Strong Python. Ranking evaluation NDCG MRR MAP.
LLM fine-tuning LoRA QLoRA. Product company background. 5-9 years experience. Pune Noida India.
"""

WEIGHTS = {
    "semantic": 0.30, "skill": 0.22, "title": 0.12,
    "exp": 0.10, "company": 0.08, "behavioral": 0.12, "location": 0.06,
}


def days_since(date_str):
    try:
        d = datetime.strptime(date_str, "%Y-%m-%d").date()
        return (TODAY - d).days
    except:
        return 999


def score_candidate_simple(c, semantic_sim=0.5):
    p = c.get("profile", {})
    signals = c.get("redrob_signals", {})
    skills_list = [s["name"].lower() for s in c.get("skills", [])]
    sk = set(skills_list)
    title = p.get("current_title", "").lower()
    company = p.get("current_company", "").lower()
    location = (p.get("location", "") + " " + p.get("country", "")).lower()
    years_exp = p.get("years_of_experience", 0)
    career = c.get("career_history", [])

    if 5 <= years_exp <= 9:
        exp_s = 1.0
    elif 4 <= years_exp < 5:
        exp_s = 0.8
    elif 9 < years_exp <= 12:
        exp_s = 0.75
    elif 3 <= years_exp < 4:
        exp_s = 0.5
    else:
        exp_s = 0.2

    if any(gt in title for gt in GOOD_TITLES):
        title_s = 1.0
    elif "engineer" in title or "scientist" in title:
        title_s = 0.55
    elif any(b in title for b in BAD_TITLES):
        title_s = 0.0
    else:
        title_s = 0.25

    r = min(len(sk & RETRIEVAL_SKILLS), 3) * 0.20
    e = min(len(sk & EMBEDDING_SKILLS), 2) * 0.15
    rk = min(len(sk & RANKING_SKILLS), 2) * 0.15
    l = min(len(sk & LLM_SKILLS), 3) * 0.15
    py = min(len(sk & PYTHON_SKILLS), 2) * 0.10
    skill_s = min(1.0, (r + e + rk + l + py) / 0.65)

    n_consulting = sum(1 for j in career
                       if any(cf in j.get("company", "").lower() for cf in CONSULTING_FIRMS))
    if n_consulting == len(career) and career:
        company_s = 0.0
    elif any(cf in company for cf in CONSULTING_FIRMS):
        company_s = 0.3
    else:
        company_s = 1.0

    last_active = signals.get("last_active_date", "2020-01-01")
    active_s = math.exp(-days_since(last_active) / 60.0)
    resp_rate = signals.get("recruiter_response_rate", 0.0)
    interview_cr = signals.get("interview_completion_rate", 0.5)
    open_work = 1.0 if signals.get("open_to_work_flag", False) else 0.3
    profile_comp = signals.get("profile_completeness_score", 50) / 100.0
    behavioral_s = 0.35 * active_s + 0.30 * resp_rate + 0.15 * interview_cr + 0.15 * open_work + 0.05 * profile_comp

    relocate = signals.get("willing_to_relocate", False)
    if any(l in location for l in PREFERRED_LOCS):
        loc_s = 1.0
    elif any(l in location for l in TARGET_LOCATIONS):
        loc_s = 0.85
    elif relocate:
        loc_s = 0.7
    else:
        loc_s = 0.2

    score = (
        WEIGHTS["semantic"] * semantic_sim +
        WEIGHTS["skill"] * skill_s +
        WEIGHTS["title"] * title_s +
        WEIGHTS["exp"] * exp_s +
        WEIGHTS["company"] * company_s +
        WEIGHTS["behavioral"] * behavioral_s +
        WEIGHTS["location"] * loc_s
    )
    return float(score)


# ─────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────

st.set_page_config(page_title="Redrob Ranker — COSMOS Team", page_icon="🎯", layout="wide")

st.title("🎯 Redrob Intelligent Candidate Ranker")
st.caption("Redrob Hackathon 2026 — Submission sandbox. Upload ≤100 candidates to see rankings.")

st.markdown("""
**How it works:**
- Upload a JSON or JSONL file with up to 100 candidates
- The system scores each candidate using semantic similarity + structured features + behavioral signals
- Download the ranked CSV
""")

col1, col2 = st.columns([1, 1])

with col1:
    uploaded = st.file_uploader(
        "Upload candidates (.json or .jsonl)",
        type=["json", "jsonl"],
        help="Upload sample_candidates.json or a subset of candidates.jsonl"
    )

use_embeddings = ST_AVAILABLE and st.checkbox(
    "Use semantic embeddings (slower but more accurate)",
    value=ST_AVAILABLE,
    help="Uses sentence-transformers all-MiniLM-L6-v2"
)

if uploaded:
    content = uploaded.read().decode("utf-8")

    candidates = []
    try:
        # Try JSON array first
        data = json.loads(content)
        if isinstance(data, list):
            candidates = data
        elif isinstance(data, dict):
            candidates = list(data.values())
    except:
        # Try JSONL
        for line in content.strip().split("\n"):
            line = line.strip()
            if line:
                try:
                    candidates.append(json.loads(line))
                except:
                    pass

    st.success(f"✅ Loaded **{len(candidates)}** candidates")

    if len(candidates) > 100:
        st.warning("⚠️ More than 100 candidates uploaded. Using first 100.")
        candidates = candidates[:100]

    with st.spinner("Scoring candidates..."):
        semantic_sims = {}
        if use_embeddings and ST_AVAILABLE:
            try:
                model = SentenceTransformer("all-MiniLM-L6-v2")
                jd_emb = model.encode([JD_TEXT], normalize_embeddings=True)[0]
                texts = []
                for c in candidates:
                    p = c.get("profile", {})
                    parts = [
                        p.get("headline", ""),
                        p.get("summary", ""),
                        " ".join(s["name"] for s in c.get("skills", [])),
                    ]
                    texts.append(" ".join(filter(None, parts))[:1000])
                embs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
                sims = np.dot(embs, jd_emb)
                for i, c in enumerate(candidates):
                    semantic_sims[c["candidate_id"]] = float(sims[i])
            except Exception as ex:
                st.warning(f"Embedding failed ({ex}), using fallback 0.5.")

        results = []
        for c in candidates:
            cid = c["candidate_id"]
            sem = semantic_sims.get(cid, 0.5)
            score = score_candidate_simple(c, sem)
            results.append((cid, score, c))

        results.sort(key=lambda x: x[1], reverse=True)

    st.subheader("📊 Ranked Results")
    table_data = []
    csv_rows = [["candidate_id", "rank", "score", "reasoning"]]

    for rank, (cid, score, c) in enumerate(results, 1):
        p = c.get("profile", {})
        sigs = c.get("redrob_signals", {})
        title = p.get("current_title", "")
        company = p.get("current_company", "")
        years = p.get("years_of_experience", 0)
        loc = p.get("location", "")
        active = sigs.get("last_active_date", "?")
        resp = sigs.get("recruiter_response_rate", 0)
        pos_skills = [s["name"] for s in c.get("skills", [])
                      if s["name"].lower() in (RETRIEVAL_SKILLS | EMBEDDING_SKILLS | LLM_SKILLS)][:2]
        reasoning = (
            f"{title} ({years:.1f} yrs, {company}). "
            + (f"Key skills: {', '.join(pos_skills)}. " if pos_skills else "")
            + f"Last active: {active}; response rate: {resp:.0%}."
        )
        table_data.append({
            "Rank": rank,
            "ID": cid,
            "Title": title,
            "Company": company,
            "Yrs": f"{years:.1f}",
            "Location": loc,
            "Score": f"{score:.3f}",
            "Last Active": active,
            "Resp Rate": f"{resp:.0%}",
        })
        csv_rows.append([cid, rank, f"{score:.4f}", reasoning])

    import pandas as pd
    df = pd.DataFrame(table_data)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # CSV download
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerows(csv_rows)
    st.download_button(
        "⬇️ Download Ranked CSV",
        data=output.getvalue(),
        file_name="ranked_candidates.csv",
        mime="text/csv"
    )

    with col2:
        st.subheader("📈 Score Distribution")
        scores = [r[1] for r in results]
        chart_df = pd.DataFrame({"Score": scores, "Rank": list(range(1, len(scores) + 1))})
        st.line_chart(chart_df.set_index("Rank")["Score"])

else:
    st.info("👆 Upload a candidates file to get started. Use `sample_candidates.json` from the hackathon bundle.")
    st.markdown("""
    **Expected format:** Same as the hackathon's `candidates.jsonl` or `sample_candidates.json`  
    **Fields used:** `profile`, `career_history`, `skills`, `redrob_signals`
    """)

st.divider()
st.caption("Built by Team Kunal | Redrob Hackathon 2026 | Architecture: Hybrid scoring (semantic + structured + behavioral)")
