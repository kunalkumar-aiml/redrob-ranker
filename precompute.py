"""
precompute.py — Run ONCE before ranking (no time limit)
Generates embeddings + feature vectors for all 100K candidates.
Output: artifacts/candidate_features.pkl
"""

import json
import pickle
import argparse
import math
from datetime import datetime
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

JD_TEXT = """
Senior AI Engineer — Founding Team at Redrob AI (Series A).
5-9 years experience. Pune/Noida, India. Hybrid.

Core requirements:
Production experience with embeddings-based retrieval systems (sentence-transformers, BGE, E5, OpenAI embeddings).
Production experience with vector databases or hybrid search infrastructure: Pinecone, Weaviate, Qdrant, Milvus, FAISS, Elasticsearch, OpenSearch.
Strong Python skills. Production code quality matters.
Hands-on experience designing evaluation frameworks for ranking systems: NDCG, MRR, MAP, offline-to-online correlation, A/B testing.
Must have shipped at least one end-to-end ranking, search, or recommendation system to real users.
Product company background required. NOT pure research, NOT consulting firms (TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini).
LLM integration experience. Fine-tuning experience (LoRA, QLoRA, PEFT) is a plus.
Learning-to-rank models (XGBoost, neural LTR) is a plus.
NLP and information retrieval background. Not computer vision or speech primary.
Must write code. Not pure architect/tech lead without coding.
Willing to relocate to Pune or Noida preferred. Delhi NCR, Hyderabad, Mumbai acceptable.
Notice period under 30 days preferred.
Active job seeker. Recently active on platform.
"""

CONSULTING_FIRMS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mphasis", "hexaware", "mindtree", "ltimindtree",
}

GOOD_TITLES = {
    "ai engineer", "ml engineer", "machine learning engineer",
    "applied scientist", "applied ml engineer", "senior ai engineer",
    "senior ml engineer", "nlp engineer", "research engineer",
    "data scientist", "staff engineer", "principal engineer",
    "founding engineer", "ai researcher",
}

BAD_TITLE_KEYWORDS = [
    "marketing", "sales", "accountant", "civil engineer", "mechanical engineer",
    "hr manager", "operations manager", "customer support", "graphic designer",
    "content writer", "business analyst", "project manager", "recruiter",
]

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
    "learning to rank", "ndcg", "mrr", "map@k", "xgboost ranking", "ltr",
}

LLM_SKILLS = {
    "llm", "large language model", "gpt", "llama", "mistral", "fine-tuning",
    "finetuning", "lora", "qlora", "peft", "rag", "retrieval augmented",
    "langchain", "langgraph", "prompt engineering",
}

PYTHON_SKILLS = {"python", "pytorch", "tensorflow", "keras", "numpy", "pandas", "scikit-learn"}

TARGET_LOCATIONS = {
    "pune", "noida", "delhi", "new delhi", "gurgaon", "gurugram", "hyderabad",
    "mumbai", "bangalore", "bengaluru", "ncr", "delhi ncr",
}

PREFERRED_LOCATIONS = {"pune", "noida", "delhi", "new delhi", "gurgaon", "gurugram"}

TODAY = datetime.today().date()


def days_since(date_str):
    try:
        d = datetime.strptime(date_str, "%Y-%m-%d").date()
        return (TODAY - d).days
    except:
        return 365 * 3


def recency_score(days):
    return math.exp(-days / 60.0)


def candidate_text_for_embedding(c):
    parts = []
    p = c.get("profile", {})
    parts.append(p.get("headline", ""))
    parts.append(p.get("summary", ""))
    for job in c.get("career_history", []):
        parts.append(job.get("title", ""))
        parts.append(job.get("description", ""))
    skills = [s["name"] for s in c.get("skills", [])]
    parts.append(" ".join(skills))
    return " ".join(filter(None, parts))[:2000]


def is_consulting_background(c):
    history = c.get("career_history", [])
    if not history:
        return False
    consulting_count = sum(
        1 for job in history
        if any(cf in job.get("company", "").lower() for cf in CONSULTING_FIRMS)
    )
    return consulting_count == len(history)


def is_honeypot(c):
    p = c.get("profile", {})
    years_exp = p.get("years_of_experience", 0)
    for job in c.get("career_history", []):
        if job.get("is_current") and job.get("start_date"):
            try:
                start = datetime.strptime(job["start_date"], "%Y-%m-%d").date()
                company_age_years = (TODAY - start).days / 365
                if years_exp > 10 and company_age_years < 3:
                    return True
            except:
                pass
    expert_zero_duration = sum(
        1 for s in c.get("skills", [])
        if s.get("proficiency") == "expert" and s.get("duration_months", 1) == 0
    )
    if expert_zero_duration >= 5:
        return True
    title = p.get("current_title", "").lower()
    if any(bad in title for bad in ["marketing manager", "hr manager", "accountant"]):
        sk_set = {s["name"].lower() for s in c.get("skills", [])}
        ai_skills = len(sk_set & (RETRIEVAL_SKILLS | EMBEDDING_SKILLS | LLM_SKILLS))
        if ai_skills >= 8:
            return True
    return False


def extract_features(c):
    p = c.get("profile", {})
    signals = c.get("redrob_signals", {})
    skills_list = [s["name"].lower() for s in c.get("skills", [])]
    skills_set = set(skills_list)

    years_exp = p.get("years_of_experience", 0)
    title = p.get("current_title", "").lower()
    company = p.get("current_company", "").lower()
    location = (p.get("location", "") + " " + p.get("country", "")).lower()

    if 5 <= years_exp <= 9:
        exp_score = 1.0
    elif 4 <= years_exp < 5:
        exp_score = 0.8
    elif 9 < years_exp <= 12:
        exp_score = 0.75
    elif 3 <= years_exp < 4:
        exp_score = 0.5
    else:
        exp_score = 0.2

    if any(gt in title for gt in GOOD_TITLES):
        title_score = 1.0
    elif "engineer" in title or "scientist" in title or "developer" in title:
        title_score = 0.6
    elif any(bad in title for bad in BAD_TITLE_KEYWORDS):
        title_score = 0.0
    else:
        title_score = 0.3

    retrieval_match = len(skills_set & RETRIEVAL_SKILLS)
    embedding_match = len(skills_set & EMBEDDING_SKILLS)
    ranking_match = len(skills_set & RANKING_SKILLS)
    llm_match = len(skills_set & LLM_SKILLS)
    python_match = len(skills_set & PYTHON_SKILLS)

    skill_score = min(1.0, (
        min(retrieval_match, 3) * 0.20 +
        min(embedding_match, 2) * 0.15 +
        min(ranking_match, 2) * 0.15 +
        min(llm_match, 3) * 0.15 +
        min(python_match, 2) * 0.10
    ) / 0.75)

    if is_consulting_background(c):
        company_score = 0.0
    elif any(cf in company for cf in CONSULTING_FIRMS):
        company_score = 0.3
    else:
        company_score = 1.0

    relocate = signals.get("willing_to_relocate", False)
    in_preferred = any(loc in location for loc in PREFERRED_LOCATIONS)
    in_target = any(loc in location for loc in TARGET_LOCATIONS)

    if in_preferred:
        location_score = 1.0
    elif in_target:
        location_score = 0.85
    elif relocate:
        location_score = 0.70
    else:
        location_score = 0.2

    notice = signals.get("notice_period_days", 90)
    if notice <= 15:
        notice_score = 1.0
    elif notice <= 30:
        notice_score = 0.9
    elif notice <= 60:
        notice_score = 0.6
    elif notice <= 90:
        notice_score = 0.4
    else:
        notice_score = 0.1

    last_active = signals.get("last_active_date", "2020-01-01")
    active_score = recency_score(days_since(last_active))
    response_rate = signals.get("recruiter_response_rate", 0.0)
    interview_completion = signals.get("interview_completion_rate", 0.5)
    open_to_work = 1.0 if signals.get("open_to_work_flag", False) else 0.3
    profile_completeness = signals.get("profile_completeness_score", 50) / 100.0

    behavioral_score = (
        0.35 * active_score +
        0.30 * response_rate +
        0.15 * interview_completion +
        0.15 * open_to_work +
        0.05 * profile_completeness
    )

    return {
        "candidate_id": c["candidate_id"],
        "exp_score": exp_score,
        "title_score": title_score,
        "skill_score": skill_score,
        "company_score": company_score,
        "location_score": location_score,
        "notice_score": notice_score,
        "behavioral_score": behavioral_score,
        "honeypot": is_honeypot(c),
        "years_exp": years_exp,
        "title": p.get("current_title", ""),
        "company": p.get("current_company", ""),
        "location": p.get("location", ""),
        "country": p.get("country", ""),
        "response_rate": signals.get("recruiter_response_rate", 0.0),
        "last_active": last_active,
        "notice_days": notice,
        "open_to_work": signals.get("open_to_work_flag", False),
        "skills_preview": ", ".join(skills_list[:6]),
        "retrieval_match": retrieval_match,
        "embedding_match": embedding_match,
        "llm_match": llm_match,
        "willing_to_relocate": relocate,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default="data/candidates.jsonl")
    parser.add_argument("--out", default="artifacts/candidate_features.pkl")
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()

    Path("artifacts").mkdir(exist_ok=True)

    # ── Detect best device ────────────────────────────────────────────────────
    import torch
    if torch.backends.mps.is_available():
        device = "mps"
        print("✅ Using Mac M1/M2 GPU (MPS) — fast mode!")
    elif torch.cuda.is_available():
        device = "cuda"
        print("✅ Using CUDA GPU")
    else:
        device = "cpu"
        print("⚠️  Using CPU — will be slower")

    print(f"\n[1/4] Loading candidates from {args.candidates}...")
    candidates = []
    with open(args.candidates, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    print(f"      Loaded {len(candidates):,} candidates.")

    print(f"[2/4] Loading embedding model: {args.model}...")
    model = SentenceTransformer(args.model, device=device)

    print(f"[3/4] Embedding JD...")
    jd_embedding = model.encode(
        [JD_TEXT], show_progress_bar=False, normalize_embeddings=True
    )[0]

    print(f"[4/4] Extracting features + embeddings for all candidates...")
    all_features = []
    all_texts = []

    for c in tqdm(candidates, desc="Extracting features"):
        feat = extract_features(c)
        all_features.append(feat)
        all_texts.append(candidate_text_for_embedding(c))

    print(f"      Computing embeddings (batch_size={args.batch_size}, device={device})...")
    candidate_embeddings = model.encode(
        all_texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    print("      Computing semantic similarities...")
    semantic_scores = np.dot(candidate_embeddings, jd_embedding)

    for i, feat in enumerate(all_features):
        feat["semantic_score"] = float(semantic_scores[i])

    output = {
        "features": all_features,
        "jd_embedding": jd_embedding,
        "model_name": args.model,
        "generated_at": datetime.now().isoformat(),
    }

    print(f"\nSaving to {args.out}...")
    with open(args.out, "wb") as f:
        pickle.dump(output, f)

    print(f"\n✅ Done! {len(all_features):,} candidates processed.")
    print(f"   Artifact saved: {args.out}")


if __name__ == "__main__":
    main()
