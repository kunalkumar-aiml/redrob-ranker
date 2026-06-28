"""
rank.py — THE submission script.
Runs in ≤5 minutes, CPU only, no network, ≤16GB RAM.

Usage:
    python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv

Requires precomputed artifacts from precompute.py in ./artifacts/
"""

import json
import pickle
import argparse
import math
import csv
from datetime import datetime, date
from pathlib import Path

import numpy as np

# ─────────────────────────────────────────
# SCORING WEIGHTS  (tunable)
# ─────────────────────────────────────────
WEIGHTS = {
    "semantic":    0.30,   # embedding cosine similarity to JD
    "skill":       0.22,   # retrieval/embedding/LLM skill match
    "title":       0.12,   # title relevance
    "exp":         0.10,   # years of experience band
    "company":     0.08,   # product vs consulting company
    "behavioral":  0.12,   # platform activity signals
    "location":    0.06,   # location fit
}
# Weights must sum to 1.0
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-6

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
    "staff engineer", "founding engineer",
}
BAD_TITLES = [
    "marketing", "sales", "accountant", "civil engineer", "mechanical engineer",
    "hr manager", "operations manager", "customer support", "graphic designer",
    "content writer", "business analyst", "project manager", "recruiter",
]
TARGET_LOCATIONS = {
    "pune", "noida", "delhi", "new delhi", "gurgaon", "gurugram",
    "hyderabad", "mumbai", "bangalore", "bengaluru",
}
PREFERRED_LOCS = {"pune", "noida", "delhi", "new delhi", "gurgaon", "gurugram"}


def days_since(date_str):
    try:
        d = datetime.strptime(date_str, "%Y-%m-%d").date()
        return (TODAY - d).days
    except:
        return 999


def recency_score(days):
    return math.exp(-days / 60.0)


def is_consulting_only(career_history):
    if not career_history:
        return False
    n_consulting = sum(
        1 for j in career_history
        if any(cf in j.get("company", "").lower() for cf in CONSULTING_FIRMS)
    )
    return n_consulting == len(career_history)


def is_honeypot(c):
    p = c.get("profile", {})
    years_exp = p.get("years_of_experience", 0)
    skills = c.get("skills", [])

    # impossible timeline
    for job in c.get("career_history", []):
        if job.get("is_current") and job.get("start_date"):
            try:
                start = datetime.strptime(job["start_date"], "%Y-%m-%d").date()
                company_age_yr = (TODAY - start).days / 365
                if years_exp > 10 and company_age_yr < 3:
                    return True
            except:
                pass

    # expert with 0 duration
    expert_zero = sum(1 for s in skills
                      if s.get("proficiency") == "expert" and s.get("duration_months", 1) == 0)
    if expert_zero >= 5:
        return True

    # title/skill mismatch
    title = p.get("current_title", "").lower()
    if any(b in title for b in ["marketing manager", "hr manager", "accountant", "content writer"]):
        sk_set = {s["name"].lower() for s in skills}
        ai_skills = len(sk_set & (RETRIEVAL_SKILLS | EMBEDDING_SKILLS | LLM_SKILLS))
        if ai_skills >= 8:
            return True

    return False


def score_candidate(c, semantic_sim):
    """Full scoring pipeline for one candidate."""
    p = c.get("profile", {})
    signals = c.get("redrob_signals", {})
    skills_list = [s["name"].lower() for s in c.get("skills", [])]
    sk = set(skills_list)
    title = p.get("current_title", "").lower()
    company = p.get("current_company", "").lower()
    location = (p.get("location", "") + " " + p.get("country", "")).lower()
    years_exp = p.get("years_of_experience", 0)
    career = c.get("career_history", [])

    # ── honeypot check ────────────────────────────────────────────────────────
    if is_honeypot(c):
        return 0.001

    # ── exp score ─────────────────────────────────────────────────────────────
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

    # ── title score ───────────────────────────────────────────────────────────
    if any(gt in title for gt in GOOD_TITLES):
        title_s = 1.0
    elif "engineer" in title or "scientist" in title:
        title_s = 0.55
    elif any(b in title for b in BAD_TITLES):
        title_s = 0.0
    else:
        title_s = 0.25

    # ── skill score ───────────────────────────────────────────────────────────
    r = min(len(sk & RETRIEVAL_SKILLS), 3) * 0.20
    e = min(len(sk & EMBEDDING_SKILLS), 2) * 0.15
    rk = min(len(sk & RANKING_SKILLS), 2) * 0.15
    l = min(len(sk & LLM_SKILLS), 3) * 0.15
    py = min(len(sk & PYTHON_SKILLS), 2) * 0.10
    skill_s = min(1.0, (r + e + rk + l + py) / 0.65)

    # ── company score ─────────────────────────────────────────────────────────
    if is_consulting_only(career):
        company_s = 0.0
    elif any(cf in company for cf in CONSULTING_FIRMS):
        company_s = 0.3
    else:
        company_s = 1.0

    # ── behavioral score ──────────────────────────────────────────────────────
    last_active = signals.get("last_active_date", "2020-01-01")
    active_s = recency_score(days_since(last_active))
    resp_rate = signals.get("recruiter_response_rate", 0.0)
    interview_cr = signals.get("interview_completion_rate", 0.5)
    open_work = 1.0 if signals.get("open_to_work_flag", False) else 0.3
    profile_comp = signals.get("profile_completeness_score", 50) / 100.0

    behavioral_s = (
        0.35 * active_s +
        0.30 * resp_rate +
        0.15 * interview_cr +
        0.15 * open_work +
        0.05 * profile_comp
    )

    # ── location score ────────────────────────────────────────────────────────
    relocate = signals.get("willing_to_relocate", False)
    if any(l in location for l in PREFERRED_LOCS):
        loc_s = 1.0
    elif any(l in location for l in TARGET_LOCATIONS):
        loc_s = 0.85
    elif relocate:
        loc_s = 0.7
    else:
        loc_s = 0.2

    # ── final composite ───────────────────────────────────────────────────────
    score = (
        WEIGHTS["semantic"]   * semantic_sim +
        WEIGHTS["skill"]      * skill_s +
        WEIGHTS["title"]      * title_s +
        WEIGHTS["exp"]        * exp_s +
        WEIGHTS["company"]    * company_s +
        WEIGHTS["behavioral"] * behavioral_s +
        WEIGHTS["location"]   * loc_s
    )

    # CV/speech-only penalty (no NLP/retrieval)
    cv_skills = {"computer vision", "image classification", "object detection",
                 "speech recognition", "tts", "asr"}
    if len(sk & cv_skills) >= 3 and len(sk & (RETRIEVAL_SKILLS | EMBEDDING_SKILLS)) == 0:
        score *= 0.7

    return float(score)


def build_reasoning(c, score, rank):
    """Generate honest, specific reasoning for each candidate."""
    p = c.get("profile", {})
    signals = c.get("redrob_signals", {})
    title = p.get("current_title", "")
    years = p.get("years_of_experience", 0)
    company = p.get("current_company", "")
    location = p.get("location", "")
    skills_list = [s["name"] for s in c.get("skills", [])]
    sk_lower = {s.lower() for s in skills_list}

    # pick notable positive skills
    pos_skills = [s for s in skills_list
                  if s.lower() in (RETRIEVAL_SKILLS | EMBEDDING_SKILLS | RANKING_SKILLS | LLM_SKILLS)][:3]

    last_active = signals.get("last_active_date", "")
    days = days_since(last_active)
    resp = signals.get("recruiter_response_rate", 0)
    notice = signals.get("notice_period_days", 90)
    open_w = signals.get("open_to_work_flag", False)
    relocate = signals.get("willing_to_relocate", False)

    parts = []

    # Core qualification sentence
    if pos_skills:
        parts.append(
            f"{title} with {years:.1f} yrs exp at {company}; "
            f"relevant stack: {', '.join(pos_skills)}."
        )
    else:
        parts.append(f"{title} with {years:.1f} yrs exp at {company}.")

    # Behavioral / availability note
    concerns = []
    positives = []

    if days < 14:
        positives.append("active in last 2 weeks")
    elif days < 30:
        positives.append("active this month")
    elif days > 120:
        concerns.append(f"last active {days} days ago")

    if resp >= 0.7:
        positives.append(f"high response rate ({resp:.0%})")
    elif resp < 0.3:
        concerns.append(f"low response rate ({resp:.0%})")

    if notice <= 30:
        positives.append(f"notice ≤30 days")
    elif notice > 90:
        concerns.append(f"notice period {notice} days")

    if open_w:
        positives.append("open to work")

    if relocate and location not in ["Pune", "Noida", "Gurgaon", "Hyderabad", "Mumbai"]:
        positives.append("willing to relocate")

    # Build second sentence
    if rank <= 20:
        if positives:
            parts.append("Strong engagement: " + ", ".join(positives) + ".")
        if concerns:
            parts.append(f"Note: {'; '.join(concerns)}.")
    elif rank <= 60:
        if concerns:
            parts.append(f"Concern: {'; '.join(concerns)}.")
        elif positives:
            parts.append("; ".join(positives).capitalize() + ".")
    else:
        parts.append(
            f"Partial fit — included as border-line candidate; "
            + (f"concern: {'; '.join(concerns)}." if concerns else "limited core retrieval experience.")
        )

    return " ".join(parts)[:300]


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default="data/candidates.jsonl")
    parser.add_argument("--artifacts", default="artifacts/candidate_features.pkl")
    parser.add_argument("--out", default="submission.csv")
    args = parser.parse_args()

    import time
    t0 = time.time()

    print("[1/4] Loading precomputed features...")
    with open(args.artifacts, "rb") as f:
        data = pickle.load(f)
    features = {feat["candidate_id"]: feat for feat in data["features"]}
    print(f"      Loaded features for {len(features):,} candidates.")

    print("[2/4] Loading candidate records...")
    candidates = {}
    with open(args.candidates, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                c = json.loads(line)
                candidates[c["candidate_id"]] = c
    print(f"      Loaded {len(candidates):,} candidates.")

    print("[3/4] Scoring all candidates...")
    results = []
    for cid, feat in features.items():
        c = candidates.get(cid)
        if c is None:
            continue
        semantic_sim = feat.get("semantic_score", 0.0)
        score = score_candidate(c, semantic_sim)
        results.append((cid, score, c))

    # Sort descending by score
    results.sort(key=lambda x: (-x[1], x[0]))
    top100 = results[:100]

    print("[4/4] Writing submission CSV...")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, (cid, score, c) in enumerate(top100, 1):
            reasoning = build_reasoning(c, score, rank)
            writer.writerow([cid, rank, f"{score:.4f}", reasoning])

    elapsed = time.time() - t0
    print(f"\n✅ Done in {elapsed:.1f}s — submission written to: {args.out}")
    print(f"   Top candidate: {top100[0][0]} (score={top100[0][1]:.4f})")
    print(f"   Bottom score: {top100[-1][1]:.4f}")


if __name__ == "__main__":
    main()
