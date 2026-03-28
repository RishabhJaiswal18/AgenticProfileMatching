import json
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


VECTOR_DB_DIR = "vector_db"


def load_vector_db():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return Chroma(persist_directory=VECTOR_DB_DIR, embedding_function=embeddings)


# -----------------------------
# Hybrid Search
# -----------------------------


def hybrid_search(vectordb, job_description, k=20):

    docs = vectordb.similarity_search(job_description, k=k)

    return docs


# -----------------------------
# Match Scoring
# -----------------------------


def compute_score(resume_text, jd):

    score = 0

    skills = ["Python", "Java", "SQL", "Machine Learning", "Spring Boot"]

    for s in skills:

        if s.lower() in resume_text.lower() and s.lower() in jd.lower():
            score += 25

    # Experience boost
    if "years" in resume_text.lower():
        score += 10

    return min(score, 100)


# -----------------------------
# Job Matcher
# -----------------------------


def match_resumes(job_description):

    vectordb = load_vector_db()

    docs = hybrid_search(vectordb, job_description)

    seen = set()

    results = []

    for d in docs:

        resume_path = d.metadata.get("source")

        if resume_path in seen:
            continue

        seen.add(resume_path)

        score = compute_score(d.page_content, job_description)

        results.append(
            {
                "candidate_name": d.metadata.get("name"),
                "resume_path": resume_path,
                "match_score": score,
                "matched_skills": d.metadata.get("skills"),
                "relevant_excerpts": d.page_content[:200],
                "reasoning": "Skills overlap with job description",
            }
        )

    return {"job_description": job_description, "top_matches": results}


if __name__ == "__main__":

    jd_input = input("Enter Job Description:\n")

    jd = f"""
    Looking for candidate with skills and experience:
    {jd_input}

    Focus on skills like Python, backend, APIs, databases.
    """
    result = match_resumes(jd)

    print(json.dumps(result, indent=2))
