from typing import TypedDict, List, Dict
from job_matcher import match_resumes
from langgraph.graph import StateGraph

# -----------------------------
# Agent State
# -----------------------------


class AgentState(TypedDict):
    input: str
    conversation_history: List[str]
    job_description: str
    requirements: Dict
    candidates: List[Dict]
    shortlist: List[Dict]
    report: str


# -----------------------------
# Extract Requirements
# -----------------------------


def extract_requirements(jd):

    import re

    jd_lower = jd.lower()

    must_have = []
    nice_to_have = []

    keywords = [
        "python",
        "java",
        "react",
        "machine learning",
        "sql",
        "blockchain",
        "rust",
    ]

    for k in keywords:
        if k in jd_lower:
            must_have.append(k.lower())

    if "docker" in jd_lower:
        nice_to_have.append("Docker")

    exp_match = re.search(r"(\d+)\+?\s*years", jd_lower)
    exp = int(exp_match.group(1)) if exp_match else 0

    return {"must_have": must_have, "nice_to_have": nice_to_have, "experience": exp}


# -----------------------------
# Compare Candidates
# -----------------------------


def compare_candidates(candidates):

    if not candidates:
        return "No candidates available for comparison"

    top_candidates = candidates[:3]  # top 3

    if len(top_candidates) < 2:
        return "Not enough candidates to compare"

    response = ["\nCandidate Comparison:\n"]

    for idx, c in enumerate(top_candidates, start=1):

        name = c.get("candidate_name", "Unknown")
        score = c.get("final_score", c.get("match_score", 0))
        skills = c.get("matched_skills", "Not available")

        response.append(
            f"{idx}. {name}\n" f"   Score: {score}\n" f"   Skills: {skills}\n"
        )

    return "\n".join(response)


# -----------------------------
# Generate Interview Questions
# -----------------------------


def generate_interview_questions(candidate):

    skills = candidate.get("matched_skills", "")

    questions = []

    if "Python" in skills:
        questions.append("Explain Python multithreading")

    if "SQL" in skills:
        questions.append("How do you optimize SQL queries?")

    return questions or ["Explain your recent project"]


# -----------------------------
# Parse JD
# -----------------------------


def parse_jd(state):

    state["job_description"] = state["input"]

    state.setdefault("conversation_history", []).append(state["input"])

    return state


# -----------------------------
# Extract Requirement
# -----------------------------


def extract_requirements_node(state):

    req = extract_requirements(state["job_description"])

    print("DEBUG REQUIREMENTS:", req)  # ADD THIS

    state["requirements"] = req

    return state


# -----------------------------
# Multi Round
# -----------------------------


def multi_round_screening(candidates):

    if not candidates:
        return []

    # Round 1: Top 10
    top10 = candidates[:10]

    # Round 2: Filter meaningful candidates
    refined = [c for c in top10 if c.get("final_score", 0) >= 20]

    # Round 3: Final shortlist
    return refined[:5]


# -----------------------------
# Search Resumes
# -----------------------------


def search_resumes_node(state):

    try:
        results = match_resumes(state["job_description"])

        candidates = results.get("top_matches", [])

        if not candidates:
            state["candidates"] = []
            state["report"] = "No candidates found. Try refining the job description."
            return state

        state["candidates"] = candidates

    except Exception as e:
        state["candidates"] = []
        state["error"] = f"RAG failure: {str(e)}"

    return state


# -----------------------------
# Rank Candidates
# -----------------------------


def rank_candidates_node(state):

    candidates = state.get("candidates", [])
    req = state.get("requirements", {})

    if not candidates:
        state["shortlist"] = []
        return state

    ranked = []

    must_have = req.get("must_have", [])

    for c in candidates:

        skills_raw = c.get("matched_skills", "")

        if isinstance(skills_raw, list):
            skills = " ".join(skills_raw).lower()
        else:
            skills = str(skills_raw).lower()

        # MUST-HAVE FILTER
        if must_have:
            match_found = False

            for skill in must_have:
                if skill in skills:
                    match_found = True
                    break

            if not match_found:
                continue

        base_score = c.get("match_score", 0)

        bonus = 0
        for skill in must_have:
            if skill.lower() in skills:
                bonus += 10

        final_score = base_score + bonus

        ranked.append({**c, "final_score": final_score})

    ranked = sorted(ranked, key=lambda x: x["final_score"], reverse=True)

    state["shortlist"] = multi_round_screening(ranked)

    return state


# -----------------------------
# Generate Report
# -----------------------------


def generate_report_node(state):

    shortlist = state.get("shortlist", [])

    if not shortlist:
        state["report"] = (
            "No suitable candidates found.\n" "Try adjusting skills or requirements."
        )
        return state

    report_lines = []

    for idx, c in enumerate(shortlist, start=1):

        name = c.get("candidate_name", "Unknown")
        score = c.get("final_score", 0)
        skills = c.get("matched_skills", "Not available")

        report_lines.append(
            f"{idx}. {name}\n"
            f"   Score: {score}\n"
            f"   Skills: {skills}\n"
            f"   Reason: Matches job requirements\n"
        )

    state["report"] = "\n".join(report_lines)

    return state


# -----------------------------
# Feedback
# -----------------------------


def feedback_node(state):
    return state


# -----------------------------
# Handle User Query
# -----------------------------


def handle_user_query(query, state, app):

    query_lower = query.lower()

    if "compare" in query_lower:

        if "top 3" in query_lower or "three" in query_lower:
            return compare_candidates(state.get("shortlist", []))

        return compare_candidates(state.get("shortlist", []))

    if "why" in query_lower:
        return "Candidates are ranked based on semantic match, skills overlap, and experience."

    if "questions" in query_lower:
        if state.get("shortlist"):
            return generate_interview_questions(state["shortlist"][0])
        return "No candidates available"

    new_state = {
        "input": query,
        "conversation_history": state.get("conversation_history", []) + [query],
    }

    result = app.invoke(new_state)

    state.clear()
    state.update(result)

    return result.get("report", "No response")


# -----------------------------
# Build Graph
# -----------------------------


def build_graph():

    graph = StateGraph(AgentState)

    graph.add_node("parse_jd", parse_jd)
    graph.add_node("extract_requirements", extract_requirements_node)
    graph.add_node("search_resumes", search_resumes_node)
    graph.add_node("rank_candidates", rank_candidates_node)
    graph.add_node("generate_report", generate_report_node)
    graph.add_node("feedback", feedback_node)

    graph.set_entry_point("parse_jd")

    graph.add_edge("parse_jd", "extract_requirements")
    graph.add_edge("extract_requirements", "search_resumes")
    graph.add_edge("search_resumes", "rank_candidates")
    graph.add_edge("rank_candidates", "generate_report")
    graph.add_edge("generate_report", "feedback")

    graph.set_finish_point("feedback")

    return graph.compile()


# -----------------------------
# Main
# -----------------------------

if __name__ == "__main__":

    app = build_graph()

    state = {"conversation_history": []}

    print("AI Hiring Assistant Ready (type 'exit' to quit)")

    while True:

        query = input("\nAsk: ")

        if query.lower() == "exit":
            break

        response = handle_user_query(query, state, app)

        print("\nResponse:\n")
        print(response)
