🤖 AI Resume Matching Agent (RAG + LangGraph)
📌 Overview

This project is an AI-powered hiring assistant that uses Retrieval-Augmented Generation (RAG) and LangGraph-based agent architecture to intelligently match resumes with job descriptions.

The system processes resumes, builds a vector database, and allows users to query candidates using natural language. It supports semantic search, multi-round screening, explainability, and interactive comparison of candidates.

🚀 Features
🔹 Resume Processing
Supports PDF, DOCX, TXT
Extracts:
Name
Skills
Experience
Education
Intelligent document chunking
🔹 RAG System
Embedding using HuggingFace (MiniLM)
Vector database using ChromaDB
Semantic + keyword-based retrieval
🔹 Job Matching Engine
Accepts job description input
Retrieves Top-K candidates
Hybrid search (semantic + keyword filtering)
Scores candidates (0–100 scale)
Provides reasoning and excerpts
🔹 Agent Architecture (LangGraph)

Workflow:

START → Parse JD → Extract Requirements → Search Resumes
→ Rank Candidates → Generate Report → Feedback → END
🔹 Advanced Capabilities
✅ Multi-Round Screening
Round 1: Top 10 candidates
Round 2: Filter based on score
Round 3: Final shortlist (Top 5)
✅ Explainability
Why candidate ranked higher
Skill-based reasoning
Relevant resume excerpts
✅ Candidate Comparison
Compare top 3 candidates side-by-side
Shows:
Score
Skills
Ranking
✅ Conversational Interface

Supports queries like:

“Find Python backend developers”
“Compare top 3 candidates”
“Why is first candidate better?”
“Generate interview questions”
📂 Project Structure
resume_agentic_profile_matching/
│
├── resumes/                  # Dataset (30+ resumes)
├── vector_db/                # Chroma DB storage
│
├── resume_rag.py            # RAG pipeline (chunking + embeddings)
├── job_matcher.py           # Semantic search + scoring
├── matching_agent.py        # LangGraph agent
│
├── rag_experiments.ipynb    # Experiments & analysis
├── requirements.txt         # Dependencies
└── README.md
⚙️ Installation
1. Clone the repository
git clone <your-repo-url>
cd resume_agentic_profile_matching
2. Install dependencies
pip install -r requirements.txt
3. (Optional) Set HuggingFace Token
set HF_TOKEN=your_token
▶️ How to Run
Step 1: Build Vector Database
python resume_rag.py
Step 2: Start AI Agent
python matching_agent.py
💡 Example Queries
Python developer with machine learning
Compare top 3 candidates
Why is the first candidate ranked higher?
Generate interview questions
📊 Sample Output
1. Rahul Kumar
   Score: 45
   Skills: Python, SQL
   Reason: Matched skills: Python, SQL

2. Aman Verma
   Score: 50
   Skills: Python, Machine Learning
   Reason: Matched skills: Python, Machine Learning
🧠 Key Concepts Used
Retrieval-Augmented Generation (RAG)
Vector Databases (ChromaDB)
Embeddings (HuggingFace Transformers)
Agent Workflows (LangGraph)
Semantic Search
Hybrid Filtering (Keyword + Embedding)
📈 Performance Metrics
Retrieval Accuracy: Based on skill matching
Latency: Depends on embedding + DB lookup (~milliseconds)
Chunk Efficiency: Optimized using intelligent splitting
⚠️ Design Decisions
Enforced must-have filtering to avoid irrelevant results
Used multi-round screening for better ranking
Implemented stateless execution per query to avoid data leakage
Maintained conversation history separately
🎥 Demo Video

The demo demonstrates:

Resume search
Candidate ranking
Comparison of top 3 candidates
Explainability
Interview question generation
🚀 Future Enhancements
OpenAI/GPT integration for better reasoning
Streamlit UI for visualization
Resume upload API
Advanced scoring models
👨‍💻 Author

Rishabh Jaiswal

⭐ Final Note

This project simulates a real-world AI hiring system (ATS) combining:

RAG (retrieval)
Agent-based decision making
Explainable AI