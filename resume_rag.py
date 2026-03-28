import os
import re
from tqdm import tqdm

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document as LCDocument
from docx import Document as DocxDocument


from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


RESUME_FOLDER = "resumes"
VECTOR_DB_DIR = "vector_db"


# -----------------------------
# Resume Loader
# -----------------------------


def load_resume(path):

    try:
        if path.endswith(".pdf"):
            loader = PyPDFLoader(path)

        elif path.endswith(".txt"):
            loader = TextLoader(path)

        elif path.endswith(".docx"):

            doc = DocxDocument(path)

            text = "\n".join([para.text for para in doc.paragraphs])

            return [LCDocument(page_content=text)]

        else:
            return []

        return loader.load()

    except Exception as e:
        print(f"Skipping file {path}: {e}")
        return []


# -----------------------------
# Metadata Extraction
# -----------------------------


def extract_metadata(text):

    name_match = re.search(r"Name[:\- ]+(.*)|#\s*(.*)", text)
    name = "Unknown"

    if name_match:
        name = (name_match.group(1) or name_match.group(2) or "Unknown").strip()

    skills = re.findall(
        r"Python|Java|SQL|Machine Learning|Spring Boot|Django|Pandas|Docker|Kubernetes",
        text,
        re.IGNORECASE,
    )

    # Ensure skills are unique
    skills = list(set(skills))

    # If no skills found
    if not skills:
        skills = ["Unknown"]

    exp_match = re.search(r"(\d+)\+?\s+years", text)
    experience = int(exp_match.group(1)) if exp_match else 0

    edu_match = re.search(r"B\.Tech|M\.Tech|BSc|MSc", text)
    education = edu_match.group(0) if edu_match else "Unknown"

    return {
        "name": name,
        "skills": ", ".join(skills),  # convert list → string
        "experience": experience,
        "education": education,
    }


# -----------------------------
# Chunking
# -----------------------------


def chunk_documents(documents):

    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)

    return splitter.split_documents(documents)


# -----------------------------
# Build Vector Database
# -----------------------------


def build_vector_db():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    all_chunks = []

    for file in tqdm(os.listdir(RESUME_FOLDER)):

        path = os.path.join(RESUME_FOLDER, file)

        print("Processing:", path)

        docs = load_resume(path)

        if not docs:
            print(f"No content loaded for {file}")
            continue

        text = docs[0].page_content

        metadata = extract_metadata(text)

        chunks = chunk_documents(docs)

        for c in chunks:

            c.metadata.update(metadata)

            c.metadata["source"] = path

            all_chunks.append(c)

    print("Total chunks created:", len(all_chunks))

    vectordb = Chroma.from_documents(
        documents=all_chunks, embedding=embeddings, persist_directory=VECTOR_DB_DIR
    )

    print("Vector DB created successfully!")


if __name__ == "__main__":

    build_vector_db()
