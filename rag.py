from pypdf import PdfReader
import numpy as np
from sentence_transformers import SentenceTransformer
from llm import build_prompt, generate


def load_pdf(path, start_page=0):
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        if i < start_page:
            continue
        pages.append((i + 1, page.extract_text() or ""))
    return pages


def chunk_text(text, chunk_size=200, overlap=40):
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_size])
        chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


def build_records(pages, source, chunk_size=200, overlap=40):
    records = []
    for page_num, text in pages:
        for chunk in chunk_text(text, chunk_size, overlap):
            records.append({"text": chunk, "page": page_num, "source": source})
    return records


PDF_PATH = "YOUR_FILE _PATH"
pages = load_pdf(PDF_PATH)
records = build_records(pages, source=PDF_PATH)
texts = [r["text"] for r in records]
print(len(records), "chunks")

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(texts, normalize_embeddings=True)


def retrieve(question, top_k=3):
    q_vec = model.encode(question, normalize_embeddings=True)
    scores = embeddings @ q_vec
    top_ids = np.argsort(scores)[::-1][:top_k]
    return [(records[i], scores[i]) for i in top_ids]


THRESHOLD = 0.3


def ask(question, top_k=3):
    retrieved = retrieve(question, top_k)
    best_score = retrieved[0][1]
    if best_score < THRESHOLD:
        return "I don't know based on the provided material.", retrieved
    prompt = build_prompt(question, retrieved)
    answer = generate(prompt)
    return answer, retrieved


while True:
    question = input("\nAsk a question (or 'quit'): ")
    if question.strip().lower() == "quit":
        break
    answer, retrieved = ask(question)
    print("\nAnswer:", answer)
    print("\nSources used:")
    for r, score in retrieved:
        print(f"  [{score:.2f}] {r['source']} p.{r['page']}: {r['text'][:80]}...")