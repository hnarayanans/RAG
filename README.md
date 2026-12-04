# PDF Retrieval-Augmented Generation (RAG)

A simple command-line RAG application that answers questions using the text in a local PDF. It retrieves the most relevant PDF chunks with sentence embeddings, then sends those chunks and the question to a Groq-hosted LLM.

![RAG stages](Stages.png)

## Features

- Extracts text from PDF pages
- Splits text into overlapping chunks
- Creates embeddings with `all-MiniLM-L6-v2`
- Uses cosine similarity through NumPy to retrieve the top matching chunks
- Returns an answer with source filename and page number
- Avoids answering when retrieval similarity falls below a threshold

## How It Works

1. `rag.py` reads `M1.pdf` and extracts each page.
2. Page text is split into 200-word chunks with 40-word overlap.
3. The text chunks are converted into normalized embeddings.
4. The question is embedded and compared with the document chunks.
5. The top three chunks are sent to Groq as context.
6. The LLM answers only from the supplied context and lists its sources.

## Project Structure

```text
.
├── llm.py       # Groq client and prompt construction
├── rag.py       # PDF loading, chunking, retrieval, and CLI loop

```

## Requirements

- Python 3.10 or newer
- A Groq API key
- Internet access for the first embedding-model download and Groq requests

Main packages:

- `groq`
- `python-dotenv`
- `pypdf`
- `numpy`
- `sentence-transformers`

## Installation

Clone the repository and create a virtual environment:

```bash
git clone <your-repository-url>
cd RAG

python -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install groq python-dotenv pypdf numpy sentence-transformers
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

## Configuration

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

Do not commit this file or share its contents. Make sure `.env` is included in `.gitignore`.

You can create an API key from the Groq Console.

## Usage

Run the application from the project root:

```bash
python rag.py
```

Example:

```text
Ask a question (or 'quit'): Which one is simpler, Cortex M23 or Cortex M33?

Answer: <answer based on M1.pdf>

Sources used:
  [0.81] M1.pdf p.12: ...
```

Enter `quit` to stop the program.

## Configuration Values

The following values can be changed in [rag.py](rag.py):

| Setting | Default | Purpose |
| --- | --- | --- |
| `PDF_PATH` | `M1.pdf` | PDF source document |
| `chunk_size` | `200` | Words per text chunk |
| `overlap` | `40` | Overlapping words between chunks |
| `top_k` | `3` | Number of chunks retrieved |
| `THRESHOLD` | `0.3` | Minimum similarity required to answer |

The generation model is configured in [llm.py](llm.py):

```python
MODEL = "openai/gpt-oss-120b"
```

## Testing the Setup

Verify that the Groq client is configured by running:

```bash
python llm.py
```

This should print a short greeting.

## Limitations

- The implementation uses a single PDF and loads the full embedding index into memory.
- PDF text extraction may not work reliably for scanned or image-only PDFs.
- Retrieval quality depends on the embedding model and chunking strategy.
- Similarity does not guarantee that retrieved context contains the answer.
- The app is interactive and has no web interface or persistent vector database.

## Possible Improvements

- Accept PDFs through command-line arguments or a web interface
- Add persistent vector storage such as Chroma or FAISS
- Support multiple PDF files
- Improve chunking with page or semantic boundaries
- Add a test suite for retrieval and answer behavior
- Build a Streamlit or FastAPI frontend

## License

Add a license for this project before publishing it publicly.
