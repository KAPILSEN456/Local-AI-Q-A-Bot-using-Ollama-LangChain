import os
import time
import gradio as gr
from langchain_community.document_loaders import TextLoader, PyPDFLoader, UnstructuredMarkdownLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain_community.embeddings import HuggingFaceEmbeddings

docs = []
chunks = []
db = None
chat_history = []
uploaded_files = set()  # Track uploaded file paths

PREFERRED_MODEL = "mistral"
FALLBACK_MODEL = "tinyllama"

def load_docs(filepaths):
    loaded = []
    unsupported = []
    for path in filepaths:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".pdf":
            loaded.extend(PyPDFLoader(path).load())
        elif ext == ".md":
            loaded.extend(UnstructuredMarkdownLoader(path).load())
        elif ext == ".txt":
            loaded.extend(TextLoader(path).load())
        else:
            unsupported.append(path)
    return loaded, unsupported

def ingest_files(files):
    global docs, chunks, db, uploaded_files
    try:
        if not files:
            return "No files uploaded."
        filepaths = [str(f) for f in files]
        new_filepaths = [fp for fp in filepaths if fp not in uploaded_files]
        if not new_filepaths:
            return "No new files to ingest. Already uploaded."
        new_docs, unsupported = load_docs(new_filepaths)
        if unsupported:
            return f"Unsupported file type(s): {', '.join(unsupported)}. Please upload PDF, TXT, or MD files only."
        docs.extend(new_docs)
        new_chunks = split_docs(new_docs)
        if not new_chunks:
            uploaded_files.update(new_filepaths)
            return (
                f"Uploaded {len(new_filepaths)} new file(s), but chunking failed. "
                "You can still ask questions from the whole document."
            )
        chunks.extend(new_chunks)
        db = create_vector_db(chunks)
        uploaded_files.update(new_filepaths)
        return f"Uploaded {len(new_filepaths)} new file(s). Vector DB size: {len(chunks)} chunks."
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"Error during ingestion: {e}"

def split_docs(docs, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)

def create_vector_db(chunks, persist_directory="chroma_db"):
    try:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        db = Chroma.from_documents(chunks, embeddings, persist_directory=persist_directory)
        db.persist()
        return db
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise RuntimeError(f"Vector DB creation failed: {e}")

def run_llm(prompt):
    """Try preferred model, fall back if memory error."""
    try:
        llm = Ollama(model=PREFERRED_MODEL, timeout=60)
        return llm(prompt), PREFERRED_MODEL
    except Exception as e:
        if "system memory" in str(e).lower():
            print(f"[WARN] {PREFERRED_MODEL} too large, falling back to {FALLBACK_MODEL}")
            llm = Ollama(model=FALLBACK_MODEL, timeout=60)
            return llm(prompt), FALLBACK_MODEL
        raise

def answer_query_gradio(query):
    global db, chat_history, docs, chunks
    try:
        if db is None or not chunks:
            if not docs:
                return "No documents ingested yet.", ""
            context = "\n".join([doc.page_content for doc in docs])
            prompt = f"Answer the following question using the context below. Cite sources if possible.\n\nContext:\n{context}\n\nQuestion: {query}"
            start = time.time()
            answer, used_model = run_llm(prompt)
            latency = time.time() - start
            chat_history.append({"question": query, "answer": answer, "latency": latency})
            return f"[Model: {used_model}]\n\n{answer}\n\nLatency: {latency:.2f}s", "Answered from full document (no chunks)."
        else:
            relevant_docs = db.similarity_search(query, k=4)
            context = "\n".join([doc.page_content for doc in relevant_docs])
            prompt = f"Answer the following question using the context below. Cite sources.\n\nContext:\n{context}\n\nQuestion: {query}"
            start = time.time()
            answer, used_model = run_llm(prompt)
            latency = time.time() - start
            chat_history.append({"question": query, "answer": answer, "latency": latency})
            cited_chunks = "\n".join([
                f"{i+1}. {doc.metadata.get('source', 'unknown')}: {doc.page_content[:100]}..."
                for i, doc in enumerate(relevant_docs)
            ])
            return f"[Model: {used_model}]\n\n{answer}\n\nLatency: {latency:.2f}s", cited_chunks
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"Error during answering: {e}", ""

with gr.Blocks() as demo:
    gr.Markdown("# Local RAG Q&A Bot")
    file_box = gr.File(label="Upload PDF/TXT/MD files", file_count="multiple")
    upload_btn = gr.Button("Ingest Files")
    upload_status = gr.Textbox(label="Upload Status")
    query = gr.Textbox(label="Ask a question")
    answer = gr.Textbox(label="Answer")
    cited = gr.Textbox(label="Cited Chunks")

    def handle_upload(files):
        return ingest_files(files)

    upload_btn.click(handle_upload, inputs=[file_box], outputs=[upload_status])
    query.submit(answer_query_gradio, inputs=[query], outputs=[answer, cited])

demo.launch()
