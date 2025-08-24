# Local RAG Q&A Bot

A local Retrieval-Augmented Generation (RAG) chatbot using Ollama, LangChain, and ChromaDB.  
Ask questions based on your uploaded documents (PDF, TXT, MD) entirely offline.

## Features

- Upload PDF, TXT, or Markdown files
- Ask questions and get cited answers
- View relevant context chunks
- Runs locally with Ollama and ChromaDB
- Gradio web interface

## Setup

1. **Install Ollama and download a model (e.g., mistral):**
   ```
   https://ollama.com/download
   ollama pull mistral
   ollama serve
   ```

2. **Clone this repo and install Python dependencies:**
   ```
   pip install -r requirements.txt
   ```

3. **Run the app:**
   ```
   python main.py
   ```

4. **Open the Gradio link in your browser.**

## Usage

- Click "Upload" to add PDF/TXT/MD files.
- Click "Ingest Files" to process and store them.
- Ask questions in the textbox.
- View cited context and answer latency.

## Sample Test Queries

- "Summarize the main points from the uploaded document."
- "What is the definition of [term] according to the file?"
- "List any recommendations mentioned."
- "Who are the authors?"

## Limitations

- Only supports PDF, TXT, and Markdown files.
- Requires Ollama running locally.
- No advanced chat memory (can be added).
- Duplicate file uploads are ignored.

## Improvements

- Add chat history/memory.
- Support switching between local models.
- Enable dynamic ingestion of new files during chat.

## License

MIT
