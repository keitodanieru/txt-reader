# Document Q&A App

Allows users to upload documents (`.txt`, `.csv`, `.pdf`), automatically indexes them using local embeddings, and enables Q&A using Groq's Llama 3 model.

## Features
- **File Support**: PDF, TXT, CSV
- **Privacy**: Local embeddings (HuggingFace) + In-memory Vector Store (FAISS)
- **AI**: Powered by Groq (Llama 3) for fast, free inference

## Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/keitodanieru/txt-reader.git
   cd txt-reader
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # Mac/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up API Key**
   - Create a `.env` file in the root directory
   - Add your key: `GROQ_API_KEY=gsk_...`

## Running Locally

Run the app with Streamlit:
```bash
streamlit run app.py
```
The app will open in your browser at `http://localhost:8501`.
