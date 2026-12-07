import os
import time
from PyPDF2 import PdfReader
import google.generativeai as genai
from chromadb import Documents, EmbeddingFunction, Embeddings
import chromadb
#import docx


def _load_api_key():
    """Read the key from the environment or .streamlit/secrets.toml (never hard-code it)."""
    if os.environ.get("GOOGLE_API_KEY"):
        return os.environ["GOOGLE_API_KEY"]
    try:
        import tomllib
        with open(os.path.join(".streamlit", "secrets.toml"), "rb") as f:
            return tomllib.load(f)["GOOGLE_API_KEY"]
    except (FileNotFoundError, KeyError):
        raise RuntimeError("Set GOOGLE_API_KEY as an environment variable or in .streamlit/secrets.toml")

GOOGLE_API_KEY = _load_api_key()
directory = "data"
DB_PATH = "db"

genai.configure(api_key=GOOGLE_API_KEY)
       
def process_pdf_file(filepath):
    """Extract text from a single PDF file."""
    pdf_reader = PdfReader(filepath)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text
 
def split_text(text, size=3000, overlap=300):
    """Split text into overlapping chunks small enough for the embedding model."""
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks

def process_directory(directory_path):
    """Process all PDF files in the directory and split their text into chunks."""
    all_chunks = []
    ids = []
    data = {}
    for filename in os.listdir(directory_path):
        if os.path.isfile(os.path.join(directory_path, filename)):
            if filename.lower().endswith('.pdf'):
                print(f"===== Processing {filename} =====")
                filepath = os.path.join(directory_path, filename)
                text = process_pdf_file(filepath)
                if("Sample Backend Service" in filename):
                  print(text)
                for i, chunk in enumerate(split_text(text)):
                    all_chunks.append(chunk)
                    ids.append(f"{filename}#{i}")
    data['documents'] = all_chunks
    data['ids'] = ids
    return data

    
class GeminiEmbeddingFunction(EmbeddingFunction):

    def __call__(self, input: Documents) -> Embeddings:
        gemini_api_key = GOOGLE_API_KEY
        if not gemini_api_key:
            raise ValueError(
                "Gemini API Key not provided. Please provide GEMINI_API_KEY as an environment variable")
        genai.configure(api_key=gemini_api_key)
        model = "models/gemini-embedding-001"
        title = "Custom query"
        return genai.embed_content(model=model,
                                   content=input,
                                   task_type="retrieval_document",
                                   title=title)["embedding"]
def create_chroma_db(data, path, name):

    chroma_client = chromadb.PersistentClient(path=path)
    db = chroma_client.create_collection(
        name=name, embedding_function=GeminiEmbeddingFunction())
    batch = 10
    for i in range(0, len(data['ids']), batch):
        for attempt in range(5):
            try:
                db.add(documents=data['documents'][i:i + batch], ids=data['ids'][i:i + batch])
                break
            except Exception as e:
                if attempt == 4:
                    raise
                print(f"Retrying batch {i}: {e}")
                time.sleep(30)
        print(f"Embedded {min(i + batch, len(data['ids']))}/{len(data['ids'])}")
        time.sleep(25)  # stay under the free-tier 30K tokens/minute limit

    return db, name

if __name__ == "__main__":

    data = process_directory(directory_path=directory)
    # chunks = get_text_chunks(text)
    create_chroma_db(data=data, path=DB_PATH , name="rag")
    print("\nDone")