from flask import Flask, render_template, request, jsonify
import os
import PyPDF2
import faiss
import numpy as np
import pdfplumber
from sentence_transformers import SentenceTransformer

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Store text and vectors
pdf_texts = []
pdf_vectors = None

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload_file():
    global pdf_texts, pdf_vectors
    if "file" not in request.files:
        return jsonify({"message": "No file uploaded"}), 400
    
    file = request.files["file"]
    if not file.filename.endswith(".pdf"):
        return jsonify({"message": "Only PDF files allowed!"}), 400

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    # Extract text
    reader = PyPDF2.PdfReader(path)
    text = " ".join([page.extract_text() or "" for page in reader.pages])

    pdf_texts = text.split(". ")
    embeddings = model.encode(pdf_texts)
    pdf_vectors = faiss.IndexFlatL2(embeddings.shape[1])
    pdf_vectors.add(np.array(embeddings).astype("float32"))

    preview = text[:800] + "..." if len(text) > 800 else text
    return jsonify({"message": "✅ File uploaded successfully!", "preview": preview})

@app.route("/chat", methods=["POST"])
def chat():
    global pdf_vectors, pdf_texts
    if pdf_vectors is None:
        return jsonify({"reply": "Please upload a PDF first!"})
    
    data = request.get_json()
    query = data.get("message", "")
    if not query:
        return jsonify({"reply": "Please enter a question."})

    q_embed = model.encode([query])
    D, I = pdf_vectors.search(np.array(q_embed).astype("float32"), 5)  # top 5
    context = " ".join([pdf_texts[i] for i in I[0]])

    # Use a light summarization using embeddings (semantic compression)
    response = f"Based on the document, here’s what I found:\n\n{context[:700]}..."
    return jsonify({"reply": response})


if __name__ == "__main__":
    app.run(debug=True)
