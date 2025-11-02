from flask import Flask, request, jsonify, render_template
import google.generativeai as genai
from dotenv import load_dotenv
import fitz  # PyMuPDF
import os

load_dotenv()
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"

# Configure Gemini
genai.configure(api_key=os.getenv("AIzaSyBFREhG9SbNtR3bP7TOAf-cCfq7gwqkfgI"))
model = genai.GenerativeModel("models/gemini-2.5-flash")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload_pdf():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    text = extract_text_from_pdf(filepath)
    print("\n🧾 Extracted Text:\n", text[:1000])  # preview first 1000 chars in console

    return jsonify({
        "message": "PDF uploaded successfully",
        "filename": file.filename,
        "preview": text[:500]  # send preview to frontend
    })

def extract_text_from_pdf(path):
    text = ""
    with fitz.open(path) as pdf:
        for page in pdf:
            text += page.get_text()
    return text

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json.get("message")
    if not user_input:
        return jsonify({"error": "Message missing"}), 400

    try:
        response = model.generate_content(user_input)
        return jsonify({"reply": response.text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    os.makedirs("uploads", exist_ok=True)
    app.run(debug=True)
