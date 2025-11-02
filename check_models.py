import google.generativeai as genai

# Replace this with your API key directly (or use .env)
genai.configure(api_key="AIzaSyBFREhG9SbNtR3bP7TOAf-cCfq7gwqkfgI")

print("Available Gemini Models:")
for m in genai.list_models():
    print("-", m.name)
