"""Lists the Gemini models your key can use. Run: uv run python experiments/g3b_list_models.py"""
import os

from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
for m in client.models.list():
    print(m.name, getattr(m, "supported_actions", ""))