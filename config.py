"""Settings shared by every module."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# The free tier allows only 20 requests per day on gemini-3.8-flash, too few for
# an agent, so the default is the lighter model. Set the GEMINI_MODEL environment
# variable to try another model without editing the code.
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
