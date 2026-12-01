"""Backend Package Root for ResearchFlow-AI.

Automatically loads environment variables from backend/.env.
"""

from pathlib import Path
from dotenv import load_dotenv

# Load backend/.env automatically on package import
env_path = Path(__file__).resolve().parent.parent / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)
else:
    load_dotenv()
