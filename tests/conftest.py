import os
import sys
import tempfile
from pathlib import Path

# Importing app.main creates a default app (and its sqlite file). Keep that file out of the repo.
os.environ.setdefault("BRAIN_DB", os.path.join(tempfile.mkdtemp(prefix="npc-brain-"), "default.db"))
os.environ.setdefault("LLM_API_KEY", "test-key-not-real")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
