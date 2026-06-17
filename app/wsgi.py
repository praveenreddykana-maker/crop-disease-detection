"""WSGI entrypoint for production servers (gunicorn, etc).

Example:
    gunicorn --chdir app --bind 0.0.0.0:8000 wsgi:app
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import app  # noqa: E402

if __name__ == "__main__":
    app.run()
