"""Start the HTTP API (POST /chat, POST /chat/stream, GET /health).
Interactive docs at http://127.0.0.1:8000/docs.

    python scripts/serve.py --port 8000
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run("rag_app.api:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    with clean_errors():
        main()
