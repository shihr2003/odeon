"""
Launcher:  python -m webapp [--port 8000] [--host 127.0.0.1] [--no-browser]

Author: Casey H. Shi
"""

import argparse
import threading
import webbrowser

import uvicorn

from webapp.server import create_app


def main():
    parser = argparse.ArgumentParser(
        prog="python -m webapp",
        description="ODEON Web — local workbench for prepared datasets.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open the browser automatically")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    print(f"\n  ODEON Web → {url}   (Ctrl+C to stop)\n")
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
