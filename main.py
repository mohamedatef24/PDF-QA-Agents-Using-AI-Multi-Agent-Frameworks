from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.services.pipeline import pipeline


def parse_args():
    parser = argparse.ArgumentParser(description="PDF QA Agents with LangGraph")
    parser.add_argument("--pdf", required=True, help="Path to the PDF file")
    parser.add_argument("--question", help="Question to ask about the PDF")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    return parser.parse_args()


def main():
    args = parse_args()
    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if args.question:
        result = pipeline.ask(str(pdf_path), args.question)
    else:
        result = pipeline.ingest(str(pdf_path))

    if args.pretty:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(result)


if __name__ == "__main__":
    main()

