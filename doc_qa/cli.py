"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys

from doc_qa.agent import DocumentQAAgent
from doc_qa.document import PdfDocument


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions about a PDF.")
    parser.add_argument("pdf", help="Path to a text-based PDF")
    parser.add_argument("question", help="Question or summary request")
    args = parser.parse_args()

    try:
        document = PdfDocument.from_path(args.pdf)
        print(DocumentQAAgent(document).answer(args.question))
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
