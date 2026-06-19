from __future__ import annotations

import argparse
from pathlib import Path

from rag_chatbot.loaders import SUPPORTED_EXTENSIONS, load_file
from rag_chatbot.pipeline import RAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Index documents and chat with them from the terminal.")
    parser.add_argument("documents", nargs="*", help="Files or directories to index")
    parser.add_argument("--replace", action="store_true", help="Replace the existing index")
    args = parser.parse_args()

    pipeline = RAGPipeline()
    paths: list[Path] = []
    for raw_path in args.documents:
        path = Path(raw_path)
        if path.is_dir():
            paths.extend(item for item in path.rglob("*") if item.suffix.lower() in SUPPORTED_EXTENSIONS)
        elif path.is_file():
            paths.append(path)
    if paths:
        count = pipeline.ingest([load_file(path) for path in paths], replace=args.replace)
        print(f"Indexed {count} chunks from {len(paths)} files.")
    if not pipeline.store.ready:
        raise SystemExit("No index found. Pass one or more supported documents first.")

    print("Ask a question, or type /quit to exit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"/quit", "/exit"}:
            break
        answer = pipeline.ask(question)
        print(f"Atlas: {answer.text}")
        if answer.sources:
            print("Sources:", ", ".join(f"{item.chunk.source} ({item.score:.0%})" for item in answer.sources))


if __name__ == "__main__":
    main()

