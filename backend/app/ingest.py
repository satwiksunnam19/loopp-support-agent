"""Load the policy docs into Qdrant:  python -m app.ingest [--recreate]"""
import argparse

from .config import settings
from .rag import ingest


def main() -> None:
    parser = argparse.ArgumentParser(description="Index support policies into Qdrant.")
    parser.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    args = parser.parse_args()

    target = settings.qdrant_url or settings.qdrant_local_path
    count = ingest(recreate=args.recreate)
    print(f"Indexed {count} chunks into '{settings.qdrant_collection}' at {target}")


if __name__ == "__main__":
    main()
