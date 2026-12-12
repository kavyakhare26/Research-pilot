"""Standalone CLI script to run ResearchPilot extraction & retrieval evaluation."""

import argparse
import json

from backend.database import SessionLocal
from backend.eval.evaluator import run_project_evaluation


def main():
    parser = argparse.ArgumentParser(description="Run ResearchPilot Evaluation Suite")
    parser.add_argument("--project-id", type=int, default=1, help="Project ID to evaluate (default: 1)")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        result = run_project_evaluation(db, args.project_id)
        print(json.dumps(result.model_dump(), indent=2))
    finally:
        db.close()


if __name__ == "__main__":
    main()
