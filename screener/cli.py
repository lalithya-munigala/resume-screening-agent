"""Command line: python -m screener.cli --jd data/job_description.txt --resumes data/resumes"""

from __future__ import annotations

import argparse

from dotenv import load_dotenv

from .loaders import load_resumes, read_text
from .screener import Screener
from .store import default_embeddings


def main(argv=None):
    load_dotenv()
    p = argparse.ArgumentParser(description="Screen resumes against a job description.")
    p.add_argument("--jd", required=True, help="Job description file (.txt/.md/.pdf)")
    p.add_argument("--resumes", required=True, help="Folder of resumes (.txt/.md/.pdf)")
    p.add_argument("--no-agent", action="store_true", help="Only print vector-similarity scores, skip the LLM")
    args = p.parse_args(argv)

    screener = Screener(read_text(args.jd), load_resumes(args.resumes), default_embeddings())

    print(f"\n{len(screener.requirements)} requirements extracted from the JD.\n")
    print("Similarity ranking:")
    for i, s in enumerate(screener.rank(), 1):
        print(f"  {i}. {s.candidate:<15} {s.score:5.1f}/100   covers {len(s.covered)}/{len(s.matches)}")

    if not args.no_agent:
        from .agent import run_screening
        print("\nAgent is reviewing the evidence...\n")
        result = run_screening(screener)
        print(result["report"])
        print(f"\n(tools used: {', '.join(result['tool_calls'])})")


if __name__ == "__main__":
    main()
