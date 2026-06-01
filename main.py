import argparse
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from src.graph.graph import build_graph  # noqa: E402  (after load_dotenv)
from src.utils.tracing import setup_logging, format_timing_table  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the multi-agent paper-analysis pipeline on a PDF."
    )
    parser.add_argument("pdf_path", help="path to the paper PDF")
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="show a live per-agent trace (start/finish + timing) and a timing table",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="like --verbose, plus dump each agent's full prompt and response",
    )
    args = parser.parse_args()

    setup_logging(verbose=args.verbose, debug=args.debug)

    pdf_path = args.pdf_path
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    print("Building graph...")
    app = build_graph()

    print(f"Running pipeline on: {pdf_path}")
    t0 = time.perf_counter()

    result = app.invoke({"pdf_path": pdf_path})

    elapsed = time.perf_counter() - t0
    print(f"Pipeline completed in {elapsed:.1f}s")

    if args.verbose or args.debug:
        print(format_timing_table())

    report_path = output_dir / "report.md"
    report_path.write_text(result["final_report"], encoding="utf-8")
    print(f"Report saved to: {report_path}")

    trust = result.get("trust_assessment") or ""
    if trust:
        thinking_path = output_dir / "thinking.md"
        thinking_path.write_text(
            f"# Trustworthiness Audit\n\n"
            f"**Paper:** `{pdf_path}`\n\n"
            f"Each agent's output was evaluated for grounding, internal "
            f"consistency, and confidence by a dedicated auditor agent.\n\n"
            f"---\n\n{trust}\n",
            encoding="utf-8",
        )
        print(f"Trustworthiness audit saved to: {thinking_path}")


if __name__ == "__main__":
    main()
