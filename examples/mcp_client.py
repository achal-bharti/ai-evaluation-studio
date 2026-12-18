"""Evaluate a unified JSON dataset through the Studio's MCP server, from plain Python.

This is how a Python program such as Barko can use the MCP server without an AI
assistant: start the server over stdio, call its tools, poll, save the report.

    python examples/mcp_client.py path\\to\\dataset.json
    python examples/mcp_client.py path\\to\\dataset.json --metrics Correctness,Relevancy --conversation-metrics context_retention

Run it with the Studio's virtual environment active (it starts mcp_server.py with the
same Python). Needs: pip install fastmcp
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

PROJECT = Path(__file__).resolve().parent.parent
POLL_SECONDS = float(os.environ.get("STUDIO_MCP_POLL_SECONDS", "10"))


async def evaluate(dataset: Path, metrics: list[str], conversation_metrics: list[str], report_format: str) -> int:
    transport = StdioTransport(command=sys.executable, args=[str(PROJECT / "mcp_server.py")], cwd=str(PROJECT),
                               env={**os.environ, "STUDIO_MCP_LOG_LEVEL": os.environ.get("STUDIO_MCP_LOG_LEVEL", "WARNING")})

    async with Client(transport) as client:
        started = await client.call_tool("start_evaluation_from_file", {
            "path": str(dataset.resolve()), "metrics": metrics or None, "conversation_metrics": conversation_metrics or None})
        job = started.structured_content
        print(f"Started {job['id']}: {job['request']['cases']} case(s), {job['request']['conversations']} conversation(s). "
              f"Skipped: {job.get('skipped') or 'none'}")

        while True:
            status = (await client.call_tool("get_run_status", {"run_id": job["id"]})).structured_content
            progress = status["progress"]
            print(f"  {status['state']}: {progress['done']} of {progress['total']} checks")

            if status["state"] in ("completed", "failed"):
                break

            await asyncio.sleep(POLL_SECONDS)

        if status["state"] == "failed":
            print(f"Failed: {status['error']}")
            return 1

        results = (await client.call_tool("get_results", {"run_id": job["id"]})).structured_content
        summary = results["summary"]
        print(f"\nRun {results['run_id']}: {summary['passed']} passed, {summary['failed']} failed, "
              f"{summary['not_evaluated']} not evaluated (pass rate {summary['pass_rate']})")

        for row in results["evaluation"] + results["conversations"]:
            score = "n/a" if row["score"] is None else f"{row['score']:.2f}"
            print(f"  {row['test_id']:<10} {row['check']:<26} {row['result']:<14} {score}  {row['reason'][:80]}")

        report = (await client.call_tool("save_report", {"run_id": job["id"], "format": report_format})).structured_content
        print(f"\nReport: {report['path']}")
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="Unified JSON dataset.")
    parser.add_argument("--metrics", default="", help="Comma-separated single-turn metrics for cases without their own plan.")
    parser.add_argument("--conversation-metrics", default="", help="Comma-separated conversation metrics for conversations without their own plan.")
    parser.add_argument("--format", default="html", choices=["html", "csv", "xlsx"])
    args = parser.parse_args()

    split = lambda text: [item.strip() for item in text.split(",") if item.strip()]  # noqa: E731

    try:
        return asyncio.run(evaluate(args.dataset, split(args.metrics), split(args.conversation_metrics), args.format))
    except Exception as error:  # noqa: BLE001 - show tool errors plainly
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
