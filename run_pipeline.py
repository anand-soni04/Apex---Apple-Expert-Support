"""CLI entry point for single-query, batch-file, and interactive Apple Support inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = str(Path(__file__).resolve().parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.agent import AppleSupportAgent


def display_result(res: dict, query: str) -> None:
    print("\n" + "-" * 72)
    print(f'Customer Inquiry: "{query}"')
    print("-" * 72)

    ctx = res.get("extracted_context", {})
    ctx_parts = []
    if ctx.get("device"):
        ctx_parts.append(f"Device={ctx['device']}")
    if ctx.get("os_version"):
        ctx_parts.append(f"OS={ctx['os_version']}")
    if ctx.get("symptoms"):
        ctx_parts.append(f"Symptoms={', '.join(ctx['symptoms'])}")
    if ctx.get("attempted_steps"):
        ctx_parts.append(f"Tried={', '.join(ctx['attempted_steps'])}")

    print("[1] Extracted Context & Intent:")
    print(f"  - Context:    {'; '.join(ctx_parts) if ctx_parts else 'None detected'}")
    print(f"  - Intent:     {res['predicted_intent']} ({res['confidence']*100:.1f}%)")
    top_probs = list(res["probabilities"].items())[:3]
    prob_str = ", ".join(f"{k}: {v*100:.1f}%" for k, v in top_probs)
    print(f"  - Top Probs:  {prob_str}")

    print("[2] Escalation Decision:")
    status = "ESCALATE TO HUMAN" if res["should_escalate"] else "AUTO-HANDLE"
    print(f"  - Action:     {status}")
    print(f"  - Trigger:    {res['escalation_reason']}")
    print(f"  - Rationale:  {res['stated_explanation']}")

    print("[3] Hybrid Grounding Exemplars:")
    if res["grounding_exemplars"]:
        for idx, ex in enumerate(res["grounding_exemplars"][:2], 1):
            print(
                f"  - Match {idx} (Hybrid {ex['similarity_score']:.3f} | "
                f"Lex {ex.get('lexical_score', 0):.3f} | Sem {ex.get('semantic_score', 0):.3f}): "
                f"{ex['historical_customer_query'][:70]}..."
            )
    else:
        print("  - No historical match above threshold.")

    print("[4] Draft Reply:")
    print(f'  "{res["draft_reply"]}"')
    print("-" * 72 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apex Apple Support AI Agent Pipeline")
    parser.add_argument("--query", type=str, help="Single customer query to process")
    parser.add_argument(
        "--file", type=str, help="Path to text file containing queries (one per line)"
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="local",
        choices=["local", "openai", "gemini"],
        help="Synthesis backend provider",
    )
    args = parser.parse_args()

    agent = AppleSupportAgent(llm_provider=args.provider)
    agent.initialize()

    if args.query:
        display_result(agent.process(args.query), args.query)
        return

    if args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"File not found: {file_path}")
            return
        with open(file_path, "r", encoding="utf-8") as handle:
            queries = [line.strip() for line in handle if line.strip()]
        for query_text in queries:
            display_result(agent.process(query_text), query_text)
        return

    sample_queries = [
        "My iPhone 15 Pro battery drains fast after iOS 18 update and overheats when charging",
        "I dropped my phone in water and now the screen is flashing green",
        "My Apple ID has been locked and I'm not receiving my verification codes",
        "I was charged $49.99 on my credit card for a subscription I never purchased, give me a refund",
        "I already restarted my phone and reset network settings 3 times, WiFi is still dropping",
        "Worst support ever, fix this right now or I am buying a Samsung today",
    ]
    print("Enter a customer inquiry (or 1-6 for sample query, 'exit' to quit):")
    for idx, sample in enumerate(sample_queries, 1):
        print(f"  [{idx}] {sample}")

    while True:
        try:
            user_input = input("\nQuery: ").strip()
            if not user_input or user_input.lower() in {"exit", "quit"}:
                break
            if user_input.isdigit() and 1 <= int(user_input) <= len(sample_queries):
                query_text = sample_queries[int(user_input) - 1]
            else:
                query_text = user_input
            display_result(agent.process(query_text), query_text)
        except (KeyboardInterrupt, EOFError):
            break


if __name__ == "__main__":
    main()
