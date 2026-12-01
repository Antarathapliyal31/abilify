"""Time the evaluator: the three independent checks one by one vs in parallel.

Usage (needs your Bedrock credentials in .env):
    ./venv/bin/python scripts/time_evaluator.py            # 3 rounds
    ./venv/bin/python scripts/time_evaluator.py --rounds 5

Both modes run the same four prompts on the same sample answer, alternating
so network noise affects both equally. Prints the median time of each mode.
"""
import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from agents.evaluation_agent import evaluate  # noqa: E402

QUESTION = "Patient takes Abilify 15 mg and is starting paroxetine. Does the dose need to change?"
CONTEXT = (
    "[Source: FDA Label] Strong CYP2D6 inhibitors (e.g., quinidine, fluoxetine, paroxetine): "
    "administer half of the usual ABILIFY dose. When the CYP2D6 inhibitor is withdrawn, "
    "increase the ABILIFY dose back to the original level. Exception: no dose adjustment is "
    "needed when ABILIFY is given as adjunctive treatment of major depressive disorder."
)
ANSWER = (
    "Paroxetine is a strong CYP2D6 inhibitor, so the label says to give half the usual Abilify "
    "dose: 15 mg becomes 7.5 mg [Source: FDA Label]. When paroxetine is stopped, the dose goes "
    "back to the original level [Source: FDA Label]. If Abilify is used as an add-on treatment "
    "for major depressive disorder, no adjustment is needed [Source: FDA Label]. "
    "Disclaimer: this is general information; please consult your doctor or pharmacist."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    times = {"one by one": [], "parallel": []}
    for i in range(args.rounds):
        for label, parallel in (("one by one", False), ("parallel", True)):
            result = evaluate(QUESTION, ANSWER, CONTEXT, parallel=parallel)
            times[label].append(result["eval_seconds"])
            print(f"round {i + 1} {label:>10}: {result['eval_seconds']:.2f}s  verdict={result['verdict']}")

    seq = statistics.median(times["one by one"])
    par = statistics.median(times["parallel"])
    print(f"\nMedian one by one: {seq:.2f}s")
    print(f"Median parallel:   {par:.2f}s")
    print(f"Saved per answer:  {seq - par:.2f}s ({100 * (seq - par) / seq:.0f}%)")


if __name__ == "__main__":
    main()
