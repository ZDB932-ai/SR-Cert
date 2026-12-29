"""Run one offline example, one search, or a separate symbolic-accuracy assessment."""

import argparse
import csv
import json
import math
from pathlib import Path
import random

import numpy as np

from sr_cert import Task, solve
from sr_cert.data import load_benchmark, load_csv
from sr_cert.llm import ChatClient

CONFIG = Path(__file__).resolve().parent / "configs"
PAPER = json.loads((CONFIG / "paper.json").read_text(encoding="utf-8"))


def task_row(filename, name):
    with (CONFIG / filename).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["task"] == name:
                return row
    raise ValueError(f"Unknown benchmark task: {name}")


class ExampleProposer:
    def chat(self, messages, archive, tag, deadline):
        return '{"terms": [{"term": "x**4"}, {"term": "x"}]}', {}


def demo():
    values = np.random.default_rng(42).uniform(-2, 2, 128)
    task = Task.from_arrays("quartic", {"x": values}, 2 * values**4 - values + 1)
    formula, record = solve(task, client=ExampleProposer(), rounds=1, table_kind="none",
                            use_prior_transforms=False)
    return {"formula": formula, "decision": record["function_verdict"],
            "holdout_rho": record["certification"]["cert_rho"], "tokens": record["total_tokens"]}


def search(args):
    config = PAPER["search"]
    if args.data:
        if not args.task:
            raise ValueError("Provide --task with --data")
        seed = int(task_row("tasks.csv", args.task)["seed"])
        task = load_benchmark(args.data, args.task)
    else:
        task = load_csv(args.csv, args.target, args.description)
        seed = 42
    random.seed(seed)
    np.random.seed(seed)
    client = None
    if args.online:
        client = ChatClient(args.model, config["effort"], config["output_limit"], config["budget"])
    formula, record = solve(task, client=client, rounds=config["rounds"] if client else 0,
                            task_timeout=config["task_timeout"])
    return {"task": task.name, "benchmark": PAPER["dataset"] if args.data else None,
            "model": args.model if client else None, "seed": seed, "formula": formula,
            "accepted": record["function_verdict"] == "certify_function",
            "status": record["status"], "stop_reason": record["llm_stop_reason"],
            "decision": record["function_verdict"], "decided_round": record["decided_round"],
            "holdout_rho": (record["certification"] or {}).get("cert_rho"),
            "tokens": record["total_tokens"], "seconds": record["seconds"]}


def grade(args):
    from sr_cert.grading import reference_for

    result = json.loads(args.result.read_text(encoding="utf-8"))
    if result.get("benchmark") != PAPER["dataset"]:
        raise ValueError("Only LLM-SRBench predictions can be graded here")
    name = result["task"]
    if not result["formula"]:
        return {"task": name, "correct": False, "reason": "missing output", "grading_tokens": 0}
    assumptions = task_row("assumptions.csv", name)["assumptions"]
    reference = reference_for(args.data, name)
    template = (CONFIG / "judge_prompt.txt").read_text(encoding="utf-8")
    prompt = template.format(assumptions=assumptions, ref=reference, pred=result["formula"])
    client = ChatClient(**PAPER["judge"])
    text, usage = client.chat([{"role": "user", "content": prompt}])
    decision = json.loads(text)
    if not isinstance(decision.get("equivalent"), bool):
        raise ValueError("Unresolved grade: expected a boolean equivalence verdict")
    return {"task": name, "correct": decision["equivalent"], "judge": client.model,
            "grading_tokens": usage["total_tokens"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Run the small deterministic example without a model")
    run = commands.add_parser("search", help="Solve one task; default: round zero only")
    inputs = run.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--data", type=Path, help="Local LLM-SRBench root")
    inputs.add_argument("--csv", type=Path, help="Numeric CSV with a header")
    run.add_argument("--task")
    run.add_argument("--target", default="y")
    run.add_argument("--description", default="")
    run.add_argument("--model")
    run.add_argument("--online", action="store_true", help="Allow paid model requests")
    judge = commands.add_parser("grade", help="Send one benchmark prediction for separate grading")
    judge.add_argument("--data", type=Path, required=True)
    judge.add_argument("--result", type=Path, required=True)
    judge.add_argument("--online", action="store_true", required=True, help="Allow a paid judge request")
    for command in (run, judge):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "demo":
        print(json.dumps(demo(), indent=2))
        return
    if args.command == "search" and bool(args.model) != args.online:
        parser.error("Online search requires both --model and --online")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = search(args) if args.command == "search" else grade(args)
    if isinstance(result.get("holdout_rho"), float) and not math.isfinite(result["holdout_rho"]):
        result["holdout_rho"] = None
    text = json.dumps(result, indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
