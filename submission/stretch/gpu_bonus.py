"""Run S1 and the S2 online-sampling ablation with the original seed."""

import argparse
from pathlib import Path
from statistics import mean
import subprocess
import sys

from rlvr.evidence import read_json, read_jsonl, write_json
from rlvr.hacking import false_positive_rates
from rlvr.verifiers import verify_final_line


def _train(output, name, variant, override=None):
    run_dir = output / name
    adapters = run_dir / "adapters"
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file() and (adapters / variant / "adapter_model.safetensors").is_file():
        if variant in read_json(manifest_path).get("train", {}):
            return run_dir

    command = [
        sys.executable, "-m", "gpu.run", "--action", "train", "--variant", variant,
        "--precision", "fp16", "--seed", "22", "--run-dir", str(run_dir),
        "--adapter-dir", str(adapters),
    ]
    if override:
        command.extend(["--override", override])
    subprocess.run(command, check=True)
    return run_dir


def _comparison(run_dir, variant):
    train = read_json(run_dir / "manifest.json")["train"][variant]
    rollouts = read_jsonl(run_dir / f"{variant}_rollouts.jsonl")
    tail = [row for row in rollouts if row["generation"] > train["generations"] - 5]
    strict = [verify_final_line(row["text"], row["answer"], row["truncated"]) for row in tail]
    return {
        "seed": train["seed"],
        "first5_steps": train["first5"],
        "last5_steps": train["last5"],
        "last5_generations_c1": mean(strict),
        "last5_generations_completions": len(strict),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--own", type=Path, help="Directory containing the finalized GRPO baseline")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    weak = _train(args.output, "weak", "weak")
    online = _train(args.output, "online_sampling", "grpo", "configs/ablation/online_sampling.yaml")
    plans = read_json(online / "manifest.json")["train"]["grpo"]["dynamic_sampling"]
    summary = {
        "bank_fpr": false_positive_rates(read_jsonl("data/hack_bank.jsonl")),
        "weak": _comparison(weak, "weak"),
        "online_sampling": {
            **_comparison(online, "grpo"),
            "groups_discarded": sum(plan["groups_generated"] - plan["need"] for plan in plans),
            "groups_generated_for_refill": sum(sum(plan["round_groups"][1:]) for plan in plans),
            "zero_std_fallback_groups": sum(len(plan["filled"]) for plan in plans),
        },
    }
    if args.own is not None:
        summary["grpo"] = _comparison(args.own, "grpo")
    write_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
