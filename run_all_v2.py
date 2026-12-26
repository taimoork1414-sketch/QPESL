"""Seed x configuration loop with resume. Version 2: configurable epochs, seeds, configs and output folder.

Example:
    python -u run_all_v2.py --epochs 10 --seeds 0,1,2 --out split_results_10ep
Finished runs (existing JSON files) are skipped, so the script can simply be started again after a crash.
"""
import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_ROOT = (ROOT / "data").resolve()

CONFIGURATIONS = [
    ("baseline", []),
    ("int8", ["--quantize_activations"]),
    ("local_personalization", ["--personalize"]),
    ("maml", ["--personalize", "--meta_personalization"]),
    ("int8_maml", ["--quantize_activations", "--personalize", "--meta_personalization"]),
]


def progress(message):
    print(f"{datetime.now().isoformat(timespec='seconds')} {message}", flush=True)


def append_error(errors_log, seed, config, error):
    with errors_log.open("a", encoding="utf-8") as log:
        log.write(f"{datetime.now().isoformat(timespec='seconds')} seed={seed} config={config}\n")
        log.write(error)
        log.write("\n" + ("-" * 80) + "\n")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--clients", type=int, default=1, help="1 = original quick setup, 10 = ESL's setting")
    parser.add_argument("--batch_size", type=int, default=500)
    parser.add_argument("--test_batch_size", type=int, default=1000)
    parser.add_argument("--budget_hours", type=float, default=0.0,
                        help="stop starting NEW runs after this many hours (0 = no limit); finished runs are kept")
    parser.add_argument("--seeds", default="0,1,2", help="comma-separated, e.g. 0,1,2,3,4")
    parser.add_argument("--configs", default="all", help="comma-separated names, or 'all'")
    parser.add_argument("--no_early_stop_for", default="",
                        help="comma-separated config names that get --no_early_stop (generalization runs all epochs)")
    parser.add_argument("--extra_flags", default="", help="flags appended to every configuration, e.g. --keep_model_objects")
    parser.add_argument("--dataset", default="CIFAR10", choices=["CIFAR10", "FMNIST"])
    parser.add_argument("--vary_partition", action="store_true",
                        help="use a different Dirichlet split per seed (partition seed = 42 + seed)")
    parser.add_argument("--out", default="split_results_10ep")
    return parser.parse_args()


def main():
    args = parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    wanted = None if args.configs == "all" else set(args.configs.split(","))
    no_early = {c for c in args.no_early_stop_for.split(",") if c}
    results_dir = (ROOT / args.out).resolve()
    errors_log = results_dir / "errors.log"

    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["WANDB_MODE"] = "offline"
    os.environ["CIFAR10_DATA_PATH"] = str(DATA_ROOT)
    os.environ["ESL_DATASET"] = args.dataset
    results_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(ROOT))
    from run_assignment2 import run_experiment

    base = {
        "clients": args.clients,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "test_batch_size": args.test_batch_size,
        "model": "resnet18",
        "split": 1,
    }

    session_start = time.perf_counter()
    for seed in seeds:
        for config_name, flags in CONFIGURATIONS:
            if wanted is not None and config_name not in wanted:
                continue
            if args.budget_hours and (time.perf_counter() - session_start) / 3600.0 > args.budget_hours:
                progress(f"BUDGET of {args.budget_hours} h reached: not starting new runs. Re-run to resume.")
                return
            output_path = results_dir / f"seed{seed}_{config_name}.json"
            if output_path.exists():
                progress(f"SKIP seed={seed} config={config_name}: JSON already exists")
                continue

            if args.vary_partition:
                os.environ["ESL_PARTITION_SEED"] = str(42 + seed)
            else:
                os.environ.pop("ESL_PARTITION_SEED", None)
            started = time.perf_counter()
            try:
                options = dict(base)
                options.update(seed=seed, flags=list(flags) + args.extra_flags.split()
                               + (["--no_early_stop"] if config_name in no_early else []))
                result = run_experiment(f"{config_name}_seed{seed}", options, results_dir, DATA_ROOT)
                elapsed = time.perf_counter() - started
                payload = {
                    "validation_accuracy": float(result["accuracy"]),
                    "macro_f1": float(result["macro_f1"]),
                    "validation_loss": float(result["loss"]),
                    "estimated_split_boundary_payload_bytes": int(result["communication_transmitted_bytes"]),
                    "runtime_seconds": float(elapsed),
                    "seed": seed,
                    "configuration": config_name,
                    "num_clients": base["clients"],
                    "epochs": args.epochs,
                    "batch_size": base["batch_size"],
                    "test_batch_size": base["test_batch_size"],
                    "num_classes": 10,
                    "extra_flags": args.extra_flags,
                    "dataset": args.dataset,
                    "vary_partition": bool(args.vary_partition),
                    "test_accuracy": result.get("test_accuracy"),
                    "test_macro_f1": result.get("test_macro_f1"),
                    "no_early_stop_for": args.no_early_stop_for,
                    "no_early_stop": config_name in no_early,
                    "reported_stage": result.get("stage"),
                    "reported_epoch": result.get("epoch"),
                    "history": result.get("history", []),
                }
                temporary_path = output_path.with_suffix(".json.tmp")
                temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                temporary_path.replace(output_path)
                progress(
                    f"DONE seed={seed} config={config_name} "
                    f"accuracy={payload['validation_accuracy']:.6f} "
                    f"macro_f1={payload['macro_f1']:.6f} "
                    f"runtime={elapsed:.2f}s"
                )
            except Exception:
                append_error(errors_log, seed, config_name, traceback.format_exc())
                progress(f"FAILED seed={seed} config={config_name}; continuing")


if __name__ == "__main__":
    main()
