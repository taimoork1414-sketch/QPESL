import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
METRICS_PREFIX = "ASSIGNMENT_METRICS "


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run matched CIFAR-10 baseline and Assignment 2 improvements."
    )
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--test-batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="resnet18")
    parser.add_argument("--split", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "assignment2_results")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use one client and one epoch for a fast smoke/demo comparison.",
    )
    return parser.parse_args()


def run_experiment(label, options, output_dir, data_root):
    log_path = output_dir / f"{label.lower().replace(' ', '_')}.log"
    command = [
        sys.executable,
        str(ROOT / "trainer.py"),
        "--dataset",
        "CIFAR10",
        "--model",
        options["model"],
        "--split",
        str(options["split"]),
        "--seed",
        str(options["seed"]),
        "-c",
        str(options["clients"]),
        "-bs",
        str(options["batch_size"]),
        "-tbs",
        str(options["test_batch_size"]),
        "-n",
        str(options["epochs"]),
        "--client_lr",
        "0.001",
        "--server_lr",
        "0.001",
        "-kv",
        "--kv_refresh_rate",
        "0",
    ]
    command.extend(options["flags"])

    environment = os.environ.copy()
    environment["CIFAR10_DATA_PATH"] = str(data_root)
    print(f"\n[{label}] Running; complete console output: {log_path}", flush=True)

    metrics = []
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        for line in process.stdout:
            log_file.write(line)
            print(line, end="", flush=True)
            if METRICS_PREFIX in line:
                payload = line[line.index(METRICS_PREFIX) + len(METRICS_PREFIX):].strip()
                try:
                    metric = json.loads(payload)
                except json.JSONDecodeError as error:
                    raise RuntimeError(f"Invalid trainer metric in {log_path}: {payload}") from error
                metrics.append(metric)
                if metric["stage"] != "inference":
                    print(
                        f"  {metric['stage']}: accuracy={metric['accuracy']:.4f}, "
                        f"macro-F1={metric['macro_f1']:.4f}, loss={metric['loss']:.4f}",
                        flush=True,
                    )

        return_code = process.wait()

    if return_code:
        raise RuntimeError(
            f"{label} exited with code {return_code}; see the complete log at {log_path}"
        )

    wanted_stage = (
        "personalization_validation"
        if "meta_personalization" in options["flags"] or "--personalize" in options["flags"]
        else "validation"
    )
    matching = [metric for metric in metrics if metric["stage"] == wanted_stage]
    if not matching:
        raise RuntimeError(f"{label} produced no {wanted_stage} metrics; see {log_path}")

    result = dict(matching[-1])
    result["configuration"] = label
    result["log"] = log_path.name
    # Per-epoch history (all stages except the final test-set inference), for learning curves.
    result["history"] = [metric for metric in metrics if not metric["stage"].startswith("inference")]
    finals = [metric for metric in metrics if metric["stage"] == "inference_final"]
    if finals:
        result["test_accuracy"] = finals[-1]["accuracy"]
        result["test_macro_f1"] = finals[-1]["macro_f1"]
    return result


def write_results(results, output_dir):
    baseline = results[0]
    for result in results:
        result["accuracy_delta_pp"] = (result["accuracy"] - baseline["accuracy"]) * 100
        result["macro_f1_delta_pp"] = (result["macro_f1"] - baseline["macro_f1"]) * 100
        result["communication_reduction_pct"] = (
            100
            * (
                1
                - result["communication_transmitted_bytes"]
                / result["communication_float_bytes"]
            )
            if result["communication_float_bytes"]
            else 0
        )

    columns = [
        "configuration",
        "accuracy",
        "macro_f1",
        "loss",
        "accuracy_delta_pp",
        "macro_f1_delta_pp",
        "communication_transmitted_bytes",
        "communication_reduction_pct",
        "log",
    ]
    csv_path = output_dir / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in columns} for row in results)

    report_path = output_dir / "comparison.md"
    with report_path.open("w", encoding="utf-8") as report:
        report.write("# Assignment 2 CIFAR-10 comparison\n\n")
        report.write(
            "All rows use the same seed, data split, client count, model, and epoch count. "
            "Accuracy/F1 deltas are percentage points versus the baseline. Communication "
            "is an estimated split-boundary payload, not a measured network transfer.\n\n"
        )
        report.write(
            "| Configuration | Validation accuracy | Macro-F1 | Loss | "
            "Accuracy change (pp) | Macro-F1 change (pp) | "
            "Communication reduction | Transmitted bytes |\n"
        )
        report.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in results:
            report.write(
                f"| {row['configuration']} "
                f"| {row['accuracy']:.2%} "
                f"| {row['macro_f1']:.2%} "
                f"| {row['loss']:.4f} "
                f"| {row['accuracy_delta_pp']:+.2f} pp "
                f"| {row['macro_f1_delta_pp']:+.2f} pp "
                f"| {row['communication_reduction_pct']:.1f}% "
                f"| {row['communication_transmitted_bytes']:,} |\n"
            )
        report.write("\nRun logs are saved beside this report for reproducibility.\n")

    write_visualizations(results, output_dir)
    print("\n" + report_path.read_text(encoding="utf-8"))
    print(f"CSV comparison: {csv_path}")


def write_visualizations(results, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [result["configuration"] for result in results]
    colors = ["#64748b", "#0ea5e9", "#8b5cf6", "#10b981"][:len(results)]
    x_positions = list(range(len(results)))

    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, key, title in (
        (axes[0], "accuracy", "Validation accuracy"),
        (axes[1], "macro_f1", "Validation macro-F1"),
    ):
        values = [result[key] * 100 for result in results]
        bars = axis.bar(x_positions, values, color=colors)
        axis.set_title(title)
        axis.set_ylabel("Score (%)")
        axis.set_xticks(x_positions, labels, rotation=18, ha="right")
        axis.set_ylim(0, max(100, max(values, default=0) * 1.15))
        axis.grid(axis="y", alpha=0.25)
        axis.bar_label(bars, fmt="%.1f%%", padding=3)
    figure.suptitle("CIFAR-10 performance by configuration")
    figure.tight_layout()
    figure.savefig(output_dir / "performance_graphs.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    communication_reductions = [
        result["communication_reduction_pct"] for result in results
    ]
    bars = axis.bar(x_positions, communication_reductions, color=colors)
    axis.set_title("Estimated split-boundary communication reduction")
    axis.set_ylabel("Reduction vs. float32 (%)")
    axis.set_xticks(x_positions, labels, rotation=18, ha="right")
    axis.set_ylim(0, max(100, max(communication_reductions, default=0) * 1.15))
    axis.grid(axis="y", alpha=0.25)
    axis.bar_label(bars, fmt="%.1f%%", padding=3)
    figure.tight_layout()
    figure.savefig(output_dir / "communication_graph.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(13, max(3.2, 0.72 * len(results) + 1.6)))
    axis.axis("off")
    table_rows = [
        [
            result["configuration"],
            f'{result["accuracy"]:.2%}',
            f'{result["macro_f1"]:.2%}',
            f'{result["accuracy_delta_pp"]:+.2f} pp',
            f'{result["macro_f1_delta_pp"]:+.2f} pp',
            f'{result["communication_reduction_pct"]:.1f}%',
        ]
        for result in results
    ]
    table = axis.table(
        cellText=table_rows,
        colLabels=[
            "Configuration",
            "Accuracy",
            "Macro-F1",
            "Accuracy change",
            "Macro-F1 change",
            "Comm. reduction",
        ],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.7)
    for column in range(6):
        table[(0, column)].set_facecolor("#1e3a8a")
        table[(0, column)].set_text_props(color="white", weight="bold")
    axis.set_title("Assignment 2: matched CIFAR-10 results", pad=18)
    figure.text(
        0.5,
        0.025,
        "Deltas are percentage points vs. baseline; communication is estimated payload, not a live network measurement.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(output_dir / "performance_table.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    print(f"Saved performance graph: {output_dir / 'performance_graphs.png'}", flush=True)
    print(f"Saved communication graph: {output_dir / 'communication_graph.png'}", flush=True)
    print(f"Saved screenshot-ready table: {output_dir / 'performance_table.png'}", flush=True)


def main():
    args = parse_args()
    if args.quick:
        args.clients = 1
        args.epochs = 1
        args.batch_size = 500
        args.test_batch_size = 1000
    if args.clients < 1 or args.clients > 10:
        raise ValueError("--clients must be between 1 and 10.")
    if args.epochs < 1:
        raise ValueError("--epochs must be positive.")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(os.environ.get("CIFAR10_DATA_PATH", ROOT / "data")).expanduser().resolve()
    common = {
        "clients": args.clients,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "test_batch_size": args.test_batch_size,
        "seed": args.seed,
        "model": args.model,
        "split": args.split,
    }
    experiments = [
        ("Baseline", []),
        ("Int8 quantization", ["--quantize_activations"]),
        ("Local personalization", ["--personalize"]),
        ("MAML personalization", ["--personalize", "--meta_personalization"]),
    ]

    results = []
    for label, flags in experiments:
        options = dict(common, flags=flags)
        results.append(run_experiment(label, options, output_dir, data_root))
    write_results(results, output_dir)


if __name__ == "__main__":
    main()
