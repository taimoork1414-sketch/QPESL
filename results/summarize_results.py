import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


RESULTS_ROOT = Path(__file__).resolve().parent / "runs"
EXPECTED_DATASETS = {"CIFAR10", "FMNIST"}
EXPECTED_CONFIGURATIONS = {
    "baseline",
    "int8",
    "local_personalization",
    "maml",
    "int8_maml",
}
EXPECTED_SEEDS = {0, 1, 2}


def mean_std(values):
    values = [float(value) for value in values]
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def main():
    records = []
    for path in sorted(RESULTS_ROOT.rglob("seed*.json")):
        with path.open(encoding="utf-8") as handle:
            record = json.load(handle)
        record["_source_file"] = path.relative_to(RESULTS_ROOT).as_posix()
        records.append(record)

    expected = {
        (dataset, configuration, seed)
        for dataset in EXPECTED_DATASETS
        for configuration in EXPECTED_CONFIGURATIONS
        for seed in EXPECTED_SEEDS
    }
    observed = [
        (record.get("dataset"), record.get("configuration"), record.get("seed"))
        for record in records
    ]
    duplicates = sorted(key for key in set(observed) if observed.count(key) > 1)
    missing = sorted(expected - set(observed))
    unexpected = sorted(set(observed) - expected)
    if duplicates or missing or unexpected:
        raise SystemExit(
            f"Unexpected result coverage: duplicates={duplicates}, "
            f"missing={missing}, unexpected={unexpected}"
        )

    per_seed_fields = [
        "dataset",
        "configuration",
        "seed",
        "num_clients",
        "epochs",
        "batch_size",
        "test_batch_size",
        "reported_stage",
        "reported_epoch",
        "generalization_epochs",
        "personalization_epochs",
        "validation_accuracy",
        "macro_f1",
        "test_accuracy",
        "test_macro_f1",
        "validation_loss",
        "estimated_split_boundary_payload_bytes",
        "runtime_seconds",
        "source_file",
    ]
    per_seed_path = RESULTS_ROOT.parent / "per_seed_metrics.csv"
    with per_seed_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=per_seed_fields)
        writer.writeheader()
        for record in sorted(
            records,
            key=lambda row: (
                row["dataset"],
                row["configuration"],
                row["seed"],
            ),
        ):
            history = record.get("history", [])
            generalization_count = sum(
                item.get("stage") == "validation" for item in history
            )
            personalization_count = sum(
                item.get("stage") == "personalization_validation"
                for item in history
            )
            writer.writerow(
                {
                    "dataset": record["dataset"],
                    "configuration": record["configuration"],
                    "seed": record["seed"],
                    "num_clients": record["num_clients"],
                    "epochs": record["epochs"],
                    "batch_size": record["batch_size"],
                    "test_batch_size": record["test_batch_size"],
                    "reported_stage": record.get("reported_stage"),
                    "reported_epoch": record.get("reported_epoch"),
                    "generalization_epochs": generalization_count,
                    "personalization_epochs": personalization_count,
                    "validation_accuracy": record["validation_accuracy"],
                    "macro_f1": record["macro_f1"],
                    "test_accuracy": record["test_accuracy"],
                    "test_macro_f1": record["test_macro_f1"],
                    "validation_loss": record["validation_loss"],
                    "estimated_split_boundary_payload_bytes": record[
                        "estimated_split_boundary_payload_bytes"
                    ],
                    "runtime_seconds": record["runtime_seconds"],
                    "source_file": record["_source_file"],
                }
            )

    aggregate_fields = [
        "dataset",
        "configuration",
        "n",
        "test_accuracy_mean_pct",
        "test_accuracy_std_pct",
        "test_macro_f1_mean_pct",
        "test_macro_f1_std_pct",
        "validation_accuracy_mean_pct",
        "validation_accuracy_std_pct",
        "macro_f1_mean_pct",
        "macro_f1_std_pct",
        "validation_loss_mean",
        "validation_loss_std",
        "payload_mean_bytes",
        "payload_std_bytes",
        "generalization_epochs_min",
        "generalization_epochs_max",
        "runtime_mean_seconds",
        "runtime_std_seconds",
    ]
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["dataset"], record["configuration"])].append(record)

    aggregate_path = RESULTS_ROOT.parent / "aggregate_metrics.csv"
    with aggregate_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=aggregate_fields)
        writer.writeheader()
        for (dataset, configuration), group in sorted(grouped.items()):
            metrics = {
                "test_accuracy": mean_std(
                    [item["test_accuracy"] * 100 for item in group]
                ),
                "test_macro_f1": mean_std(
                    [item["test_macro_f1"] * 100 for item in group]
                ),
                "validation_accuracy": mean_std(
                    [item["validation_accuracy"] * 100 for item in group]
                ),
                "macro_f1": mean_std(
                    [item["macro_f1"] * 100 for item in group]
                ),
                "validation_loss": mean_std(
                    [item["validation_loss"] for item in group]
                ),
                "payload": mean_std(
                    [
                        item["estimated_split_boundary_payload_bytes"]
                        for item in group
                    ]
                ),
                "runtime": mean_std(
                    [item["runtime_seconds"] for item in group]
                ),
            }
            gen_epochs = [
                sum(
                    item.get("stage") == "validation"
                    for item in record.get("history", [])
                )
                for record in group
            ]
            writer.writerow(
                {
                    "dataset": dataset,
                    "configuration": configuration,
                    "n": len(group),
                    "test_accuracy_mean_pct": metrics["test_accuracy"][0],
                    "test_accuracy_std_pct": metrics["test_accuracy"][1],
                    "test_macro_f1_mean_pct": metrics["test_macro_f1"][0],
                    "test_macro_f1_std_pct": metrics["test_macro_f1"][1],
                    "validation_accuracy_mean_pct": metrics[
                        "validation_accuracy"
                    ][0],
                    "validation_accuracy_std_pct": metrics[
                        "validation_accuracy"
                    ][1],
                    "macro_f1_mean_pct": metrics["macro_f1"][0],
                    "macro_f1_std_pct": metrics["macro_f1"][1],
                    "validation_loss_mean": metrics["validation_loss"][0],
                    "validation_loss_std": metrics["validation_loss"][1],
                    "payload_mean_bytes": metrics["payload"][0],
                    "payload_std_bytes": metrics["payload"][1],
                    "generalization_epochs_min": min(gen_epochs),
                    "generalization_epochs_max": max(gen_epochs),
                    "runtime_mean_seconds": metrics["runtime"][0],
                    "runtime_std_seconds": metrics["runtime"][1],
                }
            )

    print(f"Validated {len(records)} JSON results across both datasets.")
    print(f"Wrote {per_seed_path}")
    print(f"Wrote {aggregate_path}")


if __name__ == "__main__":
    main()
