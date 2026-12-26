# QPESL research artifact

This repository contains the manuscript and the saved experimental results for
the QPESL study. The co-authors credited for this work are:

- Taimoor Khan
- Waqas Kamran Marwat
- Muhammad Atik Younas
- Muhammad Khuram Shehazad

## Contents

- `paper/QPESL_manuscript_v9.pdf`: manuscript draft supplied for this study.
- `results/runs/`: per-seed JSON results for CIFAR-10 and Fashion-MNIST.
- `results/summarize_results.py`: validates result coverage and regenerates
  CSV summaries from the saved JSON files.
- `results/per_seed_metrics.csv` and `results/aggregate_metrics.csv`: generated
  per-run and across-seed summaries.

The result archive, training logs, notebook, and ESL source tree are not
included in this public artifact. The implementation was derived from the
S3-Lab-IIT Efficient Split Learning project
(<https://github.com/S3-Lab-IIT/Efficient-Split-Learning>, source snapshot
`401ca0ea23b50cba561b3362f64b30de3c4a2251`). The upstream snapshot has no
license file or license metadata, so this repository does not redistribute
that source. Consult the upstream project and its authors for permission and
licensing before using or redistributing its code.

## Rebuild the CSV summaries

From the repository root, run:

```powershell
python results\summarize_results.py
```

The script reads the JSON files under `results/runs/`, checks that each
dataset/configuration/seed combination occurs exactly once, and writes:

- `results/per_seed_metrics.csv`
- `results/aggregate_metrics.csv`

The aggregates use the sample standard deviation across seeds. All metric
values are computed from the saved run JSONs.
