# QPESL

Research artifact for the QPESL study: experiment code, Kaggle notebook, manuscript, figures, and saved CIFAR-10/Fashion-MNIST results.

## Co-authors

- Taimoor Khan
- Waqas Kamran Marwat
- Muhammad Atik Younas
- Muhammad Khuram Shehazad

## Repository contents

- ImageClassification_Task/, utils/, trainer.py, and config.py: classification implementation used for the experiments.
- run_all_v2.py and run_assignment2.py: resumable seed/configuration experiment drivers and metric collection.
- patch_esl_extensions.py and patch_eval_inference.py: opt-in experiment patches used by the Kaggle workflow.
- notebooks/esl_kaggle_queue_eval.ipynb: end-to-end Kaggle notebook.
- paper/: supplied manuscript draft.
- figures/paper/: main-results and validation-curve PDFs.
- figures/pilot/: exploratory pilot PDFs, separate from main-paper figures.
- results/runs/: saved per-seed JSON results for both datasets.
- results/summarize_results.py and the CSVs: validation and summaries computed from the saved JSONs.
- CITATION.cff and NOTICE.md: citation metadata and source attribution.

## Datasets

Dataset binaries are not committed. The existing data builder uses torchvision with download=True for CIFAR-10 and Fashion-MNIST, so the notebook downloads them automatically to its working data directory.

- CIFAR-10: https://www.cs.toronto.edu/~kriz/cifar.html
- Fashion-MNIST: https://github.com/zalandoresearch/fashion-mnist

## Reproduce the experiments

### Kaggle (recommended)

1. Add this repository as a Kaggle input dataset and enable GPU and Internet.
2. Open notebooks/esl_kaggle_queue_eval.ipynb.
3. Set CODE_DATASET in the first settings cell to the mounted Kaggle input slug if it is not qpesl.
4. Leave SMOKE_TEST = False for the full experiment; set it to True for a short pipeline check.
5. Run the notebook. It writes per-run JSONs and logs under /kaggle/working/esl_results/. Attach a previous output as an input and rerun to resume an interrupted queue.

The full queue covers CIFAR-10 and Fashion-MNIST, seeds 0–2, and baseline, int8, local_personalization, maml, and int8_maml configurations. It uses 10 clients, 80 configured epochs, batch size 64, and test batch size 256. VARY_PARTITION = True selects a different partition seed for each run seed.

The notebook uses Kaggle-installed PyTorch/torchvision and installs only missing Python modules. For a local run, install a PyTorch/torchvision pair compatible with your hardware before installing the remaining dependencies with:

    pip install -r requirements.txt

The requirements intentionally do not pin PyTorch/torchvision. Select a build compatible with your hardware; the legacy upstream requirements pinned an older PyTorch release.

## Validate saved results and tests

From the repository root, run:

    python results\summarize_results.py
    python -m unittest discover -s tests

The result script checks expected dataset/configuration/seed coverage and regenerates the per-seed and aggregate CSV files from the JSONs. Aggregates use sample standard deviation across seeds.

## Interpretation notes

- Payload values are estimated split-boundary bytes, not measured network traffic.
- Baseline and int8 use all 80 generalization epochs. Personalization runs may early-stop generalization and continue personalization, so those runs are not schedule-matched to baseline/int8.
- Pilot figures are exploratory and kept separate from main-paper figures; consult the manuscript before treating them as reported results.

## Source attribution

This code is based on S3-Lab-IIT/Efficient-Split-Learning, source snapshot 401ca0ea23b50cba561b3362f64b30de3c4a2251: https://github.com/S3-Lab-IIT/Efficient-Split-Learning. The upstream paper is “Beyond Federated Learning for IoT: Efficient Split Learning With Caching & Model Customization” (IEEE DOI 10.1109/JIOT.2024.3424660).

The upstream source snapshot has no license file. Its inclusion here is with the permission confirmed by the project author; this repository does not assert broader reuse terms. Consult the rights holders for applicable terms.# QPESL research artifact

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
