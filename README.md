# Public audiology multi-task study

This repository runs an eight-output audiology workflow using the public NHANES and OHHR releases. It prepares the inputs, makes patient-disjoint splits, trains with masked labels and class weights, chooses candidates on validation data, and evaluates the frozen model on held-out patients. The repository specifies the public-data workflow and its evaluation scope. Split identifiers and results are generated locally for these two sources.

## Inputs

Download the original releases to a local directory. Preserve the files as downloaded.

| Source | Required file | Release |
| --- | --- | --- |
| NHANES audiometry | `P_AUX.xpt` | [CDC, 2017–March 2020 pre-pandemic](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_AUX.htm) |
| OHHR audiograms | `data.zip` | [Zenodo, version 1.0.0.0](https://zenodo.org/records/14177903) |

The command verifies file hashes before parsing and reads the OHHR audiogram, line and point tables directly from the ZIP. Keep the original files in a local data folder. See the [CDC data-user agreement](https://www.cdc.gov/nchs/policy/data-user-agreement.html) and the [OHHR release](https://zenodo.org/records/14177903) for citation and use conditions.

## Install and run

Use Python 3.10 in a virtual environment. Install the package from the repository root.

```sh
python -m pip install .
audiology-public-study --nhanes inputs/P_AUX.xpt --ohhr inputs/data.zip --output outputs/quick --quick --ablation
```

The example runs all 15 ablation conditions. Omit `--ablation` to run only the joint model. The quick run uses the full public cohorts, two candidates, one epoch per candidate, and ten patient bootstrap draws. A completed run writes `run_receipt.json` and eight evaluation bundles under `joint/evaluation`. Check the cohort and test counts, zero patient overlap and the candidate-selection flag in the receipt.

For the full public-only settings, omit `--quick` and provide a new output path. This uses 30 validation candidates, up to 100 epochs per candidate, and 1,000 patient bootstrap draws. The default device is CPU. Use `--device cuda` with a compatible CUDA installation. With `--ablation`, each condition uses the same split and the selected configuration. The same command accepts `--seed` to record a different reproducible run seed. Generated outputs include row-level predictions and model files for local analysis.

## Scope and training protocol

The two releases yield 4,195 NHANES participants and 574 OHHR participants. Each examination has 34 feature positions and up to eight labels. These runs estimate performance only for the two public sources. Splits, fitted weights and performance estimates are specific to this cohort.

The patient split targets 70% training, 15% validation and 15% testing. The default seed is 20260910. Each head uses cross-entropy over its observed training labels with class weight `N / (K * n)`, where `N` is the head's training label count, `K` its class count and `n` the training count for that class. Head weights are equal. Training-derived weights are held fixed for refitting and ablations.

Full mode tests the reference configuration first and 29 additional candidates. It uses batch size 64 and early stopping with patience 10. Validation loss selects the epoch and the mean validation Macro-F1 across heads selects the configuration. Preprocessing and model fitting are then repeated on training plus validation data before the held-out evaluation. Quick mode uses a smaller search space for an execution check.

## Transformer encoder ablation

In the 15-condition suite, compare `full_model` with `without_attention` to measure the effect of the **whole Transformer encoder**. The name `without_attention` is retained for compatibility with existing configurations and result directories.

With `use_attention=False` and the default `retain_ffn=False` (Fig. 15, row 13), the model passes the projected feature tokens directly to masked mean pooling. This bypasses self-attention, the feed-forward networks, residual connections and normalization inside the encoder. Both conditions retain the same input features, per-feature linear projections, masking, pooling and eight classification heads. The score difference therefore measures the joint effect of the encoder components and cannot isolate self-attention alone.

## Isolating self-attention (Supplementary Table S7-E)

Use `--attention-study` for a separate paired comparison. This leaves the 15 conditions in `--ablation` unchanged.

```sh
audiology-public-study --nhanes inputs/P_AUX.xpt --ohhr inputs/data.zip --output outputs/attention-check --quick --attention-study
```

The command selects a configuration once on the public validation split. It holds the split, class weights and selected hyperparameters fixed. For each of three consecutive training seeds starting at `--seed` (default 20260910), it fits two pairs of models: one pair with all 34 features and one with the 26 non-tympanometric features. Each model selects its own epoch on validation data.

* `full` uses the complete Transformer encoder.
* `without_self_attention` sets `use_attention=False, retain_ffn=True`. Only the self-attention branch contributes zero. The feed-forward layers, residual paths, normalization, feature masks, pooling and eight output heads remain active.

In `attention/summary.csv`, each of the 12 rows reports eight test Macro-F1 scores and their arithmetic mean. Within each seed and feature set, subtract `full` from `without_self_attention` before summarizing the three differences by their mean and sample standard deviation. Omit `--quick` and use a new output directory for the full schedule. This implements the comparison on NHANES and OHHR only. The scores depend on the cohort and training schedule.

## One-factor-at-a-time sensitivity analysis

Append `--ofat` to run sensitivity analysis after the main validation search. It can run alone after that search or alongside the separate 15-condition ablation suite. For a CPU execution check, use a fresh output directory.

```sh
audiology-public-study --nhanes inputs/P_AUX.xpt --ohhr inputs/data.zip --output outputs/check --quick --ablation --ofat
```

For the full public-data analysis, omit `--quick` and choose another output directory. Each run starts from the configuration selected on the public validation split. The suite evaluates the unchanged reference once and then changes one parameter at a time. Values equal to the reference are skipped. All runs share the same patient split, training-derived class weights, input features and seed. Head dropout stays at 0.1.

| Parameter | Full mode | Quick mode |
| --- | --- | --- |
| Model dimension | 64, 128, 256 | 8, 16, 32 |
| Attention heads | 4, 8 | 2, 4 |
| Encoder layers | 2, 4, 6 | 1, 2, 3 |
| Feedforward dimension | 128, 256, 512 | 16, 32, 64 |
| Encoder dropout | 0, 0.1, 0.2, 0.3 | 0, 0.1, 0.2, 0.3 |
| Learning rate | 0.0001, 0.0003, 0.001 | 0.0001, 0.0003, 0.001 |
| Weight decay | 0.000001, 0.0001, 0.01 | 0.000001, 0.0001, 0.01 |

The number of settings depends on the selected reference. Check `ofat_conditions` in `run_receipt.json`. Quick mode uses smaller architectures and one epoch to check execution. Use full mode for analysis. The scores describe sensitivity on the two-source cohort. They do not drive model selection.

- `sensitivity/manifest.json` records the reference, each parameter configuration, split hash and paths to evaluations.
- `sensitivity/summary.csv` reports the changed parameter, its reference and new values, Macro-F1 for each output and the arithmetic mean across all eight outputs.
- `sensitivity/<condition>/evaluation/<head>/` contains the individual evaluation files.

## Labels and features

- Both sources contribute left and right WHO and ASHA/Clark PTA4 grades. The four frequencies are 500, 1,000, 2,000 and 4,000 Hz. NHANES uses the first 1,000 Hz measurement. Exclude rows with any missing core air-conduction threshold, treating code 888 as unavailable. Encode retained NHANES no-response code 666 as 120 dB HL for these study inputs.
- OHHR contributes left and right rule-derived hearing loss type. Use threshold lines (`htl`) and retain eight core AC measurements. For the pinned OHHR version, the archived Task 2 subset is reconstructed by the presence of right-ear 500 Hz BC. This criterion describes the study view. The code masks the BC values and type labels for records outside that view. Within the view it applies the original ordered ear-specific AC/BC/ABG rules and masks unclassified labels.
- NHANES contributes left and right tympanogram type. Map source As and Ad to A, preserve B and C, and mask absent codes. The remaining input features are bilateral AC, BC, ABG, PTA4 and four tympanometry fields per ear. Source-unavailable modalities and labels remain missing so their masks apply during preprocessing and training.
