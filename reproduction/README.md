# Figure 3 reproduction attempt

**Reference result: `run_seed_sensitivity.py` (ALL feature, five seeds, `workers=1`, `PYTHONHASHSEED=0`).** `run_all.sh` runs the full pipeline once with `workers=3`; treat that nondeterministic run as a setup check only, not as the reference result.

This folder documents an audited attempt to recover the values behind Figure 3 of *Quantitative Analysis of Melodic Similarity in Music Copyright Infringement Cases*. The paper's raw Figure 3 data were not available, so graph readings are approximate. This is a reproduction attempt, not a claim of exact reproduction.

## Included

- `run_reproduction.py`: preprocessing, dictionaries, Word2Vec training, and evaluation.
- `run_seed_sensitivity.py`: five-seed ALL-feature reference runner.
- `build_perceptual_mapping.py`: joins Yuan source scores to the committed ID-only case map at run time.
- `check_inputs.py`, setup scripts, and pinned direct dependencies.
- `diagnostics/`: BPE frequency recount, MIDI-reader dictionary-size diagnostic, dictionary-truncation key-set check, and Youden-threshold diagnostic.
- `RESULTS_SUMMARY.md`, `PROVENANCE.md`, and aggregate CSVs under `results/`.
- `config.example.json`: template only. Copy to `config.json` and replace the path placeholders. The actual `config.json` is ignored because it contains local paths.

## Inputs

Obtain the following separately and configure their paths in `config.json`:

1. MTC-FS-INST 2.0 archive containing 18,109 `midi_mono` MIDI files.
2. MCIC MIDI files and the MCIC workbook.
3. `mel2word.py` from the public Mel2Word repository.
4. Yuan raw data CSV containing `stimuli ID` and `MelodySimilarity`.
5. For the reader-version diagnostic only, `mel2word_old_module`. In the Mel2word repository, create it with `git show b27f856:mel2word.py > mel2word_b27f856.py` and set its path in `config.json`.

The ID-only map `data/mcic_yuan_mapping_ids.csv` is included. It has 39 matched cases and Yuan ID 14 marked excluded; it contains no perceptual scores. At run time, the pipeline joins those IDs to `MelodySimilarity` in the Yuan CSV and checks that there are 39 matched cases. If `perceptual_mapping_csv` is set in `config.json`, the input check also verifies that the joined scores equal that legacy mapping file. The legacy mapping is optional and is not needed for a clean run.

Datasets, trained Word2Vec models, caches, and manually exported MuseScore MIDI files are not included or redistributed. Check source licenses and access terms.

## Run

Use Python 3.12 and `uv`. In this directory:

```sh
cp config.example.json config.json
# Edit config.json and set the five source-data/code paths.
./setup_cpu.sh
```

`setup_cpu.sh` installs the dependencies and runs `.venv/bin/python check_inputs.py`.

For one full, nondeterministic setup run (`workers=3`):

```sh
./run_all.sh
```

This full run can take a long time, needs internet access to install dependencies and several gigabytes of disk space, and uses CPU. It is not the reported reference result.

For the deterministic five-seed reference, after dependencies and inputs are ready:

```sh
PYTHONHASHSEED=0 M2W_RESULTS_DIR="$PWD/results_seed_reference" .venv/bin/python run_seed_sensitivity.py
```

The reference run uses seeds 1–5 and `workers=1`.

## Results and diagnostic provenance

- `results/figure3_consolidated_comparison.csv` contains paper graph readings, five-seed MCIC baseline results, and Yuan-original alternative columns. The MCIC values are derived from the five-seed outputs. The Yuan-original columns were produced by a separate evaluation script using manually exported MuseScore MIDI files; that script and those local exports are not included in this PR. Treat those columns as a reported sensitivity result, not a directly rerunnable output from the files here.
- `results/bpe_candidate_size_counts.csv` is produced by `diagnostics/recount_bpe_final_freq.py`.
- `results/midi_reader_dictionary_sizes.csv` is produced by `diagnostics/compare_get_midi_versions.py`.
- `results/dictionary_truncation_check.csv` is produced by `diagnostics/check_dictionary_truncation.py`.
- `results/seed_mean_paper_gaps.csv` and `results/paper_reference_values.csv` are compact aggregate tables from the archived analysis; case-level similarity inputs and the report-building script are not included.

Run manifests and intermediate outputs are local. Keep them out of commits; `.gitignore` excludes configs, caches, models, and generated `results_*` folders. The tracked `results/` directory contains only compact aggregate tables.
