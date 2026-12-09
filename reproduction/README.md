# Figure 3 reproduction attempt

This folder contains the CPU reproduction runner and an audited summary of the attempt to recover the values behind Figure 3 of *Quantitative Analysis of Melodic Similarity in Music Copyright Infringement Cases*. The paper's raw Figure 3 data were not available, so plotted values in the comparison table are approximate readings. This is a reproduction attempt, not a claim of exact reproduction.

## What is included

- `run_reproduction.py`: main pipeline for MTC-FS/MCIC preprocessing, dictionaries, Word2Vec training, and evaluation.
- `run_seed_sensitivity.py`: five-seed ALL-feature reference run (`workers=1`, `PYTHONHASHSEED=0`).
- `check_inputs.py`, `setup_cpu.sh`, `run_all.sh`, `requirements.txt`: setup and input checks.
- `config.example.json`: template only. Copy to `config.json` and replace every `/path/to/...` with local paths. `config.json` is intentionally not tracked because it contains local filesystem paths.
- `RESULTS_SUMMARY.md`: scope, settings, key mismatches, and interpretation limits.
- `results/`: compact aggregate comparison/diagnostic CSVs. No case-level scores are included.

## Inputs you must obtain separately

1. MTC-FS-INST 2.0 archive with 18,109 `midi_mono` MIDI files.
2. MCIC MIDI files and the MCIC workbook.
3. `mel2word.py` from the public Mel2Word repository.
4. Yuan raw perceptual data and the case-to-score mapping CSV for Pearson evaluation.

The datasets and trained Word2Vec models are not included. Check their licenses and access terms at their source. This repository does not redistribute them.

## Run

Use Python 3.12 and `uv`. In this directory:

```sh
cp config.example.json config.json
# Edit config.json and set the six local input paths.
./run_all.sh
```

The initial run extracts and processes the MIDI corpus, trains models, and can take a long time. It uses CPU; no GPU is required. It needs internet access to install dependencies and several gigabytes of disk space. Keep inputs and generated caches/results local. Review `run_manifest.json` and the assumptions in `RESULTS_SUMMARY.md` before interpreting a run.

For the audited five-seed ALL reference, after setup and input configuration:

```sh
PYTHONHASHSEED=0 M2W_RESULTS_DIR="$PWD/results_seed_reference" .venv/bin/python run_seed_sensitivity.py
```

This five-seed reference uses `workers=1`; the single-run `config.example.json` preserves the original runner's `workers=3` setting. Do not compare it as if it were the same deterministic setup.

## Reproduction status

The public MCIC MIDI results are the baseline. Yuan-original MIDI results are an alternative sensitivity analysis and are not the default. See the consolidated CSV for paper readings, baseline means/SDs, and the Yuan alternative. The dictionary vocabulary counts do not fully match the supplementary targets, and several Figure 3 trends remain unexplained.
