# Figure 3: reproduction attempt and remaining differences

**Status:** audited attempt; exact Figure 3 raw values were not recovered. Paper values below are approximate graph readings, except where explicitly sourced from the supplement. The detailed table in `results/figure3_consolidated_comparison.csv` covers all 45 unique Figure 3 conditions across the three panels.

## Reference settings

- **Baseline inputs:** public MCIC MIDI; 108 Full cases and 39 Subset1 perceptual cases. Yuan ID 14 (Vargas v. Pfizer) is excluded from the 39-case mapping.
- **Labels:** per personal communication with the first author (2026), the 10 included MCIC cases with `Decision = -` were treated as positive (1).
- **Perceptual mapping:** Yuan raw data `MelodySimilarity`, case-level values aggregated across 23 melody-only participants as reported by Yuan et al.; 39 case/title matches were checked. Yuan data are 1–5, while paper footnote 11 says 0–5. Pearson correlation is invariant to this constant shift.
- **IDF corpus:** per personal communication with the first author (2026), MTC-FS plus MCIC Full-Dataset melodies were used.
- **TF/IDF:** per personal communication with the first author (2026), TF-IDF was computed with `TfidfVectorizer`; IDF was read from `vectorizer.idf_`; TF was recovered by dividing TF-IDF by IDF. Per-token weights were looked up by token string and applied at each token occurrence.
- **Word2Vec:** `vector_size=512`, `window=10`, `min_count=2`, `sg=1`; unspecified settings follow Gensim defaults. Reference runs used Gensim 4.3.3, `epochs=5`, `negative=5`. Five-seed reference: seeds 1–5, `workers=1`, `PYTHONHASHSEED=0`. The earlier v4 single run used `workers=3` and is not the reference result.
- **Weight normalization:** `per_component` is primary, based on personal communication with the first author (2026) that components are normalized before combination; `after_combine` is retained as a comparison. The implementation assumes per-melody normalization; whether normalization statistics were computed per melody or across the corpus remains unspecified.
- **Metrics:** scores rounded to 10 decimals before AUC, threshold/accuracy, and Pearson calculations. Accuracy uses the best accuracy over tested score thresholds with the pipeline's tie rule; threshold candidate and label details are documented in the run manifest. That tie rule is an implementation choice, not a recovered author setting.

## Key outcomes

### Dictionary sizes

| Feature | Candidate count observed | Supplement target | Full dictionary observed | Supplement target |
|---|---:|---:|---:|---:|
| Pitch | 4,838 | 4,846 | 2,395 | 2,399 |
| Rhythm | 2,413 | 2,413 | 1,184 | 1,184 |
| ALL | 7,403 | 7,379 | 3,128 | 3,112 |

The supplementary base/final dictionary sizes 3,092 / 1,567 / 4,593 (Pitch/Rhythm/ALL) are not reproduced by the final-frequency recount hypothesis. Recounting candidate frequencies in the final BPE-encoded corpus yields 4,577 / 2,278 / 7,135 candidates above the strict `count > 10` cutoff. The base dictionary is truncated to the supplementary size (3,092/1,567/4,593) only to mirror the reported setting. N=100/500/1000 token sets were verified to be identical when drawn from the untruncated candidates, and the Full dictionary is drawn from the candidates directly, so no reported result depends on this truncation.

### Remaining Figure 3 gaps

- Raw Full-Dataset AUC trend across dictionary sizes remains different from the paper readings.
- Raw Subset1 Pearson at the Full dictionary remains different.
- The supplement's weighted N=0 Full-Dataset accuracy readings (about 0.55–0.60) fall below 0.611, the majority-class accuracy for 42 positive and 66 negative cases. Thus those readings cannot be the maximum threshold accuracy under the reported binary labels; the discrepancy remains unresolved.
- N=0 has a reference-source discrepancy: the w=None-only supplementary readings differ from the raw point drawn in Figure 3 for all three panels. The comparison CSV keeps both columns; the supplementary w=None reading is used as the N=0 raw reference.

### Normalization-order diagnostic

`per_component` is the primary interpretation; `after_combine` is diagnostic only. In ALL / TV×TF×IDF, after-combine normalization produced negative weight fractions and near-zero song weight sums for Robust (46.10% negative, 1.39% near-zero), Quantile Gaussian (48.67%, 2.96%), and Z-score (54.31%, 91.67%); it also produced 9, 26, and 530 zero vectors, respectively. For example, Full-Dataset ALL/N1000/Robust AUC was 0.471 after-combine versus 0.640 per-component. This association does not establish the cause of the paper mismatch. Per-component eliminated zero vectors for these examples but still allowed some negative weights.

### Yuan-original alternative

The supplementary phrase “For evaluation, the original source is used” was interpreted as a diagnostic alternative: the 39 Subset1 MCIC cases were replaced with Yuan-source scores exported to MIDI by MuseScore 4.7.6. The public MCIC MIDI remains the baseline. This alternative includes export and source-transcription differences. Across the 78 files, 21 interval sequences differed substantively; many other pitch-class differences were consistent with transposition. This sensitivity analysis brings raw Subset1 Pearson at N=0 and N=100 close to the supplement, but does not resolve the Full-dictionary Pearson gap or raw Full AUC trend.

## Uncertainty notes

- Five-seed means are reported with sample standard deviation (not confidence intervals); maximum MCIC Figure 3 condition SD was 0.01056.
- Approximate sampling-error calculations in earlier notes used Hanley–McNeil for AUC and Fisher's z for Pearson; they are rough theoretical references, not intervals estimated by resampling the observed cases.

## Included aggregate artifacts

- `results/figure3_consolidated_comparison.csv`: paper readings and MCIC/Yuan results (mean and seed SD) for all 45 unique conditions.
- `results/seed_mean_paper_gaps.csv`: gaps and flags for all raw and weighted seed-mean conditions.
- `results/paper_reference_values.csv`: graph/supplement reference readings and sources.
- `results/bpe_candidate_size_counts.csv`: candidate frequency recount.
- `results/midi_reader_dictionary_sizes.csv`: V1/V2/V3 MIDI-reader vocabulary-size diagnostic.
- `results/dictionary_truncation_check.csv`: nine base-versus-candidate token-set checks; all passed. `data/mcic_yuan_mapping_ids.csv` stores case IDs only; `build_perceptual_mapping.py` joins the source score at run time.

Raw datasets, models, caches, and per-case similarity scores are not redistributed.
