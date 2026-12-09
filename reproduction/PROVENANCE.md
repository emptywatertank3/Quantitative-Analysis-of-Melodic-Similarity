# Provenance and limitations

## Source revisions and software

- Mel2Word source revision used: `b1ed7f6f3636acd448ffaf869a4c9273cec31a68`.
- MCIC source revision used: `3da6d85184677a8446bfd94a7a4434788781c34c`.
- Yuan `music-copyright-expanded` source revision used: `701239a05afc7418141b5fcebdf1bc39d9a53410`.
- Python 3.12.14; Gensim 4.3.3; NumPy 1.26.4; SciPy 1.12.0; scikit-learn 1.5.2; music21 9.1.0; pandas 2.2.3.
- Yuan alternative exports were made manually with MuseScore 4.7.6 (default MIDI export settings).

## Method checks

- The reader-version diagnostic found consistency with the tie-merged V3 reader; V1/V2 did not preserve all expected supplementary dictionary counts. The production baseline remains the public MCIC MIDI processed by the current Mel2Word reader.
- Recounting BPE candidates from final encoded `midi['bped']` at strict count `>10` did not reproduce supplementary sizes 3,092 / 1,567 / 4,593, so that explanation was rejected.
- An ALL-feature `epochs=300` sensitivity run did not explain the raw metric gaps; the five-seed `epochs=5` reference remains the primary result.
- Per personal communication with the first author (2026), IDF uses MTC-FS + MCIC Full. For the Yuan alternative, the replaced Subset1 MCIC MIDI is used in the MCIC portion of that corpus.
- The committed Yuan-to-MCIC mapping file contains identifiers and case names only. Yuan `MelodySimilarity` values are joined from the raw source CSV at run time; a development check matched all 39 scores to the earlier mapping file within `1e-12`, with Yuan ID 14 excluded.

## Reproduction limits

- No author-provided Figure 3 raw-number table or original dictionary files were available.
- Supplementary and Figure 3 N=0 raw readings disagree; both are shown in the CSV.
- Pitch and ALL dictionary candidate/Full counts differ slightly from supplementary targets.
- Per personal communication with the first author (2026), components are normalized before combination; the scope of normalization statistics (per melody or across the corpus) remains unspecified, and this run assumes per-melody vectors.
- The sentence about using “the original source” for evaluation may refer to perceptual data rather than MIDI. Yuan-original output is therefore a sensitivity interpretation, not the default.
- Approximate graph readings should not be treated as exact target values.
