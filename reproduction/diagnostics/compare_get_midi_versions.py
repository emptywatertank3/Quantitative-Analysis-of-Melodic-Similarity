"""Compare historical MIDI readers and derived BPE dictionary sizes.

Inputs: config.json paths for current and historical mel2word modules; MTC-FS
archive/extracted MIDI, MCIC MIDI, cached M2W and candidate dictionaries; and
results_diagnostics/chord_warning_scan.json from scan_chord_warnings.py.
Outputs: event-count detail CSV, reader dictionary-size CSV, and diagnostic JSON
under results_diagnostics/ (plus an intermediate pickle that remains local).
Exact commands (from reproduction/):
  `python diagnostics/scan_chord_warnings.py`
  `python diagnostics/compare_get_midi_versions.py`
No Word2Vec training or evaluation is performed.
"""
from __future__ import annotations

import copy
import csv
import contextlib
import importlib.util
import io
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import music21
from music21 import midi, chord, note, stream

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "results_diagnostics"
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
current_path = Path(CFG["mel2word_module"]).resolve()
old_path = Path(CFG["mel2word_old_module"]).resolve()
if not old_path.is_file():
    raise FileNotFoundError(old_path)
sys.path.insert(0, str(current_path.parent))
spec = importlib.util.spec_from_file_location("mel2word_b27f856_diagnostic", old_path)
old = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(old)


def parse_both(path: Path):
    mf = midi.MidiFile(); mf.open(str(path)); mf.read(); mf.close()
    s = midi.translate.midiFileToStream(mf)
    old_mel = s.getElementsByClass("Part")[0].flatten().notes
    part = s.parts[0].flat
    raw_ties = sum(1 for ev in part.notes if getattr(ev, "tie", None) is not None)
    try:
        stripped = part.stripTies(inPlace=False)
    except Exception:
        stripped = part.stripTies()
    new_mel = [ev for ev in stripped.notes if ev.isNote or isinstance(ev, chord.Chord)]
    return old_mel, new_mel, raw_ties


directories = {
    "MTC-FS": HERE / "cache" / "MTC-FS-INST-2.0" / "midi_mono",
    "MCIC": Path(CFG["mcic_midi_dir"]),
}
summary = {"music21_version": music21.__version__, "tie_test": {}, "datasets": {}}
detail_path = OUT / "get_midi_event_count_details.csv"
old_mtc = []
with detail_path.open("w", newline="", encoding="utf-8") as fp:
    writer = csv.DictWriter(fp, fieldnames=["dataset", "filename", "old_events", "new_events", "delta_new_minus_old", "raw_tie_events"])
    writer.writeheader()
    for dataset, directory in directories.items():
        files = sorted(directory.glob("*.mid"))
        totals = Counter(); deltas = Counter(); differs = tiefiles = 0
        for idx, path in enumerate(files, 1):
            try:
                old_mel, new_mel, raw_ties = parse_both(path)
                old_n, new_n = len(old_mel), len(new_mel)
                if dataset == "MTC-FS":
                    record = {"f_name": path.name}
                    with contextlib.redirect_stdout(io.StringIO()):
                        for f in ("pitch", "rhythm", "all"):
                            record[f"M2W_{f}"] = old.get_M2W(old_mel, feat=f)
                    old_mtc.append(record)
            except Exception as exc:
                writer.writerow({"dataset": dataset, "filename": path.name, "old_events": "", "new_events": "", "delta_new_minus_old": "", "raw_tie_events": f"ERROR:{type(exc).__name__}"})
                totals["parse_errors"] += 1
                continue
            delta = new_n - old_n
            totals["old_events"] += old_n; totals["new_events"] += new_n
            totals["raw_tie_events"] += raw_ties
            deltas[delta] += 1; differs += old_n != new_n; tiefiles += raw_ties > 0
            writer.writerow({"dataset": dataset, "filename": path.name, "old_events": old_n, "new_events": new_n, "delta_new_minus_old": delta, "raw_tie_events": raw_ties})
            if idx % 1000 == 0:
                print(f"Parsed {dataset}: {idx}/{len(files)}", flush=True)
        summary["datasets"][dataset] = {
            "files": len(files), "old_event_total": totals["old_events"], "new_event_total": totals["new_events"],
            "files_with_different_event_count": differs, "delta_distribution_new_minus_old": dict(sorted(deltas.items())),
            "files_with_raw_tie_events": tiefiles, "raw_tie_event_count": totals["raw_tie_events"], "parse_errors": totals["parse_errors"],
        }
        print(dataset, summary["datasets"][dataset], flush=True)

# Deterministic probe: MIDI itself carries no explicit tie marker.
probe_stream = stream.Stream()
probe_stream.append(note.Note("C4", quarterLength=1)); probe_stream.append(note.Note("C4", quarterLength=1))
probe_path = OUT / "adjacent_same_pitch_tie_probe.mid"
probe_stream.write("midi", fp=str(probe_path))
mf = midi.MidiFile(); mf.open(str(probe_path)); mf.read(); mf.close()
probe = midi.translate.midiFileToStream(mf)
probe_notes = list(probe.parts[0].flat.notes)
summary["tie_test"] = {
    "synthetic_adjacent_same_pitch_note_count": len(probe_notes),
    "synthetic_tie_values": [str(getattr(ev, "tie", None)) for ev in probe_notes],
    "importer_synthesizes_tie_for_adjacent_same_pitch": any(getattr(ev, "tie", None) is not None for ev in probe_notes),
}

# Rebuild the old-get_midi M2W corpus once and save it for transparent reruns.
old_m2w_path = OUT / "old_get_midi_mtc_m2w.pkl"
with old_m2w_path.open("wb") as fp:
    pickle.dump(old_mtc, fp, protocol=pickle.HIGHEST_PROTOCOL)

# Current baseline sizes use the exact candidate dictionaries from the current BPE run.
new_mtc = pickle.load((HERE / "cache" / "mtc_m2w.pkl").open("rb"))
chord_scan = json.loads((OUT / "chord_warning_scan.json").read_text(encoding="utf-8"))
chord_names = set(chord_scan["datasets"]["MTC-FS"]["chord_files"])
candidate_dir = HERE / "cache" / "dictionaries"
size_rows = []

def counts_from_dictionary(feature: str, dictionary: dict, source: str):
    cfg = CFG["features"][feature]
    candidates = {k: v for k, v in dictionary.items() if "_" in k}
    full = old.get_customed_dictionary(
        candidates, dic_size=10**9, min_freq=cfg["sub_min_frequency"], max_length=cfg["sub_max_length"]
    )
    return {
        "feature": feature, "source_variant": source, "candidate_size": len(candidates),
        "full_size_q1_mode": len(full), "supplement_candidate_target": cfg["expected_candidate_vocab"],
        "supplement_full_target": cfg["expected_full_vocab"],
        "candidate_delta_vs_target": len(candidates) - cfg["expected_candidate_vocab"],
        "full_delta_vs_target": len(full) - cfg["expected_full_vocab"],
    }

def rebuild(data, feature: str, label: str):
    feat_code = CFG["features"][feature]["feature_option"]
    config = CFG["features"][feature]
    print(f"BPE start {label}/{feature}: n={len(data)}", flush=True)
    dictionary = old.BPE(
        copy.deepcopy(data), feat=feat_code, dic_size=10**9,
        min_freq=config["base_min_frequency"], max_length=config["base_max_length"],
    )
    row = counts_from_dictionary(feature, dictionary, label)
    size_rows.append(row)
    print("BPE size", row, flush=True)

for feature in ("pitch", "rhythm", "all"):
    cached = pickle.load((candidate_dir / f"{feature}_bpe_candidates.pkl").open("rb"))
    size_rows.append(counts_from_dictionary(feature, cached, "current_new_get_midi_baseline"))

# V1 is the flatten().notes implementation without chord support. Its BPE input
# excludes any file whose selected melody contains a Chord, because V1 would
# turn its M2W result into None. For chord-free files, V1 and V2 note extraction
# are equivalent (V2 is the saved b27f856 implementation).
v1_data = [row for row in old_mtc if row["f_name"] not in chord_names]
for feature in ("pitch", "rhythm", "all"):
    rebuild(v1_data, feature, "V1_flatten_notes_chord_files_excluded")

# V2 parser variant across all three features, no stripTies.
for feature in ("pitch", "rhythm", "all"):
    rebuild(old_mtc, feature, "V2_top_note_no_stripTies_b27f856")

summary["dictionary_sizes"] = size_rows
summary["chord_excluded_file_count"] = len(chord_names)
summary["v1_chord_free_training_file_count"] = len(v1_data)
summary["old_m2w_cache"] = str(old_m2w_path)
json_path = OUT / "get_midi_old_new_dictionary_diagnostics.json"
json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
with (OUT / "get_midi_old_new_dictionary_sizes.csv").open("w", newline="", encoding="utf-8") as fp:
    writer = csv.DictWriter(fp, fieldnames=size_rows[0].keys()); writer.writeheader(); writer.writerows(size_rows)
print(f"Wrote {json_path}", flush=True)
