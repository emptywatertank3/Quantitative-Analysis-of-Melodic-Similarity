"""Count MIDI files whose selected melody contains a music21 Chord.

Inputs: config.json, configured mel2word.py, extracted MTC-FS MIDI, and MCIC MIDI.
Output: results_diagnostics/chord_warning_scan.json.
Exact command (from reproduction/): `python diagnostics/scan_chord_warnings.py`
This diagnostic reads MIDI files only; it does not train or evaluate models.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from music21 import chord, __version__ as music21_version

HERE = Path(__file__).resolve().parents[1]
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
module_path = Path(CFG["mel2word_module"]).resolve()
sys.path.insert(0, str(module_path.parent))
spec = importlib.util.spec_from_file_location("mel2word_chord_scan", module_path)
mel2word = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(mel2word)

sources = {
    "MTC-FS": HERE / "cache" / "MTC-FS-INST-2.0" / "midi_mono",
    "MCIC": Path(CFG["mcic_midi_dir"]),
}
result = {"music21_version": music21_version, "datasets": {}}
for name, folder in sources.items():
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".mid", ".midi"})
    chord_files, errors = [], []
    for i, path in enumerate(files, 1):
        try:
            melody = mel2word.get_midi(str(path))
            if any(isinstance(item, chord.Chord) for item in melody):
                chord_files.append(path.name)
        except Exception as exc:
            errors.append({"filename": path.name, "error": f"{type(exc).__name__}: {exc}"})
        if i % 2000 == 0 or i == len(files):
            print(f"{name}: scanned {i}/{len(files)}", flush=True)
    result["datasets"][name] = {
        "files_scanned": len(files),
        "files_with_selected_melody_chords": len(chord_files),
        "chord_files": chord_files,
        "parse_errors": errors,
    }
out = HERE / "results_diagnostics" / "chord_warning_scan.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Wrote {out}", flush=True)
