"""Fast, read-only check of the local reproduction inputs."""
import json
import tarfile
from pathlib import Path

from build_perceptual_mapping import build_perceptual_mapping

CONFIG = Path(__file__).with_name("config.json")
HERE = CONFIG.parent
config = json.loads(CONFIG.read_text(encoding="utf-8"))

required = [
    Path(config["mtc_archive"]),
    Path(config["mel2word_module"]),
    Path(config["mcic_midi_dir"]),
    Path(config["mcic_metadata_xlsx"]),
    Path(config["yuan_csv"]),
    Path(config.get("perceptual_mapping_ids_csv", "data/mcic_yuan_mapping_ids.csv")),
]
required = [p if p.is_absolute() else HERE / p for p in required]
legacy_mapping = config.get("perceptual_mapping_csv", "")
if legacy_mapping:
    legacy_path = Path(legacy_mapping)
    if not legacy_path.is_absolute():
        legacy_path = HERE / legacy_path
    required.append(legacy_path)
missing = [str(path) for path in required if not path.exists()]
if missing:
    raise SystemExit("Missing input(s):\n" + "\n".join(missing))

archive = Path(config["mtc_archive"])
prefix = "MTC-FS-INST-2.0/midi_mono/"
with tarfile.open(archive, "r:gz") as tar:
    midi_files = [
        member for member in tar.getmembers()
        if member.isfile() and member.name.startswith(prefix)
        and member.name.lower().endswith((".mid", ".midi"))
    ]

expected = config["expected_mtc_midi_mono_files"]
if len(midi_files) != expected:
    raise SystemExit(f"Expected {expected} midi_mono files, found {len(midi_files)}")

print(f"Inputs found. MTC-FS-INST 2.0 midi_mono files: {len(midi_files)}")
print("Mel2Word module and MCIC files are present.")
ids_path = Path(config.get("perceptual_mapping_ids_csv", "data/mcic_yuan_mapping_ids.csv"))
if not ids_path.is_absolute():
    ids_path = HERE / ids_path
legacy_path = Path(legacy_mapping) if legacy_mapping else None
if legacy_path is not None and not legacy_path.is_absolute():
    legacy_path = HERE / legacy_path
mapping = build_perceptual_mapping(Path(config["yuan_csv"]), ids_path, legacy_path)
assert len(mapping) == 39
print("Yuan-to-MCIC mapping validated: 39 matched cases; ID 14 excluded.")
print("This check does not extract the archive or start training.")
