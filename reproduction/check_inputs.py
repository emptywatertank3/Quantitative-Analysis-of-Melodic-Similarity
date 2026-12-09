"""Fast, read-only check of the local reproduction inputs."""
import json
import tarfile
from pathlib import Path

CONFIG = Path(__file__).with_name("config.json")
config = json.loads(CONFIG.read_text(encoding="utf-8"))

required = [
    Path(config["mtc_archive"]),
    Path(config["mel2word_module"]),
    Path(config["mcic_midi_dir"]),
    Path(config["mcic_metadata_xlsx"]),
    Path(config["yuan_csv"]),
]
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
print("This check does not extract the archive or start training.")
