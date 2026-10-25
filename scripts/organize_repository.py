"""One-time, recoverable notebook path migration; never rewrite notebook contents."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
MOVES = {
    "notebooks/baseline.ipynb": "notebooks/baselines/01_historical_072_train.ipynb",
    "notebooks/baseline_latest.ipynb": "notebooks/baselines/02_ensemble_08177_restore.ipynb",
    "notebooks/main.ipynb": "notebooks/experiments/01_cnn_tcn_sweep.ipynb",
    "notebooks/ignored_supervision.ipynb": "notebooks/experiments/02_ignored_supervision.ipynb",
    "notebooks/01_EDA_Colab.ipynb": "notebooks/analysis/01_eda.ipynb",
    "notebooks/chute04_analysis.ipynb": "notebooks/analysis/02_fall_error_analysis.ipynb",
    "notebooks/03_RunAll_Colab.ipynb": "notebooks/archive/03_run_all_legacy.ipynb",
}


def contained(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT.resolve()) or path == ROOT.resolve():
        raise ValueError("Migration target must be a file inside this repository.")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    moves = []
    for old, new in MOVES.items():
        source, destination = contained(old), contained(new)
        if source.exists() and destination.exists():
            raise FileExistsError(f"Both paths exist; refusing to overwrite: {old}, {new}")
        if source.exists():
            moves.append((source, destination))
        elif not destination.exists():
            raise FileNotFoundError(old)
    if not moves:
        print("Notebook migration already applied.")
        return
    print(json.dumps(MOVES, indent=2))
    if not args.apply:
        return
    backup = contained("tmp/repository_reorganization_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    backup.mkdir(parents=True, exist_ok=False)
    evidence = []
    for source, destination in moves:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.rename(destination)
        if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
            raise IOError("Notebook changed during move.")
        evidence.append({"from": str(source.relative_to(ROOT)), "to": str(destination.relative_to(ROOT)), "sha256": digest})
    edited = []
    paths = [*ROOT.joinpath("scripts").glob("*.py"), *ROOT.joinpath("pipeline").rglob("*.py"),
             *ROOT.joinpath("pipeline").rglob("*.md")]
    for path in paths:
        if path.resolve() == Path(__file__).resolve():
            continue
        original = path.read_text(encoding="utf-8")
        updated = original
        for old, new in MOVES.items():
            updated = updated.replace(old, new)
        updated = updated.replace('ROOT / "notebooks" / "01_EDA_Colab.ipynb"',
                                  'ROOT / "notebooks/analysis/01_eda.ipynb"')
        if updated != original:
            saved = backup / path.relative_to(ROOT)
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, saved)
            path.write_text(updated, encoding="utf-8")
            edited.append(str(path.relative_to(ROOT)))
    (backup / "migration.json").write_text(json.dumps({"notebooks": evidence, "updated_references": edited}, indent=2), encoding="utf-8")
    print(f"Moved {len(moves)} notebooks without changing bytes; updated {len(edited)} reference files.")
    print(f"Reference backups / notebook hashes: {backup}")


if __name__ == "__main__":
    main()
