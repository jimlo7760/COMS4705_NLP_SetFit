"""Export small results (CSV/JSON/figures), excluding model weights and caches.

Run: python experiments/package_followup.py
Download final_followup_results.zip from the repository root.
"""
from pathlib import Path
import argparse
import zipfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--destination", type=Path)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = (args.source or root / "results" / "final_followup").resolve()
    destination = args.destination or root / "final_followup_results.zip"
    if not source.exists():
        raise SystemExit(f"Missing results folder: {source}")
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(source.rglob("*")):
            if path.is_file() and "checkpoints" not in path.relative_to(source).parts:
                z.write(path, Path("results") / source.name / path.relative_to(source))
        logs = root / "results" / "followup_logs"
        for path in sorted(logs.glob("*.txt")):
            z.write(path, Path("results") / "followup_logs" / path.name)
    print(destination.resolve())
    print("Model checkpoints are excluded. Keep the VM disk or back them up separately until test evaluation is complete.")


if __name__ == "__main__":
    main()
