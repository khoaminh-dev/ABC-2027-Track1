"""Read-only pre-push check for accidental datasets, oversized files and common secrets."""
from pathlib import Path
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main():
    paths = git("ls-files", "-z").decode("utf-8").strip("\0").split("\0")
    forbidden = {".h5", ".hdf5", ".npz", ".npy", ".pt", ".pth", ".ckpt", ".zip", ".7z", ".pem", ".key"}
    patterns = [rb"gh[pousr]_[A-Za-z0-9_]{30,}", rb"github_pat_[A-Za-z0-9_]{40,}",
                rb"sk-[A-Za-z0-9_-]{30,}", rb"AKIA[A-Z0-9]{16}",
                rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", rb"AIza[0-9A-Za-z_-]{35}"]
    problems, total, largest = [], 0, (0, "")
    for name in paths:
        path = Path(name)
        if name.startswith(("data/", "tmp/", ".env", "docs/")) or path.suffix.lower() in forbidden:
            problems.append((name, "excluded data/artifact/secret path"))
        if name.startswith("reports/") and path.suffix == ".ipynb":
            problems.append((name, "historical notebook snapshot"))
        blob = git("show", ":" + name)
        total += len(blob)
        largest = max(largest, (len(blob), name))
        if len(blob) > 50 * 1024**2:
            problems.append((name, "file larger than 50 MiB"))
        if path.suffix.lower() in {".py", ".ipynb", ".json", ".md", ".txt", ".yaml", ".yml"}:
            scan = blob
            if path.suffix.lower() == ".ipynb":
                notebook = json.loads(blob)
                for cell in notebook.get("cells", []):
                    for output in cell.get("outputs", []):
                        data = output.get("data", {})
                        for mime in list(data):
                            if mime.startswith("image/") and mime != "image/svg+xml":
                                del data[mime]
                scan = json.dumps(notebook, ensure_ascii=False).encode("utf-8")
            if any(re.search(pattern, scan) for pattern in patterns):
                problems.append((name, "possible secret; inspect locally (value not printed)"))
    if problems:
        for name, issue in problems:
            print(f"FAIL: {name}: {issue}")
        raise SystemExit(1)
    print(f"PASS: {len(paths)} staged/tracked files, {total / 2**20:.2f} MiB uncompressed")
    print(f"Largest: {largest[1]} ({largest[0] / 2**20:.2f} MiB)")
    print("No prohibited raw data/checkpoints, oversized files or common credential patterns found.")


if __name__ == "__main__":
    main()
