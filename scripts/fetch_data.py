#!/usr/bin/env python3
"""Download, verify, and restore the data that are too large for Git.

All archives are attached to the GitHub release `paper-data-v1` of this
repository. Every archive is checked against the SHA-256 pinned below, and
every restored file against its own manifest. Existing files are never
overwritten: identical files are kept, and a file whose content differs is
reported and left unchanged.

    python scripts/fetch_data.py records        # raw records and large result files (results/)
    python scripts/fetch_data.py first-series   # first-series checkpoints and datasets (data/sample-complexity-v1/)
    python scripts/fetch_data.py second-series  # second-series checkpoints and datasets (results/multiteacher-counterfactual/)
    python scripts/fetch_data.py studies        # archives of the label-budget study, its follow-up,
                                                #   and the 810,000 extrapolation rows (then see README)
    python scripts/fetch_data.py index          # index of restored checkpoints used by the replay scripts
    python scripts/fetch_data.py all            # everything above, in this order

Archives are kept in downloads/ (ignored by Git), so a stage can be rerun
without downloading again. Run from any directory; paths are resolved from
the repository root.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
REPO = "mrioswilson/what-do-nns-learn-coloring"
TAG = "paper-data-v1"
BASE = f"https://github.com/{REPO}/releases/download/{TAG}/"
CACHE = ROOT / "downloads"

ASSETS = {
    "paper-records.tar.gz":
        ("46c06cdc501722db00d5339700a8e7140bede7003f68aa7770850aca562b3a3c", 289908342),
    "sample-complexity-native-v1-runtime.tar.gz":
        ("53e7755035910e28dc16f1448a5b697e88fa188a0e18ed4db74368b1b3d92ce7", 1145842922),
    "multiteacher-counterfactual-runtime.tar.gz":
        ("896b9eadf98514af5973c2a21c9807cc5c6e12e9fba746c20b5bd39614eeac9a", 395242995),
    "pedrorev-cf.tar.gz":
        ("8353b7135cefad7159832ad0b4df901a6e0cd6168e57b0872a49d041d84fe2cc", 115398845),
    "pedrorev-cf-followup.tar.gz":
        ("6a009a4abd5853b9e7259e82d3ee458bdbbff7a6720c99b1eada5559a67773bb", 8708945),
    "confirmatory-rows.tar.gz":
        ("ed1039ac91f572eeb4c0e5e5b06e630d08c6d407a24aceb28b14fd57233ac489", 145792662),
}
STUDY_PACKAGES = ("pedrorev-cf", "pedrorev-cf-followup", "confirmatory-rows")
STUDY_DIR = ROOT / "results/martin-artifacts-20261031/downloads"


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download(name, target=None):
    """Fetch one release asset into the cache (or `target`) and verify it."""
    digest, size = ASSETS[name]
    target = Path(target or CACHE / name)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == size and sha(target) == digest:
        print(f"verified  {target.relative_to(ROOT)}")
        return target
    partial = target.with_name(target.name + ".partial")
    print(f"download  {name} ({size / 2**20:.0f} MiB)", flush=True)
    request = urllib.request.Request(BASE + name, headers={"User-Agent": "what-do-nns-learn-coloring"})
    with urllib.request.urlopen(request, timeout=120) as source, partial.open("wb") as sink:
        shutil.copyfileobj(source, sink, 16 * 2**20)
    if partial.stat().st_size != size or sha(partial) != digest:
        raise RuntimeError(f"{name}: size or SHA-256 differs from the pinned value")
    partial.replace(target)
    print(f"verified  {target.relative_to(ROOT)}")
    return target


def safe_member(member, prefix):
    path = PurePosixPath(member.name)
    if not member.isfile() or path.is_absolute() or ".." in path.parts or not member.name.startswith(prefix):
        raise RuntimeError(f"unexpected archive member: {member.name}")
    return ROOT / member.name


def restore(archive, expected, prefix):
    """Extract the members listed in `expected` (path -> sha256) without overwriting."""
    written = kept = differing = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if member.name not in expected:
                continue
            target = safe_member(member, prefix)
            if target.exists():
                if sha(target) == expected[member.name]:
                    kept += 1
                else:
                    differing += 1
                    with tar.extractfile(member) as source:
                        incoming = source.read() if member.size < 64 * 2**20 else None
                    same_text = incoming is not None and \
                        incoming.replace(b"\r\n", b"\n") == target.read_bytes().replace(b"\r\n", b"\n")
                    note = " (line endings only)" if same_text else ""
                    print(f"kept the Git version of {member.name}{note}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".partial")
            with tar.extractfile(member) as source, partial.open("wb") as sink:
                shutil.copyfileobj(source, sink)
            if sha(partial) != expected[member.name]:
                partial.unlink()
                raise RuntimeError(f"SHA-256 mismatch in {member.name}")
            partial.replace(target)
            written += 1
    missing = [p for p in expected if not (ROOT / p).exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} files missing after restore, e.g. {missing[0]}")
    print(f"restored {written}, already present {kept}, kept with different content {differing}")


def stage_records():
    manifest = json.loads((ROOT / "results/RECORDS.json").read_text())
    expected = {f["path"]: f["sha256"] for f in manifest["files"]}
    restore(download("paper-records.tar.gz"), expected, "results/")
    # Two small runtimes stored as archives inside the records: the forty policies and
    # banks of the prospective study, and the weights used by the replays of Section 6.3.
    for index_path in ("results/paper-revision-20261030/runtime-index.json",
                       "results/integrated-paper-20261031/integration-runtime-index.json"):
        index = json.loads((ROOT / index_path).read_text())
        base = index.get("runtime_directory", "")
        expected = {p if p.startswith("data/") else f"{base}/{p}": f["sha256"]
                    for f in index["files"] for p in [f["path"]]}
        archive = index.get("archive", {}).get("path") or "results/integrated-paper-20261031/integration-replay-runtime.tar.gz"
        print(f"-- {archive}")
        restore(ROOT / archive, expected, "data/")


def stage_first_series():
    archive = download("sample-complexity-native-v1-runtime.tar.gz")
    # The original verified restorer of the first series, unchanged.
    subprocess.run([sys.executable, "scripts/fetch-sample-complexity.py", "--archive", str(archive)],
                   cwd=ROOT, check=True)


def stage_second_series():
    archive = download("multiteacher-counterfactual-runtime.tar.gz")
    name = "results/multiteacher-counterfactual/RUNTIME_MANIFEST.json"
    with tarfile.open(archive, "r:gz") as tar:
        manifest = json.loads(tar.extractfile(name).read())
    expected = {f["path"]: f["sha256"] for f in manifest["files"]}
    restore(archive, expected, "results/multiteacher-counterfactual/")


def stage_studies():
    for package in STUDY_PACKAGES:
        target = download(package + ".tar.gz", STUDY_DIR / (package + ".tar.gz"))
        sums = (STUDY_DIR / (package + ".SHA256SUMS")).read_text()
        if ASSETS[package + ".tar.gz"][0] not in sums:
            raise RuntimeError(f"{package}: archive hash not listed in its SHA256SUMS sidecar")
    print("Next: python scripts/integrated-release-restore.py  (verifies and restores every member)")


def stage_index():
    """Map each restored checkpoint hash to its local paths, as the replay scripts expect."""
    index = {}
    for base in ("data/sample-complexity-v1", "results/multiteacher-counterfactual", "data/coauthor-integration",
                 "results/multiteacher-degree-generalization/checkpoints", "data/paper-revision-20261030"):
        for path in sorted((ROOT / base).rglob("*.pt")) if (ROOT / base).exists() else []:
            index.setdefault(sha(path), []).append(str(path.resolve()))
    out = ROOT / "results/paper-revision-20261030/recovered-checkpoints.json"
    out.write_text(json.dumps(index, indent=2) + "\n")
    print(f"indexed {len(index)} distinct checkpoints in {out.relative_to(ROOT)}")


STAGES = {"records": stage_records, "first-series": stage_first_series, "second-series": stage_second_series,
          "studies": stage_studies, "index": stage_index}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=[*STAGES, "all"])
    args = parser.parse_args()
    for name, stage in STAGES.items():
        if args.stage in (name, "all"):
            print(f"== {name}")
            stage()


if __name__ == "__main__":
    main()
