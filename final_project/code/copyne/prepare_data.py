#!/usr/bin/env python3
"""Prepare the AISHELL-1 *test* audio that CopyNE evaluates on.

The CopyNE repo ships json manifests and vocabularies but not the audio. Evaluation only needs the
20 test speakers (S0764..S0916, ~600 MB), extracted from the canonical AISHELL-1 archive (15.58 GB).

Steps:
  1. Find the 20 test speakers in test-ne.json and test_addne.json.
  2. Reuse pre-cached per-speaker tarballs in --tarballs-dir if present; otherwise download
     data_aishell.tgz (resumable across working OpenSLR mirrors or Hugging Face mirror) and
     extract ONLY the 20 test speaker tarballs into --tarballs-dir.
  3. Unpack those 20 tarballs into <repo>/data_to_upload/data_aishell/wav/test/<spk>/.
  4. Rewrite manifest `wav` paths via upstream scripts/change_wav_path.py and write gold `.text`.
  5. Verify 0 missing wav files across all manifests; optionally delete data_aishell.tgz (--delete-archive).

Examples:
    python prepare_data.py --repo work/CopyNE --delete-archive
    python prepare_data.py --repo work/CopyNE --source openslr
    python prepare_data.py --repo work/CopyNE --tarballs-dir /content/drive/MyDrive/aishell_test_speakers
"""
import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

MANIFESTS = ["test-ne.json", "test_addne.json"]   # entity-rich subset (2244 utts) and full test set (7176 utts)
ARCHIVE_NAME = "data_aishell.tgz"
EXPECTED_ARCHIVE_BYTES = 15582913665
OPENSLR_MIRRORS = [
    "https://www.openslr.org/resources/33/data_aishell.tgz",
    "https://openslr.elda.org/resources/33/data_aishell.tgz",
    "https://openslr.magicdatatech.com/resources/33/data_aishell.tgz",
]
HF_MIRROR_REPO = "JazerJu/aishell1-full-slr33"


def read_jsonl(p):
    with open(p, encoding="utf8") as f:
        return [json.loads(l) for l in f if l.strip()]


def speakers_of(manifests):
    spk = []
    for m in manifests:
        for d in read_jsonl(m):
            s = re.search(r"/(S\d{4})/", d["wav"]).group(1)
            if s not in spk:
                spk.append(s)
    return sorted(spk)


def extract(tar_path, dest, members=None):
    with tarfile.open(tar_path) as t:
        try:                                   # safe extraction filter (Python >= 3.12 / 3.11.4+)
            t.extractall(dest, members=members, filter="data")
        except TypeError:
            t.extractall(dest, members=members)


def resolve_cached_tarball(tarballs_dir, speaker):
    """Find SXXXX.tar.gz directly in tarballs_dir or under data_aishell/wav/."""
    for cand in (
        tarballs_dir / f"{speaker}.tar.gz",
        tarballs_dir / "data_aishell" / "wav" / f"{speaker}.tar.gz",
    ):
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def download_resumable(url, dest):
    if shutil.which("curl"):
        subprocess.run(
            ["curl", "-fSL", "-C", "-", "--retry", "3", "--retry-delay", "5", url, "-o", str(dest)],
            check=True,
        )
        return
    import requests

    existing = dest.stat().st_size if dest.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        if existing > 0 and r.status_code == 416:
            return
        r.raise_for_status()
        mode = "ab" if (existing > 0 and r.status_code == 206) else "wb"
        with open(dest, mode) as f:
            for chunk in r.iter_content(1 << 20):
                if chunk:
                    f.write(chunk)


def fetch_openslr_archive(cache):
    tgz = cache / ARCHIVE_NAME
    if tgz.is_file() and tgz.stat().st_size == EXPECTED_ARCHIVE_BYTES:
        print(f"using cached archive: {tgz}")
        return tgz
    last_err = None
    for url in OPENSLR_MIRRORS:
        print(f"downloading {url} -> {tgz}")
        try:
            download_resumable(url, tgz)
            if tgz.is_file() and tgz.stat().st_size == EXPECTED_ARCHIVE_BYTES:
                return tgz
            raise RuntimeError(
                f"archive size mismatch after {url}: got {tgz.stat().st_size if tgz.exists() else 0}, "
                f"expected {EXPECTED_ARCHIVE_BYTES}"
            )
        except Exception as exc:
            print(f"mirror failed ({url}): {exc}", file=sys.stderr)
            last_err = exc
    sys.exit(f"ERROR: all OpenSLR mirrors failed. Last error: {last_err}")


def fetch_hf_archive(cache):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        HF_MIRROR_REPO,
        ARCHIVE_NAME,
        repo_type="dataset",
        local_dir=str(cache),
    )
    tgz = Path(path)
    if tgz.stat().st_size != EXPECTED_ARCHIVE_BYTES:
        sys.exit(f"ERROR: HF archive size {tgz.stat().st_size} != expected {EXPECTED_ARCHIVE_BYTES}")
    return tgz


def extract_speaker_tarballs(tgz, speakers, tarballs_dir):
    tarballs_dir.mkdir(parents=True, exist_ok=True)
    members = [f"data_aishell/wav/{s}.tar.gz" for s in speakers]
    print(f"extracting {len(members)} speaker tarballs from {tgz} -> {tarballs_dir}")
    subprocess.run(
        ["tar", "-xzf", str(tgz), "-C", str(tarballs_dir), "--strip-components=2"] + members,
        check=True,
    )
    tars = []
    for s in speakers:
        p = resolve_cached_tarball(tarballs_dir, s)
        if not p:
            sys.exit(f"ERROR: missing extracted speaker tarball for {s} in {tarballs_dir}")
        tars.append(p)
    return tars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="path to the cloned CopyNE repo")
    ap.add_argument("--source", choices=["hf", "openslr"], default="hf")
    ap.add_argument("--download-dir", default=None, help="where downloads are kept (default: <repo>/../audio_cache)")
    ap.add_argument("--tarballs-dir", default=None, help="dir of pre-cached S0764..S0916 .tar.gz speaker archives")
    ap.add_argument("--delete-archive", action="store_true", help="delete data_aishell.tgz after verifying 0 missing wavs")
    a = ap.parse_args()

    repo = Path(a.repo).resolve()
    data = repo / "data_to_upload"
    ds = data / "aishell_dataset"
    cache = Path(a.download_dir or repo.parent / "audio_cache").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    tarballs_dir = Path(a.tarballs_dir).resolve() if a.tarballs_dir else (cache / "test_speakers")
    wav_dir = data / "data_aishell" / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    manifests = [ds / m for m in MANIFESTS]
    spk = speakers_of(manifests)
    print(f"{len(spk)} test speakers: {spk[0]} .. {spk[-1]}")

    archive_used = None
    audio_ready = all(
        (wav_dir / "test" / s).is_dir() and any((wav_dir / "test" / s).glob("*.wav"))
        for s in spk
    )
    if not audio_ready:
        cached_tars = [resolve_cached_tarball(tarballs_dir, s) for s in spk]
        if all(cached_tars):
            print(f"using {len(cached_tars)} pre-cached speaker tarballs from {tarballs_dir}")
            tars = cached_tars
        else:
            archive_used = fetch_openslr_archive(cache) if a.source == "openslr" else fetch_hf_archive(cache)
            tars = extract_speaker_tarballs(archive_used, spk, tarballs_dir)
        for t in tars:
            extract(t, wav_dir)     # each tarball unpacks to <split>/<speaker>/*.wav
    else:
        print("audio already extracted")

    # Reuse the upstream helper so the manifests end up exactly as the README expects.
    sp = importlib.util.spec_from_file_location("cwp", repo / "scripts" / "change_wav_path.py")
    cwp = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(cwp)
    for m in manifests:
        cwp.change_wav_path(str(m), str(data))

    missing = 0
    for m in manifests:
        rows = read_jsonl(m)
        miss = [d["wav"] for d in rows if not Path(d["wav"]).exists()]
        missing += len(miss)
        with open(m.with_suffix(".text"), "w", encoding="utf8") as f:     # gold transcripts, "key text"
            for d in rows:
                f.write(f"{d['key']} {d['txt']}\n")
        print(f"{m.name}: {len(rows)} utterances, {len(miss)} missing wav, gold -> {m.with_suffix('.text').name}")
    if missing:
        sys.exit(f"ERROR: {missing} wav files not found. Check the extraction layout under {wav_dir}")

    if a.delete_archive:
        for tgz_cand in (archive_used, cache / ARCHIVE_NAME):
            if tgz_cand and tgz_cand.is_file():
                tgz_cand.unlink()
                print(f"deleted archive: {tgz_cand}")

    print("OK")


if __name__ == "__main__":
    main()
