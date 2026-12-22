"""Transcribe audio files with dettato and print the notes as JSON (run in dettato's environment).

4-FAW runs this file with the Python of dettato's own environment (made by
`faw dettato setup`), so it uses only the standard library and dettato itself:

    python -I dettato_runner.py [--device cuda] [--weights DIR] a.wav b.wav ...
    python -I dettato_runner.py --check [--weights DIR]
    python -I dettato_runner.py --download --weights DIR

The last line printed is one JSON object: {"ok": true, "files": {path: {"tracks": [...],
"info": {...}}}}. Each track is {"name", "program", "is_drum", "notes"} with notes as
[onset s, end s, MIDI pitch, velocity].
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys

REPOS = ("kobimusic/dettato", "kobimusic/dettato-evidence", "kobimusic/dettato-grouper", "kobimusic/dettato-drums")


def _result(obj: dict) -> None:
    print(json.dumps(obj), flush=True)


def check(weights: str | None) -> dict:
    out: dict = {"python": sys.version.split()[0]}
    try:
        out["dettato"] = importlib.metadata.version("dettato")
    except importlib.metadata.PackageNotFoundError:
        out["dettato"] = None
    try:
        import torch

        out["torch"] = torch.__version__
        out["cuda"] = bool(torch.cuda.is_available())
    except Exception as e:  # noqa: BLE001
        out["torch"] = None
        out["torch_error"] = str(e)
    if weights:
        out["weights"] = weights
        out["missing_weights"] = [r.split("/", 1)[1] for r in REPOS if not os.path.isfile(os.path.join(weights, r.split("/", 1)[1], "config.json"))]
    out["ok"] = bool(out["dettato"] and out["torch"] and not out.get("missing_weights"))
    return out


def download(weights: str) -> dict:
    from huggingface_hub import snapshot_download

    for repo in REPOS:
        path = snapshot_download(repo, local_dir=os.path.join(weights, repo.split("/", 1)[1]))
        print(f"{repo} -> {path}", flush=True)
    return {"ok": True, "weights": weights}


def transcribe(files: list[str], device: str | None) -> dict:
    from dettato import Dettato

    model = Dettato.from_pretrained(device)
    out = {}
    for f in files:
        res = model.transcribe(f)
        out[f] = {
            "seconds": float(res.seconds),
            "info": json.loads(json.dumps(res.info, default=str)),
            "tracks": [
                {"name": t.name, "program": int(t.program), "is_drum": bool(t.is_drum), "notes": [[float(a), float(b), int(p), int(v)] for a, b, p, v in t.notes]}
                for t in res.tracks
            ],
        }
        print(f"transcribed {f}", file=sys.stderr, flush=True)
    return {"ok": True, "files": out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--weights", help="a folder holding the four model repos (DETTATO_WEIGHTS)")
    ap.add_argument("--device")
    a = ap.parse_args(argv)
    if a.weights and not a.download and os.path.isdir(a.weights):
        os.environ["DETTATO_WEIGHTS"] = a.weights
    try:
        if a.check:
            _result(check(a.weights))
        elif a.download:
            _result(download(a.weights))
        else:
            _result(transcribe(a.files, a.device))
    except Exception as e:  # noqa: BLE001
        _result({"ok": False, "error": f"{type(e).__name__}: {e}"})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
