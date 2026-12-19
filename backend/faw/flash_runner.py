"""Run ACE Music V1 Flash once, inside Flash's own Python environment.

4-FAW's built-in Flash engine starts this script with the Python of the Flash
environment that `faw flash setup` makes (Python 3.12 or newer, with the official
`acemusic` package and PyTorch). It never imports 4-FAW, so it runs on its own.

It uses the official, Apache-2.0 `acemusic` code the way that package's own
`python -m acemusic.generate` does: start the language-model worker and the
DiT/decoder worker, run one session, save music.wav, stop both workers. The models
leave GPU memory when this process ends, so nothing stays loaded between renders.
Unlike that command, it also passes tempo, key and metre, as the Flash service does.

Modes (one per run):
  --check                    print what is installed, as JSON
  --download                 download the model folders from Hugging Face
  --request FILE --out DIR   render one song described by a JSON request

The last line printed to stdout is always one JSON object with the result.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import signal
import sys
from pathlib import Path

# The folders the PyTorch audio worker and the Transformers language model read.
MODEL_FOLDERS = ("lm", "dit", "decoder")


def _result(obj: dict) -> None:
    print(json.dumps(obj, ensure_ascii=False), flush=True)


def _stop_on_signal() -> None:
    """Turn a stop request into KeyboardInterrupt, so the workers are closed in `finally`."""

    def handler(signum, frame):  # noqa: ARG001
        raise KeyboardInterrupt(f"signal {signum}")

    for name in ("SIGTERM", "SIGBREAK", "SIGINT"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, handler)
            except (OSError, ValueError):
                pass


def check(models: Path) -> dict:
    out: dict = {"python": sys.version.split()[0], "models": str(models)}
    try:
        out["acemusic"] = importlib.metadata.version("acemusic")
    except importlib.metadata.PackageNotFoundError:
        out["acemusic"] = None
    try:
        import torch

        out["torch"] = torch.__version__
        out["cuda"] = bool(torch.cuda.is_available())
        if out["cuda"]:
            out["gpu"] = torch.cuda.get_device_name(0)
            out["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except Exception as e:  # noqa: BLE001
        out["torch"] = None
        out["torch_error"] = str(e)
    out["flash_linear_attention"] = importlib.util.find_spec("fla") is not None
    out["triton"] = importlib.util.find_spec("triton") is not None
    out["vllm"] = importlib.util.find_spec("vllm") is not None
    out["compressed_tensors"] = importlib.util.find_spec("compressed_tensors") is not None
    out["missing_models"] = [f for f in MODEL_FOLDERS if not (models / f / "config.json").is_file()]
    out["ok"] = bool(out["acemusic"] and out["torch"] and not out["missing_models"])
    return out


def download(models: Path, repo: str, revision: str | None) -> dict:
    from huggingface_hub import snapshot_download  # installed with transformers

    models.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=repo,
        revision=revision or None,
        allow_patterns=[f"{f}/*" for f in MODEL_FOLDERS] + ["LICENSE*", "README*"],
        local_dir=str(models),
    )
    missing = [f for f in MODEL_FOLDERS if not (models / f / "config.json").is_file()]
    return {"ok": not missing, "path": str(path), "missing_models": missing}


def render(args: argparse.Namespace) -> dict:
    from acemusic.audio_output import committed_pcm, write_wav
    from acemusic.backend import worker_commands
    from acemusic.options import validate_options
    from acemusic.pipeline import Pipeline
    from acemusic.session import Session
    from acemusic.timeline import SAMPLE_RATE

    req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    values = {
        "caption": req.get("caption") or "",
        "lyrics": req.get("lyrics") or "",
        "seed": req.get("seed"),
        "duration": req.get("duration"),
        "bpm": req.get("bpm"),
        "keyscale": req.get("keyscale"),
        "timesignature": req.get("timesignature"),
        "abc": False,  # the score is given, so the model doesn't write one
        "music": True,
        "score": req.get("score") or None,
        "cfg_scale": 1,
        "fixed_window": True,
        "streaming": False,
    }
    options = validate_options(values)
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    session = Session(root, options)
    pipeline = Pipeline(worker_commands(args), session.directory / "logs", staged=args.staged, quiet=args.quiet)
    try:
        pipeline.run(session)
    finally:
        pipeline.close()
    if session.status != "complete":
        error = next((e.get("message", "") for e in reversed(session.events) if e.get("event") == "error"), "")
        return {"ok": False, "status": session.status, "error": error, "session": str(session.directory)}
    audio = committed_pcm(session.pcm)
    if not len(audio):
        return {"ok": False, "status": "empty", "error": "Flash returned no audio", "session": str(session.directory)}
    wav = session.directory / "music.wav"
    gain = write_wav(audio, wav)
    return {
        "ok": True,
        "wav": str(wav),
        "session": str(session.directory),
        "seed": session.options.get("seed"),
        "samples": int(len(audio)),
        "sample_rate": int(SAMPLE_RATE),
        "wav_gain": gain,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--download", action="store_true")
    mode.add_argument("--request", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--repo", default="ACE-Music/ACE-Music-V1-Flash")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--quiet", action="store_true")
    # Everything else (--models, --backend, --lm-backend, --staged, ...) is acemusic's own.
    known, rest = parser.parse_known_args(argv)

    if known.check or known.download:
        mp = argparse.ArgumentParser()
        mp.add_argument("--models", type=Path, required=True)
        margs, _ = mp.parse_known_args(rest)
        try:
            _result(check(margs.models) if known.check else download(margs.models, known.repo, known.revision))
            return 0
        except Exception as e:  # noqa: BLE001
            _result({"ok": False, "error": f"{type(e).__name__}: {e}"})
            return 1

    if known.out is None:
        parser.error("--request needs --out")
    from acemusic.backend import add_model_arguments
    from acemusic.host.encoding import utf8_streams

    utf8_streams()
    ap = argparse.ArgumentParser()
    add_model_arguments(ap)
    args = ap.parse_args(rest)
    args.request, args.out, args.quiet = known.request, known.out, known.quiet
    _stop_on_signal()
    try:
        out = render(args)
    except KeyboardInterrupt as e:
        out = {"ok": False, "status": "stopped", "error": str(e)}
    except Exception as e:  # noqa: BLE001
        out = {"ok": False, "status": "failed", "error": f"{type(e).__name__}: {e}"}
    _result(out)
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
