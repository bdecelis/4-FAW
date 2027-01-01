"""Makes one GroovaMusic song. Runs inside GroovaMusic's own environment, not 4-FAW's.

4-FAW starts this file with the Python of FAW_GROOVA_HOME/venv for each song, so the
model loads, generates and exits, and the GPU is free again for Flash and ACE-Step:

    python -I groova_run.py --code-dir CODE --model-dir WEIGHTS --job job.json --out song.wav

job.json holds style_prompt, lyrics, seed, max_seconds, cot, steps and cfg. This file
only calls GroovaMusic's own code (downloaded into CODE by `faw groova setup`); it
contains none of it. It imports nothing from 4-FAW, because 4-FAW isn't installed in
that environment. The last line it prints starts with FAW_RESULT and holds a JSON
summary (seconds, duration, peak GPU memory), which 4-FAW reads.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

# GroovaMusic's latent runs at 25 frames a second and its model makes 4 frames a step.
SECONDS_PER_STEP = 4 / 25


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Make one GroovaMusic song for 4-FAW")
    p.add_argument("--code-dir", type=Path, required=True, help="The folder that holds GroovaMusic's groova/ package")
    p.add_argument("--model-dir", type=Path, required=True, help="The folder that holds groova/ and msvae/ weights")
    p.add_argument("--job", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backend", choices=["native", "sglang"], default="native")
    p.add_argument("--compile", choices=["auto", "on", "off"], default="auto", help="torch.compile for the flow head; auto uses it only when Triton is installed")
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def max_steps(seconds: float) -> int:
    return max(20, math.ceil(seconds / SECONDS_PER_STEP))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    job = json.loads(args.job.read_text(encoding="utf-8"))
    import torch

    if args.compile == "off" or (args.compile == "auto" and importlib.util.find_spec("triton") is None):
        # GroovaMusic compiles its flow head with torch.compile, which needs Triton. Without
        # it (Windows without triton-windows), run the same model uncompiled, more slowly.
        def no_compile(model=None, *a, **k):
            return model if model is not None else (lambda f: f)

        torch.compile = no_compile  # type: ignore[assignment]
        compiled = False
    else:
        compiled = True

    sys.path.insert(0, str(args.code_dir.resolve()))
    from groova import GroovaMusic, Msvae  # GroovaMusic's own code

    t0 = time.perf_counter()
    music = GroovaMusic(args.model_dir, device=args.device, backend=args.backend)
    load_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    waveform = music.model.generate(
        target_lyrics=job["lyrics"],
        natural_prompt=job["style_prompt"],
        cot=bool(job.get("cot", False)),
        seed=int(job.get("seed", 42)),
        max_len=max_steps(float(job.get("max_seconds", 240))),
        inference_timesteps=int(job.get("steps", 40)),
        cfg_value=float(job.get("cfg", 1.5)),
    )
    gen_s = time.perf_counter() - t1
    song = Msvae(Msvae.encode(waveform, normalize=True))
    song.save(args.out)
    result = {
        "load_seconds": round(load_s, 1),
        "generate_seconds": round(gen_s, 1),
        "duration": round(song.duration, 2),
        "compiled": compiled,
        "backend": args.backend,
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
    }
    if job.get("cot"):
        try:
            tokens = music.last_abc_tokens
            if tokens:
                abc = music.model.text_tokenizer.decode(tokens)
                args.out.with_suffix(".abc").write_text(abc, encoding="utf-8")
                result["abc_tokens"] = len(tokens)
        except Exception as e:  # noqa: BLE001  (the score is a bonus; the song is saved)
            result["abc_error"] = f"{type(e).__name__}: {e}"
    print("FAW_RESULT " + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
