"""`faw native models|check`: the GGUF models for acemusic.cpp and acestep.cpp.

The programs themselves come from each project's GitHub releases page (a zip per
backend, extracted into a folder of your choice); these commands fetch the models into
that folder's models/ and check that everything is in place.

- acemusic.cpp: the converted Flash bundle at the revision and checksum manifest that
  acemusic.cpp's own models.cmd pins, every file checked against the manifest.
- acestep.cpp: the GGUFs its own models.sh fetches (Q8_0), plus the base DiT, which
  lego, extract and complete need: Serveurperso/ACE-Step-1.5-GGUF.

Both download from Hugging Face with no sign-in; an interrupted download continues.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import httpx

from .config import Settings

# acemusic.cpp's models.cmd (checked 23 Dec 2026, acemusic.cpp b80f854).
ACEMUSIC_REPO = "thepatch/ACE-Music-V1-Flash-GGUF"
ACEMUSIC_REVISION = "65bc2dedd29d98cb30d7158778360ad40d2d3f55"
ACEMUSIC_MANIFEST_SHA256 = "e4b839b71cd8f5b78bfc80f80f0e3bf682be0b9809c52ded3c5de2c96c4c1678"
ACEMUSIC_FILES = ("LICENSE", "LICENSE-APACHE-2.0.txt", "NOTICE", "lm-int8.gguf", "lm-int8/tokenizer.json", "dit.gguf", "dit/tokenizer/tokenizer.json", "decoder.gguf")

# acestep.cpp's models.sh defaults plus the base DiT (checked 23 Dec 2026, acestep.cpp 1cc7a7d).
ACESTEP_REPO = "Serveurperso/ACE-Step-1.5-GGUF"
ACESTEP_LM = {"4B": "acestep-5Hz-lm-4B-Q8_0.gguf", "1.7B": "acestep-5Hz-lm-1.7B-Q8_0.gguf", "0.6B": "acestep-5Hz-lm-0.6B-Q8_0.gguf"}


def acestep_files(lm: str = "4B", turbo: bool = True) -> list[str]:
    files = ["vae-BF16.gguf", "Qwen3-Embedding-0.6B-Q8_0.gguf", ACESTEP_LM[lm], "acestep-v15-base-Q8_0.gguf"]
    if turbo:
        files.append("acestep-v15-turbo-Q8_0.gguf")
    return files


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(client: httpx.Client, url: str, dst: Path, *, sha256: str | None = None, out: Callable[[str], None] = print) -> None:
    """Download url to dst, continuing a .part file; checked against sha256 when given."""
    if dst.is_file() and (sha256 is None or _sha256(dst) == sha256):
        out(f"[have] {dst.name}")
        return
    part = dst.with_name(dst.name + ".part")
    dst.parent.mkdir(parents=True, exist_ok=True)
    have = part.stat().st_size if part.is_file() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    out(f"[{'resume' if have else 'download'}] {url}")
    with client.stream("GET", url, headers=headers, follow_redirects=True) as r:
        if r.status_code == 416:  # already complete
            pass
        else:
            r.raise_for_status()
            mode = "ab" if have and r.status_code == 206 else "wb"
            with open(part, mode) as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
    if sha256 is not None and _sha256(part) != sha256:
        part.unlink()
        raise RuntimeError(f"checksum mismatch for {dst.name}; run the command again")
    part.replace(dst)


def download_acemusic(settings: Settings, *, client: httpx.Client | None = None, dry_run: bool = False, out: Callable[[str], None] = print) -> int:
    dest = settings.acemusic_models_path()
    base = f"https://huggingface.co/{ACEMUSIC_REPO}/resolve/{ACEMUSIC_REVISION}"
    out(f"ACE Music V1 Flash GGUFs ({ACEMUSIC_REPO}@{ACEMUSIC_REVISION[:12]}) into {dest}")
    out("The weights are under the ACE Music v1 Flash Community License; keep its LICENSE and NOTICE with them.")
    if dry_run:
        for f in ACEMUSIC_FILES:
            out(f"[plan] {base}/{f} -> {dest / f}")
        return 0
    client = client or httpx.Client(timeout=httpx.Timeout(60.0, read=600.0))
    try:
        r = client.get(f"{base}/SHA256SUMS", follow_redirects=True)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != ACEMUSIC_MANIFEST_SHA256:
            out("The checksum manifest isn't the one acemusic.cpp pins, so nothing was downloaded.")
            return 1
        sums = {}
        for line in r.text.splitlines():
            bits = line.split()
            if len(bits) >= 2:
                sums[bits[1].lstrip("*")] = bits[0].lower()
        for f in ACEMUSIC_FILES:
            if f not in sums:
                out(f"The manifest has no checksum for {f}, so it wasn't downloaded.")
                return 1
            fetch(client, f"{base}/{f}", dest / f, sha256=sums[f], out=out)
        (dest / "SHA256SUMS").write_bytes(r.content)
    except (httpx.HTTPError, OSError, RuntimeError) as e:
        out(f"Download stopped: {e}. Run the command again to continue.")
        return 1
    out("Done. Next: `faw native check`.")
    return 0


def download_acestep(settings: Settings, *, lm: str = "4B", turbo: bool = True, client: httpx.Client | None = None, dry_run: bool = False, out: Callable[[str], None] = print) -> int:
    dest = settings.acestep_cpp_models_path()
    base = f"https://huggingface.co/{ACESTEP_REPO}/resolve/main"
    files = acestep_files(lm, turbo)
    out(f"ACE-Step 1.5 GGUFs ({ACESTEP_REPO}) into {dest}: {', '.join(files)}")
    if dry_run:
        for f in files:
            out(f"[plan] {base}/{f} -> {dest / f}")
        return 0
    client = client or httpx.Client(timeout=httpx.Timeout(60.0, read=600.0))
    try:
        for f in files:
            fetch(client, f"{base}/{f}", dest / f, out=out)
    except (httpx.HTTPError, OSError, RuntimeError) as e:
        out(f"Download stopped: {e}. Run the command again to continue.")
        return 1
    out("Done. Next: `faw native check`.")
    return 0


def check(settings: Settings) -> dict:
    from .models import acestep_cpp, flash_cpp

    ace_exe = acestep_cpp.exe_path(settings)
    am_exe = flash_cpp.exe_path(settings)
    return {
        "acemusic.cpp (Flash)": {
            "ok": flash_cpp.cpp_ready(settings),
            "folder": settings.acemusic_dir or "(FAW_ACEMUSIC_DIR not set)",
            "program": str(am_exe) if am_exe else None,
            "models": str(settings.acemusic_models_path()),
            "missing_models": flash_cpp.missing_models(settings),
            "used_by_auto": settings.flash_engine in ("auto", "cpp"),
        },
        "acestep.cpp (ACE-Step)": {
            "ok": acestep_cpp.cpp_ready(settings),
            "folder": settings.acestep_cpp_dir or "(FAW_ACESTEP_CPP_DIR not set)",
            "program": str(ace_exe) if ace_exe else None,
            "models": str(settings.acestep_cpp_models_path()),
            "missing_models": acestep_cpp.missing_models(settings),
            "server": settings.acestep_cpp_url,
            "used_by_auto": settings.acestep_engine in ("auto", "cpp"),
        },
    }
