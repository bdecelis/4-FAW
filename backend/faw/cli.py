"""Command line: `faw serve`, `faw check`, `faw plan`, `faw m1`, `faw m1b`, `faw m1c`, `faw separate`, `faw flash`."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace

from .config import get_settings


def _utf8_console() -> None:
    """Print prompts and plans as UTF-8.

    On Windows, output that goes to a pipe, a file or some terminals uses the
    legacy code page (cp1252), which can't show characters such as U+2011 and
    stops the program. Switching to UTF-8, with replacement as a last resort,
    keeps any text printable.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _print_progress(frac: float, msg: str = "") -> None:
    print(f"[{frac * 100:5.1f}%] {msg}", flush=True)


def _flash_problem(flash, methods) -> str | None:
    """Why the Flash service can't be used for these methods, or None.

    Only the service is checked up front (a quick request); the built-in engine reports
    its own problems when it starts.
    """
    if getattr(flash, "ENGINE", "") != "service" or not any(m.startswith("flash") for m in methods):
        return None
    res = flash.check()
    return None if res.get("ok") else str(res.get("detail") or "ACE Music Flash isn't ready.")


ACESTEP_START = """Start ACE-Step first: `faw start` starts it for you once its folder is set. By hand, start
ACE-Step's API server with the base model (README, step 2), in its own folder:
    $env:ACESTEP_CONFIG_PATH="acestep-v15-base"; uv run acestep-api      (Windows PowerShell)
    ACESTEP_CONFIG_PATH=acestep-v15-base uv run acestep-api              (Linux)
Leave it running, then run this again. `faw check` shows whether 4-FAW can reach it."""


ACESTEP_CPP_START = """Start acestep.cpp's server first: `faw start` starts it, or by hand, in the acestep.cpp folder:
    .\\ace-server.exe --models models --port 8085      (Windows PowerShell)
Leave it running, then run this again. `faw native check` shows what is in place."""


def _acestep_problem(runner, opts) -> str | None:
    """Why ACE-Step can't be used for this run, or None."""
    uses = runner.acestep_uses(opts)
    if not uses:
        return None
    res = runner.model.check()
    if res.get("ok"):
        return None
    detail = str(res.get("detail") or "ACE-Step isn't ready.").rstrip(".")
    how = ACESTEP_CPP_START if getattr(runner.model, "ENGINE", "") == "cpp" else ACESTEP_START
    return f"{detail}.\nThis run uses ACE-Step for {'; '.join(uses)}.\n{how}"


def _run_experiment(runner, opts) -> int:
    import httpx

    from .models.acestep_api import AceStepError
    from .models.flash_api import FlashError

    reusing = bool(getattr(opts, "flash_wav", None))
    problem = (None if reusing else _flash_problem(runner.flash, opts.methods)) or _acestep_problem(runner, opts)
    if problem:
        print(problem)
        return 1
    try:
        report = runner.run(opts, _print_progress)
    except FlashError as e:
        print(f"\n{e}")
        return 1
    except (AceStepError, httpx.HTTPError) as e:
        print(f"\nACE-Step failed: {e}")
        out = getattr(runner, "last_out", None)
        song = out / "flash_song" / "00-flash-full-mix.wav" if out else None
        if song is not None and song.is_file() and hasattr(opts, "flash_wav"):
            print(f"Flash's song is saved. To try again without rendering it again:\n    faw m1c --reuse {out}")
        return 1
    print(f"\nReport: {report['output_folder']}/report.md")
    return 0


def _settings_command(args) -> int:
    from . import config, launcher

    if args.action == "set":
        if not args.key or args.value is None:
            print("Usage: faw settings set KEY VALUE   (for example: faw settings set BACKEND real)")
            return 2
        path = launcher.set_setting(args.key, args.value)
        print(f"Saved {args.key.upper().removeprefix('FAW_')}={args.value} in {path}")
        return 0
    print("Settings files read (later ones win; environment variables win over both):")
    for f in config.settings_files():
        print(f"  {f}{'' if f.is_file() else '  (not there)'}")
    values = config.file_settings()
    if values:
        print("\nFrom the files:")
        for k, v in sorted(values.items()):
            print(f"  {k.removeprefix('FAW_')}={v}")
    print("\nIn use now:")
    for k, v in sorted(vars(get_settings()).items()):
        print(f"  {k}: {'(set)' if 'key' in k and v else v}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="faw", description="Future Audio Workstation backend")
    sub = parser.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="Run the backend (and the built UI) on localhost")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")

    c = sub.add_parser("check", help="Check that ACE-Step and the language model are reachable")
    c.add_argument("--flash", action="store_true", help="Also check ACE Music Flash (needed for Milestones 1b and 1c)")
    c.add_argument("--separator", action="store_true", help="Also check the audio.cpp separators (Milestone 1c)")

    p = sub.add_parser("plan", help="Print an arrangement plan for a description")
    p.add_argument("description")
    p.add_argument("--bars", type=int, default=16)
    p.add_argument("--bpm", type=float)
    p.add_argument("--key")

    m = sub.add_parser("m1", help="Run the Milestone 1 tests and write a report")
    m.add_argument("--description", default=None)
    m.add_argument("--bars", type=int, default=8)
    m.add_argument("--bpm", type=float)
    m.add_argument("--key")
    m.add_argument("--seed", type=int, default=1234)
    m.add_argument("--methods", default="layered_lego,layered_text,fallback")
    m.add_argument("--no-vocals", action="store_true")
    m.add_argument("--mode", default="commercial", choices=["commercial", "experimental"])

    mb = sub.add_parser("m1b", help="Run the Milestone 1b score-first tests and write a report")
    mb.add_argument("--description", default=None)
    mb.add_argument("--bars", type=int, default=16)
    mb.add_argument("--bpm", type=float)
    mb.add_argument("--key")
    mb.add_argument("--seed", type=int, default=1234)
    mb.add_argument("--methods", default="flash_song,flash_part,control,guide_cover")
    mb.add_argument("--strengths", default="0.5,0.7,0.9", help="Cover strengths for the guide-stem method")
    mb.add_argument("--no-vocals", action="store_true")
    mb.add_argument("--mode", default="commercial", choices=["commercial", "experimental"])
    mb.add_argument("--release-flash", action="store_true", help="Stop the Flash service after its renders, to free GPU memory")

    mc = sub.add_parser("m1c", help="Run the Milestone 1c tests (MIDI-first song, stems carved out) and write a report")
    mc.add_argument("--description", default=None)
    mc.add_argument("--lyrics-file", help="Lyrics with [Verse] / [Chorus] tags (UTF-8); default: a built-in verse and chorus")
    mc.add_argument("--midi", help="Use this MIDI master instead of writing one (e.g. song.mid from an earlier run, edited in a DAW)")
    mc.add_argument("--reuse", metavar="RUN_FOLDER", help="Reuse an earlier run's MIDI master and Flash song instead of rendering Flash again")
    mc.add_argument("--bpm", type=float)
    mc.add_argument("--key")
    mc.add_argument("--seed", type=int, default=1234)
    mc.add_argument("--methods", default="flash_song,guide_cover")
    mc.add_argument("--strengths", default="0.7", help="Cover strengths for the guide method")
    mc.add_argument("--lyric-lines", action="store_true", help="Also write the lyrics into Flash's score as ABC w: lines")
    mc.add_argument("--no-extract-vocal", action="store_true", help="Skip ACE-Step's extract vocal (kept by default to compare with the separated one)")
    mc.add_argument("--no-lock", action="store_true", help="Don't move stems onto their parts' note starts")
    mc.add_argument("--no-gate", action="store_true", help="Don't mute stems where their parts are silent")
    mc.add_argument("--mode", default="commercial", choices=["commercial", "experimental"])
    mc.add_argument("--stem-separator", choices=["htdemucs", "htdemucs_6stems", "deformer"], help="Which separator cuts the instruments (default: FAW_STEM_SEPARATOR_FAMILY); deformer needs --mode experimental")
    mc.add_argument("--release-flash", action="store_true", help="Stop the Flash service after its render, to free GPU memory")
    mc.add_argument("--render-check", action="store_true", help="Transcribe the renders with dettato and compare them with the MIDI master (needs --mode experimental)")
    mc.add_argument("--chord-check", action="store_true", help="Compare the chord heard in each bar of each render with the score's chord (default: FAW_CHORD_CHECK)")
    mc.add_argument("--align-first-beat", action="store_true", help="Move Flash's song so its first beat meets the score's, when the offset is clear (default: FAW_ALIGN_FIRST_BEAT)")
    mc.add_argument("--first-beat-max", type=float, metavar="SECONDS", help="Widest first-beat move to search (default: FAW_FIRST_BEAT_MAX_S, 2 s)")

    sp = sub.add_parser("separate", help="Split an audio file with the audio.cpp separator (vocals, or stems with --stems)")
    sp.add_argument("audio")
    sp.add_argument("--out", default="separated", help="Folder for the stems (default: ./separated)")
    sp.add_argument("--stems", action="store_true", help="Use the multi-stem separator (FAW_STEM_SEPARATOR_MODEL) instead")
    sp.add_argument("--stem-separator", choices=["htdemucs", "htdemucs_6stems", "deformer"], help="With --stems: which separator (deformer is non-commercial)")

    fl = sub.add_parser("flash", help="Set up and check the built-in ACE Music Flash engine (no ACE Music app needed)")
    fsub = fl.add_subparsers(dest="flash_cmd", required=True)
    fs = fsub.add_parser("setup", help="Make Flash's Python environment and install its code and PyTorch")
    fs.add_argument("--python", help="A Python 3.12 or newer to build the environment with (default: uv, else the newest found)")
    fs.add_argument("--torch-index-url", help="Install PyTorch from this index instead (for another CUDA or ROCm build)")
    fs.add_argument("--cpu", action="store_true", help="Install the CPU build of PyTorch (works, but very slow)")
    fs.add_argument("--no-uv", action="store_true", help="Don't use uv even if it is installed")
    fs.add_argument("--dry-run", action="store_true", help="Show the commands without running them")
    fd = fsub.add_parser("download", help="Download the Flash model folders (about 13 GB) from Hugging Face")
    fd.add_argument("--accept-licence", "--accept-license", action="store_true", dest="accept_licence", help="You have read and accept the ACE Music v1 Flash Community License")
    fd.add_argument("--revision", help="A Hugging Face revision to pin (default: main)")
    fd.add_argument("--dry-run", action="store_true")
    fsub.add_parser("check", help="Show which Flash engine 4-FAW will use and whether it is ready")
    fsp = fsub.add_parser("speedup", help="Add the speed-ups (Triton and faster kernels) to an existing Flash environment")
    fsp.add_argument("--vllm", action="store_true", help="Also install vLLM (on Windows, the community build Flash's own project uses)")
    fsp.add_argument("--dry-run", action="store_true", help="Show the commands without running them")

    dfp = sub.add_parser("deformer", help="Set up DeFormer, the experimental 12-stem separator (CC BY-NC 4.0, non-commercial)")
    dsub = dfp.add_subparsers(dest="deformer_cmd", required=True)
    ds = dsub.add_parser("setup", help="Make DeFormer's Python environment and install its code and PyTorch")
    ds.add_argument("--python", help="A Python 3.12 or newer to build the environment with (default: uv, else the newest found)")
    ds.add_argument("--torch-index-url", help="Install PyTorch from this index instead")
    ds.add_argument("--cpu", action="store_true", help="Install the CPU build of PyTorch (works, slowly)")
    ds.add_argument("--no-uv", action="store_true", help="Don't use uv even if it is installed")
    ds.add_argument("--dry-run", action="store_true", help="Show the commands without running them")
    dd = dsub.add_parser("download", help="Download a DeFormer checkpoint from Hugging Face (gated: accept its form first)")
    dd.add_argument("--accept-licence", "--accept-license", action="store_true", dest="accept_licence", help="You have read and accept CC BY-NC 4.0 for DeFormer")
    dd.add_argument("--checkpoint", default="deformer_m.pt", help="Which checkpoint (default: deformer_m.pt, the best in DeFormer's own tables)")
    dd.add_argument("--dry-run", action="store_true")
    dsub.add_parser("check", help="Show whether DeFormer is ready")

    dtp = sub.add_parser("dettato", help="Set up dettato, the experimental audio-to-MIDI render check")
    dtsub = dtp.add_subparsers(dest="dettato_cmd", required=True)
    dts = dtsub.add_parser("setup", help="Make dettato's Python environment and install PyTorch and dettato")
    dts.add_argument("--python", help="A Python 3.12 or newer to build the environment with (default: uv, else the newest found)")
    dts.add_argument("--torch-index-url", help="Install PyTorch from this index instead")
    dts.add_argument("--cpu", action="store_true", help="Install the CPU build of PyTorch (works, slowly)")
    dts.add_argument("--no-uv", action="store_true", help="Don't use uv even if it is installed")
    dts.add_argument("--dry-run", action="store_true", help="Show the commands without running them")
    dtd = dtsub.add_parser("download", help="Download dettato's four models from Hugging Face")
    dtd.add_argument("--dry-run", action="store_true")
    dtsub.add_parser("check", help="Show whether dettato is ready")
    dtt = dtsub.add_parser("transcribe", help="Transcribe audio files to MIDI note lists (JSON), to try dettato on its own")
    dtt.add_argument("audio", nargs="+")
    dtt.add_argument("--out", help="Write the JSON here instead of printing it")

    ch = sub.add_parser("chords", help="Compare the chord heard in each bar of audio files with a run's score (no model needed)")
    ch.add_argument("audio", nargs="+", help="WAV files, e.g. flash_song/00-flash-full-mix.wav from a run folder")
    ch.add_argument("--score", required=True, metavar="RUN_FOLDER_OR_SONG_JSON", help="A Milestone 1c run folder, or its score/song.json")
    ch.add_argument("--bars", action="store_true", help="Also list each bar: written chord and heard chord")
    ch.add_argument("--json", action="store_true", help="Print the full result as JSON")

    nv = sub.add_parser("native", help="acemusic.cpp and acestep.cpp, the C++ Flash and ACE-Step: download their models, check them")
    nvsub = nv.add_subparsers(dest="native_cmd", required=True)
    nvm = nvsub.add_parser("models", help="Download the GGUF models for acemusic.cpp (Flash) or acestep.cpp (ACE-Step)")
    nvm.add_argument("which", choices=["acemusic", "acestep", "both"])
    nvm.add_argument("--accept-licence", "--accept-license", action="store_true", dest="accept_licence", help="You accept the ACE Music v1 Flash Community License (for acemusic)")
    nvm.add_argument("--lm", choices=["4B", "1.7B", "0.6B"], default="4B", help="acestep.cpp's language model size (default 4B; smaller fits less memory)")
    nvm.add_argument("--no-turbo", action="store_true", help="Skip acestep.cpp's turbo DiT (4-FAW renders with the base DiT)")
    nvm.add_argument("--dry-run", action="store_true")
    nvsub.add_parser("check", help="Show whether acemusic.cpp and acestep.cpp are in place")

    st = sub.add_parser("start", help="Start what a real run needs (ACE-Step, Ollama, the Flash service if used) and wait until it answers")
    st.add_argument("--wait", type=float, default=900, help="Longest wait in seconds (default 900)")
    st.add_argument("--dry-run", action="store_true", help="Show what would be started")
    sub.add_parser("stop", help="Stop what `faw start` started")
    sub.add_parser("status", help="Show whether ACE-Step, Ollama and Flash are running")
    rn = sub.add_parser("run", help="`faw start`, then a faw command: e.g. faw run m1c --reuse <run folder>")
    rn.add_argument("rest", nargs=argparse.REMAINDER, help="The faw command to run")
    se = sub.add_parser("settings", help="Show the settings, or save one in faw.env: faw settings set ACESTEP_DIR C:\\ACE-Step-1.5")
    se.add_argument("action", nargs="?", choices=["show", "set"], default="show")
    se.add_argument("key", nargs="?")
    se.add_argument("value", nargs="?")

    _utf8_console()
    args = parser.parse_args(argv)
    settings = get_settings()

    if args.cmd == "serve":
        import uvicorn

        print(f"Backend mode: {settings.backend}. Data folder: {settings.data_dir}")
        uvicorn.run("faw.main:app", host=args.host, port=args.port, reload=args.reload)
        return 0

    if args.cmd == "check":
        from .models import get_music_model
        from .planner import Planner

        music = get_music_model(settings).check()
        planner = Planner(settings).check()
        out = {"backend": settings.backend, "music_model": music, "planner": planner}
        ok = bool(music.get("ok") and planner.get("ok"))
        if args.flash:
            from .models.flash_api import get_flash_model
            from .render import fluidsynth_available

            out["flash"] = get_flash_model(settings).check()
            out["guide_renderer"] = (
                "fluidsynth" if fluidsynth_available(settings.fluidsynth, settings.soundfont) else "built-in synth"
            )
            ok = ok and bool(out["flash"].get("ok"))
        if args.separator:
            from .separate import get_separators

            seps = get_separators(settings)
            out["separators"] = {role: (seps[role].check() if seps[role] else {"ok": False, "error": seps["why"].get(role)}) for role in ("vocals", "stems")}
            ok = ok and bool(out["separators"]["vocals"].get("ok"))
        print(json.dumps(out, indent=2, default=str))
        return 0 if ok else 1

    if args.cmd == "flash":
        from . import flash_setup

        if args.flash_cmd == "setup":
            return flash_setup.setup(
                settings, python=args.python, torch_index=args.torch_index_url, cpu=args.cpu, no_uv=args.no_uv, dry_run=args.dry_run
            )
        if args.flash_cmd == "download":
            return flash_setup.download(settings, accept_licence=args.accept_licence, revision=args.revision, dry_run=args.dry_run)
        if args.flash_cmd == "speedup":
            from .models.flash_local import find_builtin

            return flash_setup.speedup(find_builtin(settings) or settings, vllm=args.vllm, dry_run=args.dry_run)
        from .models.flash_api import get_flash_model
        from .models.flash_local import LocalFlash, find_builtin

        # Check the built-in engine even in mock mode, since that is what this command is for.
        chosen = get_flash_model(settings)
        out = {"backend": settings.backend, "engine_used": getattr(chosen, "ENGINE", "?"), "builtin": LocalFlash(find_builtin(settings) or settings).check()}
        print(json.dumps(out, indent=2, default=str))
        return 0 if out["builtin"].get("ok") else 1

    if args.cmd == "deformer":
        from . import deformer

        if args.deformer_cmd == "setup":
            return deformer.setup(settings, python=args.python, torch_index=args.torch_index_url, cpu=args.cpu, no_uv=args.no_uv, dry_run=args.dry_run)
        if args.deformer_cmd == "download":
            return deformer.download(settings, accept_licence=args.accept_licence, checkpoint=args.checkpoint, dry_run=args.dry_run)
        res = deformer.DeformerSeparator.from_settings(settings).check()
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    if args.cmd == "dettato":
        from . import dettato

        if args.dettato_cmd == "setup":
            return dettato.setup(settings, python=args.python, torch_index=args.torch_index_url, cpu=args.cpu, no_uv=args.no_uv, dry_run=args.dry_run)
        if args.dettato_cmd == "download":
            return dettato.download(settings, dry_run=args.dry_run)
        tr = dettato.DettatoTranscriber.from_settings(settings)
        if args.dettato_cmd == "check":
            res = tr.check()
            print(json.dumps(res, indent=2))
            return 0 if res.get("ok") else 1
        from pathlib import Path

        try:
            got = tr.transcribe([Path(a).resolve() for a in args.audio])
        except dettato.DettatoError as e:
            print(e)
            return 1
        text = json.dumps(got, indent=2)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
            print(f"Wrote {args.out}")
        else:
            print(text)
        return 0

    if args.cmd == "chords":
        from pathlib import Path

        from . import analysis
        from . import audio as au
        from .project_store import Grid
        from .score import Key, SongScore

        src = Path(args.score)
        if src.is_dir():
            src = src / "score" / "song.json"
        if not src.is_file():
            print(f"No score at {src}. Give a Milestone 1c run folder or its score/song.json.")
            return 1
        score = SongScore.model_validate_json(src.read_text(encoding="utf-8"))
        grid = Grid(bpm=score.bpm, beats_per_bar=score.beats_per_bar, bars=score.bars, sample_rate=48000, key=score.key)
        results = {}
        for a in args.audio:
            x = au.fit_length(au.read_audio(a, grid.sample_rate), grid.length)
            results[a] = analysis.chord_check(x, grid.sample_rate, grid, score.chords, Key(score.key).scale)
        if args.json:
            print(json.dumps(results, indent=2))
            return 0
        print(f"Score: {score.key}, {score.bpm} BPM, {score.bars} bars")
        for a, r in results.items():
            print(f"{a}: chord {r['chord_match']}, root {r['root_match']}, fits {r['fits']} ({r['bars_compared']} of {r['bars']} bars compared)")
            if args.bars:
                print("    " + " | ".join(f"{b['bar']}: {b['written']}->{b['heard']}" for b in r["per_bar"]))
        return 0

    if args.cmd == "native":
        from . import native

        if args.native_cmd == "check":
            res = native.check(settings)
            if settings.backend != "real":
                res["note"] = "FAW_BACKEND isn't 'real', so runs use the test synthesiser; set it to real to use these."
            print(json.dumps(res, indent=2))
            return 0 if all(v["ok"] for k, v in res.items() if k != "note") else 1
        code = 0
        if args.which in ("acemusic", "both"):
            if not args.accept_licence and not args.dry_run:
                print("The Flash weights are under the ACE Music v1 Flash Community License. Read it, then run this again with --accept-licence.")
                return 1
            code |= native.download_acemusic(settings, dry_run=args.dry_run)
        if args.which in ("acestep", "both"):
            code |= native.download_acestep(settings, lm=args.lm, turbo=not args.no_turbo, dry_run=args.dry_run)
        return code

    if args.cmd in ("start", "stop", "status", "run", "settings"):
        from . import launcher

        if args.cmd == "start":
            return launcher.start(settings, wait_s=args.wait, dry_run=args.dry_run)
        if args.cmd == "stop":
            return launcher.stop(settings)
        if args.cmd == "status":
            return launcher.status(settings)
        if args.cmd == "run":
            return launcher.run_after_start(settings, args.rest, main)
        return _settings_command(args)

    if args.cmd == "plan":
        from .planner import Planner

        plan = Planner(settings).plan(args.description, bpm=args.bpm, key=args.key, bars=args.bars)
        print(plan.model_dump_json(indent=2))
        return 0

    if args.cmd == "m1":
        from .experiments import DEFAULT_DESCRIPTION, M1Options, M1Runner
        from .models import get_music_model
        from .planner import Planner
        from .project_store import ProjectStore
        from .registry import Registry

        runner = M1Runner(
            ProjectStore(settings.data_dir),
            get_music_model(settings),
            Planner(settings),
            Registry.load(),
            settings.data_dir / "experiments",
        )
        opts = M1Options(
            description=args.description or DEFAULT_DESCRIPTION,
            bars=args.bars,
            bpm=args.bpm,
            key=args.key,
            base_seed=args.seed,
            methods=tuple(x.strip() for x in args.methods.split(",") if x.strip()),
            vocals=not args.no_vocals,
            mode=args.mode,
        )
        report = runner.run(opts, _print_progress)
        print(f"\nReport: {report['output_folder']}/report.md")
        return 0

    if args.cmd == "m1b":
        from .experiments_m1b import DEFAULT_DESCRIPTION as M1B_DESCRIPTION
        from .experiments_m1b import M1bOptions, M1bRunner
        from .models import get_music_model
        from .models.flash_api import get_flash_model
        from .planner import Planner
        from .project_store import ProjectStore
        from .registry import Registry

        runner = M1bRunner(
            ProjectStore(settings.data_dir),
            get_music_model(settings),
            get_flash_model(settings),
            Planner(settings),
            Registry.load(),
            settings.data_dir / "experiments",
            fluidsynth=settings.fluidsynth,
            soundfont=settings.soundfont,
        )
        opts = M1bOptions(
            description=args.description or M1B_DESCRIPTION,
            bars=args.bars,
            bpm=args.bpm,
            key=args.key,
            base_seed=args.seed,
            methods=tuple(x.strip() for x in args.methods.split(",") if x.strip()),
            cover_strengths=tuple(float(x) for x in args.strengths.split(",") if x.strip()),
            vocals=not args.no_vocals,
            mode=args.mode,
            release_flash=args.release_flash,
        )
        return _run_experiment(runner, opts)

    if args.cmd == "m1c":
        from pathlib import Path

        from .experiments_m1c import DEFAULT_DESCRIPTION as M1C_DESCRIPTION
        from .experiments_m1c import DEFAULT_LYRICS as M1C_LYRICS
        from .experiments_m1c import M1cOptions, M1cRunner
        from .models import get_music_model
        from .models.flash_api import get_flash_model
        from .planner import Planner
        from .project_store import ProjectStore
        from .registry import Registry
        from .separate import get_separators

        if args.stem_separator:
            if args.stem_separator == "deformer" and args.mode != "experimental":
                print("DeFormer is non-commercial (CC BY-NC 4.0), so it only runs in experimental projects: add --mode experimental. Music made with its stems is not for sale.")
                return 2
            settings = replace(settings, stem_separator_family=args.stem_separator)
        render_check = args.render_check or settings.render_check.strip().lower() == "dettato"
        if args.render_check and args.mode != "experimental":
            print("The dettato render check is experimental, so it only runs in experimental projects: add --mode experimental.")
            return 2
        transcriber = None
        if render_check:
            from .dettato import DettatoTranscriber

            transcriber = DettatoTranscriber.from_settings(settings)
            if not transcriber.python.is_file():
                print("dettato isn't set up, so the render check is skipped (faw dettato setup, then faw dettato download).")
                transcriber = None
        runner = M1cRunner(
            ProjectStore(settings.data_dir),
            get_music_model(settings),
            get_flash_model(settings),
            Planner(settings),
            Registry.load(),
            settings.data_dir / "experiments",
            separators=get_separators(settings),
            transcriber=transcriber,
            fluidsynth=settings.fluidsynth,
            soundfont=settings.soundfont,
        )
        midi, flash_wav = args.midi, None
        if args.reuse:
            prev = Path(args.reuse)
            flash_wav = str(prev / "flash_song" / "00-flash-full-mix.wav")
            midi = midi or str(prev / "score" / "song.mid")
            missing = [f for f in (flash_wav, midi) if not Path(f).is_file()]
            if missing:
                print(f"Can't reuse {prev}: {', '.join(missing)} not found. Use a run folder whose Flash render finished.")
                return 1
        opts = M1cOptions(
            description=args.description or M1C_DESCRIPTION,
            lyrics=Path(args.lyrics_file).read_text(encoding="utf-8") if args.lyrics_file else M1C_LYRICS,
            midi=midi,
            flash_wav=flash_wav,
            render_check=render_check,
            chord_check=args.chord_check or settings.chord_check,
            align_first_beat=args.align_first_beat or settings.align_first_beat,
            first_beat_max_s=args.first_beat_max if args.first_beat_max is not None else settings.first_beat_max_s,
            bpm=args.bpm,
            key=args.key,
            base_seed=args.seed,
            methods=tuple(x.strip() for x in args.methods.split(",") if x.strip()),
            cover_strengths=tuple(float(x) for x in args.strengths.split(",") if x.strip()),
            lyric_lines=args.lyric_lines,
            compare_extract=not args.no_extract_vocal,
            lock=not args.no_lock,
            gate=not args.no_gate,
            mode=args.mode,
            release_flash=args.release_flash,
        )
        return _run_experiment(runner, opts)

    if args.cmd == "separate":
        from pathlib import Path

        from . import audio as au
        from .separate import SeparatorError, get_separators

        if args.stem_separator:
            settings = replace(settings, stem_separator_family=args.stem_separator)
        sep = get_separators(settings)["stems" if args.stems else "vocals"]
        if sep is None:
            print("No separator is set up. Set FAW_AUDIOCPP_CLI and FAW_VOCAL_SEPARATOR_MODEL (or FAW_STEM_SEPARATOR_MODEL); see docs/milestone-1c.md.")
            return 1
        x = au.read_audio(args.audio, 44100)
        try:
            stems = sep.separate(x, 44100)
        except SeparatorError as e:
            print(e)
            return 1
        out_dir = Path(args.out)
        for name, y in stems.items():
            au.write_wav(out_dir / f"{name}.wav", y, 44100)
            print(f"Wrote {out_dir / (name + '.wav')}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
