"""Command line: `faw serve`, `faw check`, `faw plan`, `faw m1`, `faw m1b`."""

from __future__ import annotations

import argparse
import json
import sys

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="faw", description="Future Audio Workstation backend")
    sub = parser.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="Run the backend (and the built UI) on localhost")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")

    c = sub.add_parser("check", help="Check that ACE-Step and the language model are reachable")
    c.add_argument("--flash", action="store_true", help="Also check ACE Music Flash (needed for Milestone 1b)")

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
        print(json.dumps(out, indent=2, default=str))
        return 0 if ok else 1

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
        report = runner.run(opts, _print_progress)
        print(f"\nReport: {report['output_folder']}/report.md")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
