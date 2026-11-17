"""``python -m pyphoenix`` - the command-line front door.

Two kinds of invocation share one entry point:

* a **PHOENIX run**, where every argument is forwarded to the solver::

      pyphoenix --system gpscalar --N 512 512 --time 100 --path out

* a **subcommand**, recognised by name and handled here::

      pyphoenix doctor            what exists on this machine and what would run
      pyphoenix images            list the container images (local + expected)
      pyphoenix images pull       pull the image lane
      pyphoenix --runtime docker …   force the container

Which executable is used follows :mod:`pyphoenix.binary` and
:mod:`pyphoenix.container`: a local PHOENIX executable always wins; the
container is used when no executable is found (or when it is asked for
explicitly with ``--runtime docker`` / ``PHOENIX_RUNTIME=docker``).
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from pyphoenix._version import __version__

SUBCOMMANDS = ("doctor", "images", "run")

_RUNTIME_HELP = (
    "auto (default): a local executable if one is found, otherwise a container "
    "image; native: executable only; docker: container only"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyphoenix",
        description="Run PHOENIX, from a local executable or a container image.",
        add_help=False,
    )
    parser.add_argument("--version", action="store_true", help="print pyphoenix's version and exit")
    return parser


def _split_subcommand(argv: Sequence[str]) -> tuple[str, list[str]]:
    """First non-flag token decides: a known subcommand, or a plain run."""
    for index, token in enumerate(argv):
        if token.startswith("-"):
            continue
        return (token, [*argv[:index], *argv[index + 1:]]) if token in SUBCOMMANDS else ("run", list(argv))
    return "run", list(argv)


def _extract_options(tokens: Sequence[str]) -> tuple[Optional[str], Optional[str], bool, list[str]]:
    """Pull pyphoenix's own options out of the argument list.

    PHOENIX has no ``--runtime``/``--image``/``--pull`` flags of its own, so a
    plain scan is unambiguous and keeps the order of everything else intact.
    """
    runtime: Optional[str] = None
    image: Optional[str] = None
    pull = False
    rest: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "--runtime" and index + 1 < len(tokens):
            runtime = tokens[index + 1]
            index += 2
        elif token.startswith("--runtime="):
            runtime = token.split("=", 1)[1]
            index += 1
        elif token == "--image" and index + 1 < len(tokens):
            image = tokens[index + 1]
            index += 2
        elif token.startswith("--image="):
            image = token.split("=", 1)[1]
            index += 1
        elif token == "--pull":
            pull = True
            index += 1
        else:
            rest.append(token)
            index += 1
    return runtime, image, pull, rest


def _run(argv: Sequence[str]) -> int:
    """Forward everything to the solver (``run`` is the default subcommand)."""
    from pyphoenix import runner

    runtime, image, pull, phoenix_args = _extract_options(list(argv))
    if not phoenix_args:
        print("pyphoenix: no PHOENIX arguments given (try --help)", file=sys.stderr)
        return 2
    try:
        run = runner.run(
            phoenix_args,
            runtime=runtime or "auto",
            image=image,
            pull=pull,
            check=False,
        )
    except (runner.PhoenixError, ValueError, OSError) as exc:
        print("pyphoenix: %s" % exc, file=sys.stderr)
        return 1
    return int(run.returncode or 0)


def _doctor() -> int:
    from pyphoenix import container
    from pyphoenix.binary import BinaryNotFoundError, find_binary

    print("pyphoenix %s" % __version__)

    native: Optional[str] = None
    try:
        native = find_binary()
        print("native executable : %s" % native)
    except BinaryNotFoundError:
        print("native executable : not found (searched cwd, ./bin, PHOENIX_PATH)")

    docker = container.docker_binary()
    print("docker client     : %s" % (docker or "not found"))
    if docker is None:
        print("container images  : unavailable without docker")
        print("\nwhat would run    : %s" % (native or "nothing - install PHOENIX or Docker"))
        return 0

    present = container.present_variants()
    for variant in container.VARIANTS:
        reference = container.image_reference(variant)
        state = "present" if variant in present else "missing"
        line = "  %-12s %s (%s)" % (variant, reference, state)
        if variant in present:
            caps = container.probe(reference)
            line += "\n      %s" % caps.describe()
        print(line)

    if native:
        choice = native
    elif present:
        choice = container.image_reference(present[0])
    else:
        choice = "nothing - no executable and no pulled image"
    print("\nwhat would run    : %s" % choice)
    if not native and not present:
        print("                    (pyphoenix images pull --variant vulkan)")
    return 0


def _images(argv: Sequence[str]) -> int:
    from pyphoenix import container

    parser = argparse.ArgumentParser(prog="pyphoenix images")
    parser.add_argument("action", nargs="?", default="list", choices=("list", "pull"))
    parser.add_argument("--variant", default=None, choices=container.VARIANTS, help="image lane")
    parser.add_argument("--tag", default=None, help="image tag (default: $PHOENIX_IMAGE_TAG or 'latest')")
    known = parser.parse_args(list(argv))

    if known.action == "list":
        for variant in container.VARIANTS:
            reference = container.image_reference(variant, tag=known.tag)
            present = container.image_present(reference)
            print("%-40s %s" % (reference, "present" if present else "missing"))
        return 0

    # Default to the slim lane: pulling the CUDA image (~6 GB) should be an
    # explicit choice.
    variants = [known.variant] if known.variant else ["vulkan"]
    for variant in variants:
        reference = container.image_reference(variant, tag=known.tag)
        print("pulling %s ..." % reference, flush=True)
        container.pull(reference)
        print("  %s" % container.probe(reference, refresh=True).describe())
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    tokens = list(sys.argv[1:] if argv is None else argv)
    if not tokens:
        _parser().print_help()
        return 2
    if tokens[0] == "--version":
        print(__version__)
        return 0

    subcommand, rest = _split_subcommand(tokens)
    if subcommand == "doctor":
        return _doctor()
    if subcommand == "images":
        return _images(rest)
    return _run(rest)


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
