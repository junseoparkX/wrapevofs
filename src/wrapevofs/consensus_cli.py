"""Run the v2.2 consensus search on a prepared training CSV."""

from wrapevofs.pareto_cli import main as _run


def main(argv: list[str] | None = None) -> int:
    return _run(argv, consensus=True)


if __name__ == "__main__":
    raise SystemExit(main())
