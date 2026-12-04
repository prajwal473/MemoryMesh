"""Module entrypoint enabling `python -m app.evaluation <subcommand>` execution."""

from app.evaluation.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
