"""`python -m proctor_cli` delegates to the console entry point."""

from proctor_cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
