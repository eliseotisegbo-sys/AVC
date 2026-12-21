"""Entrypoint for the AVC CT analysis desktop prototype."""

from __future__ import annotations

from interface.interface import launch_app


def main() -> None:
    """Launch the CustomTkinter desktop application."""
    launch_app()


if __name__ == "__main__":
    main()
