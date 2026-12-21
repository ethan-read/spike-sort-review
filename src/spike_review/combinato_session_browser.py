#!/usr/bin/env python3
"""Launch the Combinato review browser; implementation lives in combinato_browser."""

from spike_review.cli import main
from spike_review.combinato_browser.runtime import (
    PROJECT_ROOT as ROOT,
    prepare_environment,
)
from spike_review.combinato_browser.calculations import autocorrelogram
from spike_review.combinato_browser.catalog import (
    discover_sortings as _discover_sortings,
)

__all__ = ["autocorrelogram", "discover_sortings", "create_browser_class", "main"]


def discover_sortings():
    """Compatibility entry point for scripts using the original browser module."""
    return _discover_sortings(ROOT)


def create_browser_class():
    prepare_environment()
    from spike_review.combinato_browser.window import SessionBrowser

    return SessionBrowser


if __name__ == "__main__":
    raise SystemExit(main())
