import os

import pytest


@pytest.fixture(autouse=True)
def _unprivileged_chown(monkeypatch):
    """Let unprivileged runs skip handing app storage to the app user (uid 10001).

    The controller runs as root with CHOWN; CI and developer machines do not."""
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        monkeypatch.setattr(os, "chown", lambda *args, **kwargs: None)
