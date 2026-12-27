"""Keep prompt tests independent of external services."""

import pytest

from gwm_elysium.pe import api_client as api


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    monkeypatch.setattr(api.urllib.request, "urlopen", lambda *args, **kwargs: pytest.fail("Network forbidden"))
