import pytest


@pytest.fixture(autouse=True)
def terminal_auth(monkeypatch):
    monkeypatch.delenv('MESH_CHECKPOINT_WAVE_SECRET_FILE', raising=False)
    monkeypatch.setenv('MESH_PX_RDA_SECRET', 'terminal-auth-test-only-not-a-production-key')
