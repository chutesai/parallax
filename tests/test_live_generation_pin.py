"""The relay-side live-generation pin (ae45 total-fleet-startup failure).

ae45: trainers rolled to gen `51da20260822ae45` while all three relays still
carried `51d920260822ae44` in the environment they had been hand-launched
with. `_register` NACKed every rank on every node with `stale_generation`,
so the fleet died before step 0. Rolling the pin used to require bouncing
the relays -- unsafe while a fleet is up -- and `bb_supervisor.sh` respawns
lost the pin entirely, silently disabling the gate.

These lock the file-first resolution that lets the launcher roll the pin
without a relay bounce, and that survives an unattended respawn.
"""

import os

import pytest

from mesh.runtime import fleet_generation as fg


@pytest.fixture(autouse=True)
def _clear_cache():
    fg._live_gen_cache.update({"path": "", "mtime": -1.0, "value": ""})
    yield
    fg._live_gen_cache.update({"path": "", "mtime": -1.0, "value": ""})


def _set(monkeypatch, *, env_gen=None, file_path=None):
    for key in (fg.FLEET_GENERATION_ENV, fg._LEGACY_GENERATION_ENV,
                fg.LIVE_GENERATION_FILE_ENV):
        monkeypatch.delenv(key, raising=False)
    if env_gen is not None:
        monkeypatch.setenv(fg.FLEET_GENERATION_ENV, env_gen)
    if file_path is not None:
        monkeypatch.setenv(fg.LIVE_GENERATION_FILE_ENV, str(file_path))


def test_no_file_configured_uses_env(monkeypatch):
    _set(monkeypatch, env_gen="51d920260822ae44")
    assert fg.live_fleet_generation() == "51d920260822ae44"


def test_file_overrides_env(tmp_path, monkeypatch):
    pin = tmp_path / "live_generation"
    pin.write_text("51da20260822ae45\n")
    _set(monkeypatch, env_gen="51d920260822ae44", file_path=pin)
    # This is the ae45 failure: the relay's env is a dead generation and the
    # file is the live one. The file must win or the whole fleet is NACKed.
    assert fg.live_fleet_generation() == "51da20260822ae45"


def test_roll_without_restart_is_picked_up(tmp_path, monkeypatch):
    pin = tmp_path / "live_generation"
    pin.write_text("51da20260822ae45\n")
    _set(monkeypatch, env_gen="dead0000", file_path=pin)
    assert fg.live_fleet_generation() == "51da20260822ae45"
    pin.write_text("51db20260823ae46\n")
    os.utime(pin, (1_800_000_100, 1_800_000_100))
    assert fg.live_fleet_generation() == "51db20260823ae46"


def test_missing_file_falls_back_to_env(tmp_path, monkeypatch):
    _set(monkeypatch, env_gen="51d920260822ae44",
         file_path=tmp_path / "absent")
    assert fg.live_fleet_generation() == "51d920260822ae44"


def test_empty_file_falls_back_to_env(tmp_path, monkeypatch):
    pin = tmp_path / "live_generation"
    pin.write_text("   \n")
    _set(monkeypatch, env_gen="51d920260822ae44", file_path=pin)
    assert fg.live_fleet_generation() == "51d920260822ae44"


def test_deleted_file_keeps_last_good_not_stale_env(tmp_path, monkeypatch):
    """A read blip must not resurrect a dead env pin under a live fleet.

    Falling back to the boot-time env here would NACK every trainer of the
    generation that is actually running -- the ae45 outage, re-armed by a
    transient filesystem error.
    """
    pin = tmp_path / "live_generation"
    pin.write_text("51da20260822ae45\n")
    _set(monkeypatch, env_gen="51d920260822ae44", file_path=pin)
    assert fg.live_fleet_generation() == "51da20260822ae45"
    pin.unlink()
    assert fg.live_fleet_generation() == "51da20260822ae45"


def test_unpinned_relay_admits_everything(monkeypatch):
    """No env, no file => gate off (historical behavior), never a blanket NACK."""
    _set(monkeypatch)
    assert fg.live_fleet_generation() == ""
