import os

from caisen import api


def test_health_and_scan_publish_frozen_runtime_identity(monkeypatch):
    identity = {"commit": "a" * 40, "dirty": False}
    monkeypatch.setattr(api, "LOADED_SOURCE_IDENTITY", identity, raising=False)
    health = api.health()
    scan = api._scan_version_metadata()

    assert health["source_identity"] == scan["source_identity"] == identity
    assert health["pid"] == os.getpid()
    assert health["recognition_experiment"] == scan["recognition_experiment"]
    assert health["recognition_config"] == scan["recognition_config"]
    health["source_identity"]["commit"] = None
    assert api.health()["source_identity"] == identity
