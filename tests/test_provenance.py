from fedtoy import provenance


def test_revision_without_git(monkeypatch):
    monkeypatch.delenv("SOURCE_REVISION", raising=False)

    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(provenance.subprocess, "run", missing)
    assert provenance.code_revision() == "unavailable-in-image"
    monkeypatch.setenv("SOURCE_REVISION", "build-123")
    assert provenance.code_revision() == "build-123"
    assert len(provenance.source_hash()) == 64
