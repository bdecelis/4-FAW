import pytest

from faw.registry import LicenceError, Registry


def test_loads_bundled_registry(registry):
    ids = {e.id for e in registry.all()}
    assert {"acestep-1.5-base", "acestep-1.5-turbo", "gpt-oss-20b", "htdemucs", "mock-synth"} <= ids
    assert registry.checked_on == "2026-12-15"


def test_commercial_mode_allows_open_and_conditional_only(registry):
    assert registry.check("acestep-1.5-base", "commercial", "lego")
    assert registry.check("stable-audio-3-small", "commercial")
    with pytest.raises(LicenceError, match="non-commercial"):
        registry.check("yue", "commercial")
    with pytest.raises(LicenceError, match="unclear"):
        registry.check("htdemucs", "commercial")


def test_experimental_mode_allows_everything(registry):
    for e in registry.all():
        assert registry.allowed(e, "experimental")


def test_task_must_be_supported(registry):
    with pytest.raises(LicenceError, match="cannot do"):
        registry.check("acestep-1.5-turbo", "experimental", "lego")


def test_audit_lists_models_the_mode_disallows(registry):
    assert registry.audit(["acestep-1.5-base", "yue", "htdemucs"], "commercial") == ["htdemucs", "yue"]
    assert registry.audit(["yue"], "experimental") == []


def test_rejects_unknown_tier():
    with pytest.raises(ValueError):
        Registry.load({"models": [{"id": "x", "name": "x", "kind": "music", "tasks": [], "licence": "?", "tier": "maybe"}]})
