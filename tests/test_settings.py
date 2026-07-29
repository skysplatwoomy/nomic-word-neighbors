import json

import pytest

from word_neighbors.settings import Settings, load_settings, save_settings


def test_missing_settings_uses_defaults(tmp_path):
    assert load_settings(tmp_path / "settings.json") == Settings(
        vocabulary_mode="100k",
        top_k=10,
    )


def test_settings_round_trip(tmp_path):
    path = tmp_path / "settings.json"
    expected = Settings(vocabulary_mode="300k", top_k=25)

    save_settings(path, expected)

    assert load_settings(path) == expected
    assert json.loads(path.read_text()) == {
        "format_version": 1,
        "top_k": 25,
        "vocabulary_mode": "300k",
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"format_version": 1, "vocabulary_mode": "all", "top_k": 10},
        {"format_version": 1, "vocabulary_mode": "50k", "top_k": 0},
        {"format_version": 99, "vocabulary_mode": "50k", "top_k": 10},
        {},
    ],
)
def test_invalid_settings_are_rejected(tmp_path, payload):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(RuntimeError, match="Invalid settings file"):
        load_settings(path)
