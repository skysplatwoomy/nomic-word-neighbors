import json

import pytest

from word_neighbors.settings import Settings, load_settings, save_settings


def test_missing_settings_uses_defaults(tmp_path):
    assert load_settings(tmp_path / "settings.json") == Settings(
        vocabulary_mode="100k",
        top_k=30,
        ranking_mode="hybrid",
        definition_details="off",
        balance_senses=True,
    )


def test_settings_round_trip(tmp_path):
    path = tmp_path / "settings.json"
    expected = Settings(
        vocabulary_mode="300k",
        top_k=25,
        definition_details="short",
    )

    save_settings(path, expected)

    assert load_settings(path) == expected
    assert json.loads(path.read_text()) == {
        "format_version": 4,
        "balance_senses": True,
        "definition_details": "short",
        "ranking_mode": "hybrid",
        "top_k": 25,
        "vocabulary_mode": "300k",
    }


def test_version_one_settings_migrate_to_hybrid(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "vocabulary_mode": "300k",
                "top_k": 12,
            }
        )
    )

    assert load_settings(path) == Settings(
        vocabulary_mode="300k",
        top_k=12,
        ranking_mode="hybrid",
        definition_details="off",
        balance_senses=True,
    )


def test_version_two_settings_enable_sense_balance_on_migration(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "format_version": 2,
                "vocabulary_mode": "300k",
                "top_k": 12,
                "ranking_mode": "definition",
                "show_details": True,
            }
        )
    )

    assert load_settings(path) == Settings(
        vocabulary_mode="300k",
        top_k=12,
        ranking_mode="definition",
        definition_details="on",
        balance_senses=True,
    )


def test_version_three_settings_preserve_details_and_sense_balance(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "format_version": 3,
                "vocabulary_mode": "ultra",
                "top_k": 18,
                "ranking_mode": "definition",
                "show_details": True,
                "balance_senses": False,
            }
        )
    )

    assert load_settings(path) == Settings(
        vocabulary_mode="ultra",
        top_k=18,
        ranking_mode="definition",
        definition_details="on",
        balance_senses=False,
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"format_version": 1, "vocabulary_mode": "all", "top_k": 10},
        {"format_version": 1, "vocabulary_mode": "50k", "top_k": 0},
        {
            "format_version": 3,
            "vocabulary_mode": "50k",
            "top_k": 10,
            "ranking_mode": "hybrid",
            "show_details": False,
            "balance_senses": "yes",
        },
        {
            "format_version": 4,
            "vocabulary_mode": "50k",
            "top_k": 10,
            "ranking_mode": "hybrid",
            "definition_details": "verbose",
            "balance_senses": True,
        },
        {"format_version": 99, "vocabulary_mode": "50k", "top_k": 10},
        {},
    ],
)
def test_invalid_settings_are_rejected(tmp_path, payload):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(RuntimeError, match="Invalid settings file"):
        load_settings(path)
