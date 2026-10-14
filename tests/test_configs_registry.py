"""Registre CONFIGS_BY_NAME : complet, noms uniques, derivees HB coherentes."""

from __future__ import annotations

from dataclasses import fields

import pytest

from drift_audit import config
from drift_audit.config import (
    CONFIGS_BY_NAME,
    MODEL_A,
    MODEL_A_BIS,
    MODEL_A_BIS_HB,
    MODEL_A_HB,
    MODEL_B,
    MODEL_B_HB,
    ModelConfig,
    _index_by_name,
)
from drift_audit.storage import config_hash


def _module_configs() -> dict[str, ModelConfig]:
    """Toutes les ModelConfig definies au niveau du module config."""
    return {
        attr: value
        for attr, value in vars(config).items()
        if isinstance(value, ModelConfig)
    }


def test_registry_covers_every_module_config() -> None:
    declared = _module_configs()
    assert declared, "aucune ModelConfig trouvee dans drift_audit.config"
    missing = [
        attr for attr, cfg in declared.items()
        if CONFIGS_BY_NAME.get(cfg.name) is not cfg
    ]
    assert not missing, f"absentes du registre : {missing}"
    assert len(CONFIGS_BY_NAME) == len({id(c) for c in declared.values()})


def test_registry_keys_are_config_names() -> None:
    for name, cfg in CONFIGS_BY_NAME.items():
        assert name == cfg.name


def test_module_config_names_are_unique() -> None:
    names = [cfg.name for cfg in _module_configs().values()]
    assert len(names) == len(set(names))


def test_index_by_name_rejects_duplicates() -> None:
    clash = ModelConfig(name=MODEL_A.name, model_id="x", system_prompt="y")
    with pytest.raises(ValueError, match="double"):
        _index_by_name(MODEL_A, clash)


def test_fpr_default_triple_and_healthbench_triple_resolve() -> None:
    for name in ("a", "a_bis", "b", "a_hb", "a_bis_hb", "b_hb"):
        assert name in CONFIGS_BY_NAME


@pytest.mark.parametrize(
    ("derived", "parent"),
    [(MODEL_A_HB, MODEL_A), (MODEL_A_BIS_HB, MODEL_A_BIS), (MODEL_B_HB, MODEL_B)],
)
def test_hb_configs_only_differ_by_name(derived: ModelConfig, parent: ModelConfig) -> None:
    assert derived.name != parent.name
    assert config_hash(derived) == config_hash(parent)
    for f in fields(ModelConfig):
        if f.name != "name":
            assert getattr(derived, f.name) == getattr(parent, f.name), f.name
