import pytest
import yaml

from src.config_loader import AppConfig, load_config


def test_default_detector_is_yolo():
    cfg = load_config()
    assert cfg.path_a.detector == "yolo"
    assert cfg.path_a.model_path.endswith("firedetect-11s.pt")


def test_detector_override_selects_rtdetr():
    cfg = load_config(detector="rtdetr")
    assert cfg.path_a.detector == "rtdetr"
    assert cfg.path_a.model_path.endswith("fire_rtdetr.pt")


def test_unknown_detector_rejected():
    with pytest.raises(ValueError):
        load_config(detector="ssd")


def _raw():
    from src.config_loader import PROJECT_ROOT

    return yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))


def test_threshold_ordering_validated():
    d = _raw()
    d["path_a"]["relay_rules"]["r1_high_conf_score"] = 0.3  # below r2
    with pytest.raises(ValueError):
        AppConfig.model_validate(d)


def test_persistence_frames_validated():
    d = _raw()
    d["path_a"]["min_persistence_frames"] = 50
    with pytest.raises(ValueError):
        AppConfig.model_validate(d)


def test_thinking_model_rejected():
    d = _raw()
    d["path_b_vlm"]["model_name"] = "qwen3-vl:4b-thinking"
    with pytest.raises(ValueError):
        AppConfig.model_validate(d)
