import json
from pathlib import Path

from mlc_llm.interface.package import build_model_library


def test_package_model_image_input(tmp_path: Path):
    entries = []
    for model_id, config in [
        ("vision", {"model_config": {"vision_config": {"image_size": 336}}}),
        ("text", {"model_config": {"hidden_size": 512}}),
    ]:
        model_dir = tmp_path / model_id
        model_dir.mkdir()
        (model_dir / "mlc-chat-config.json").write_text(json.dumps(config), encoding="utf-8")
        (model_dir / "tensor-cache.json").write_text('{"records": []}', encoding="utf-8")
        entries.append(
            {
                "model": str(model_dir),
                "model_id": model_id,
                "model_lib": model_id,
                "estimated_vram_bytes": 1024,
                "bundle_weight": True,
            }
        )

    app_config = tmp_path / "mlc-app-config.json"
    build_model_library(
        {
            "model_list": entries,
            "model_lib_path_for_prepare_libs": {"vision": "vision.tar", "text": "text.tar"},
        },
        "iphone",
        tmp_path / "bundle",
        app_config,
    )

    records = json.loads(app_config.read_text(encoding="utf-8"))["model_list"]
    assert {entry["model_id"]: entry["supports_image_input"] for entry in records} == {
        "vision": True,
        "text": False,
    }
