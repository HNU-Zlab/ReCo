"""Load the shared DiTFlow backbone and a local ReCo adapter bank for LIBERO."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKBONE = ROOT / "models/ditflow_backbone"
HF_HOME = ROOT / "assets/huggingface"
HUB = HF_HOME / "hub"


def _check_checkpoints(adapter):
    """Report missing local files before importing the model libraries."""
    files = [
        BACKBONE / "config.json",
        BACKBONE / "model.safetensors",
        adapter / "adapter_config.json",
        adapter / "adapter_model.safetensors",
    ]
    for repo, filename in (
        ("models--facebook--dinov2-base", "model.safetensors"),
        ("models--openai--clip-vit-base-patch32", "pytorch_model.bin"),
    ):
        ref = HUB / repo / "refs/main"
        if not ref.is_file():
            files.append(ref)
            continue
        snapshot = HUB / repo / "snapshots" / ref.read_text().strip()
        files.extend([snapshot / "config.json", snapshot / filename])

    missing = []
    for path in files:
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path))
    if missing:
        raise FileNotFoundError(
            "Missing or empty ReCo files:\n  - " + "\n  - ".join(missing)
            + "\nSee README.md (Checkpoints). The loader runs offline."
        )


def load_policy(adapter, native_task_id=None, suite="long", device="cuda", verify_backbone=False):
    """Load one policy per process and keep both returned objects alive.

    Relative adapter directories are resolved from this repository. Call
    policy.reset() at the start of each episode, then policy.select_action(obs).
    """
    if suite not in ("long", "goal", "spatial"):
        raise ValueError(f"Unknown LIBERO suite {suite!r}. Choose long, goal or spatial.")
    if native_task_id is not None and native_task_id not in range(10):
        raise ValueError("A LIBERO T9 task ID must be in the range 0 to 9.")
    adapter = ROOT / Path(adapter).expanduser()
    _check_checkpoints(adapter)

    source = str(ROOT / "source")
    if source not in sys.path:
        sys.path.insert(0, source)
    os.environ.update(
        HF_HOME=str(HF_HOME),
        HF_HUB_CACHE=str(HUB),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    os.environ.pop("TRANSFORMERS_CACHE", None)

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class
    from lerobot.scripts.clare import PeftWrapperPolicy
    from peft import PeftModel

    cfg = PreTrainedConfig.from_pretrained(str(BACKBONE))
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(str(BACKBONE), config=cfg)
    if verify_backbone:
        import torch
        from safetensors import safe_open

        with safe_open(str(BACKBONE / "model.safetensors"), framework="pt", device="cpu") as saved:
            current = policy.state_dict()
            if set(current) != set(saved.keys()):
                raise ValueError("The backbone checkpoint keys do not match the policy.")
            for name, value in current.items():
                if not torch.equal(value.detach().cpu(), saved.get_tensor(name)):
                    raise ValueError(f"Backbone tensor mismatch: {name}")

    peft = PeftModel.from_pretrained(
        PeftWrapperPolicy(policy), str(adapter), is_trainable=False, autocast_adapter_dtype=False
    )
    if native_task_id is not None:
        for layer in peft.base_model.adapter_layers:
            matches = [
                (i, d.connected_adapter_indices.item())
                for i, d in enumerate(layer.clare_discriminators[layer.adapter_name])
                if d.task_id.item() == native_task_id
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected one discriminator for task {native_task_id}, got {matches}")
            layer._forced_discriminator_id, layer._forced_adapter_id = matches[0]
    policy.eval()
    peft.eval()
    policy.reset()
    return policy, peft
