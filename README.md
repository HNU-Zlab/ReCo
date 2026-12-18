# ReCo inference for LIBERO

Run a ReCo policy on **LIBERO-Long**, **LIBERO-Goal**, or **LIBERO-Spatial**. The policy takes two RGB camera views, an eight-dimensional robot state, and a language instruction. Each call returns one seven-dimensional action per batch element.

**Model weights are required and are not included in this repository.** To run the example, you need the shared DiTFlow, DINOv2, and CLIP weights plus the LIBERO-Long T9 adapter. Once these files are in place, inference runs offline.

[Installation](#installation) · [Checkpoints](#checkpoints) · [Quick start](#quick-start) · [Policy inputs and outputs](#policy-inputs-and-outputs) · [Troubleshooting](#troubleshooting)

## Installation

Run the commands below from the repository root, alongside [`reco_policy.py`](reco_policy.py). Use a fresh Python environment so the loader can import the bundled versions of LeRobot and PEFT from [`source/lerobot/`](source/lerobot/) and [`source/peft/`](source/peft/). All three suites use the same code.

```bash
python3.10 -m venv ../reco-env
source ../reco-env/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

The tested setup used Linux x86_64, Python 3.10.21, PyTorch 2.14.0 with CUDA 13.0, and an NVIDIA RTX 3090 with driver 580.196.07. See [requirements.txt](requirements.txt) for the pinned dependencies. The example runs without a LIBERO simulator.

## Checkpoints

All three suites share the same DiTFlow backbone and encoders. Each suite has its own **T9 adapter bank**, saved after learning all ten tasks. A T9 checkpoint contains the adapters for task IDs 0 through 9. You do not need earlier checkpoints.

### Shared weights

Download the three files below from Hugging Face. Each link points to the exact revision tested with ReCo. Save each file under the indicated name in its linked directory, alongside `config.json`. Keep the snapshot directory names intact so the offline loader can find the encoders.

| Component | Local directory | Required filename | Download |
| --- | --- | --- | --- |
| DiTFlow backbone | [`models/ditflow_backbone/`](models/ditflow_backbone/) | `model.safetensors` | [Download](https://huggingface.co/continuallearning/dit_flow_mt_libero_90_pretrain/resolve/72a252f22a165b77e6b7a52ffb4304e02b6b9ee8/model.safetensors?download=true) |
| DINOv2 image encoder | [`facebook/dinov2-base` snapshot](assets/huggingface/hub/models--facebook--dinov2-base/snapshots/f9e44c814b77203eaa57a6bdbbd535f21ede1415/) | `model.safetensors` | [Download](https://huggingface.co/facebook/dinov2-base/resolve/f9e44c814b77203eaa57a6bdbbd535f21ede1415/model.safetensors?download=true) |
| CLIP text encoder | [`openai/clip-vit-base-patch32` snapshot](assets/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/) | `pytorch_model.bin` | [Download](https://huggingface.co/openai/clip-vit-base-patch32/resolve/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/pytorch_model.bin?download=true) |

**DiTFlow and DINOv2 both use the filename `model.safetensors`.** Save them in separate directories to avoid overwriting either file.

### Suite adapters

Obtain the ReCo T9 adapter for your suite separately. Place **`adapter_model.safetensors`** next to **`adapter_config.json`** in the directory for your suite. Pass the directory to `load_policy`, not the individual file.

| Suite | `suite` argument | Adapter directory | Weights |
| --- | --- | --- | --- |
| LIBERO-Long | `"long"` | [`models/reco_adapters/libero_long/T9/`](models/reco_adapters/libero_long/T9/) | [Download](https://huggingface.co/HNU-Zlab/ReCo-adapters/resolve/cd64d26d610f34ff5abd36934179fffd2ba9972e/libero_long/T9/adapter_model.safetensors?download=true) |
| LIBERO-Goal | `"goal"` | [`models/reco_adapters/libero_goal/T9/`](models/reco_adapters/libero_goal/T9/) | [Download](https://huggingface.co/HNU-Zlab/ReCo-adapters/resolve/cd64d26d610f34ff5abd36934179fffd2ba9972e/libero_goal/T9/adapter_model.safetensors?download=true) |
| LIBERO-Spatial | `"spatial"` | [`models/reco_adapters/libero_spatial/T9/`](models/reco_adapters/libero_spatial/T9/) | [Download](https://huggingface.co/HNU-Zlab/ReCo-adapters/resolve/cd64d26d610f34ff5abd36934179fffd2ba9972e/libero_spatial/T9/adapter_model.safetensors?download=true) |

## Quick start

The following smoke test selects task 4 from the LIBERO-Long adapter bank and runs ten steps with synthetic observations. Set `suite` to `"goal"` or `"spatial"` to try another bank.

```bash
python -B - <<'PY'
import torch
from reco_policy import load_policy

suite = "long"
task_id = 4
policy, peft_model = load_policy(
    f"models/reco_adapters/libero_{suite}/T9",
    native_task_id=task_id,
    suite=suite,
    device="cuda",
    verify_backbone=True,
)

torch.manual_seed(123)
policy.reset()
for step in range(10):
    obs = {
        "observation.images.image": torch.rand(1, 3, 256, 256).cuda(),
        "observation.images.wrist_image": torch.rand(1, 3, 256, 256).cuda(),
        "observation.state": torch.rand(1, 8).cuda(),
        "task": ["put the box in the bowl"],
    }
    action = policy.select_action(obs)
    assert action.shape == (1, 7)
    assert torch.isfinite(action).all()
    if step == 0:
        print("First action", action[0].tolist())

print("PASS")
PY
```

`verify_backbone=True` compares each loaded backbone tensor with its checkpoint value. The example prints `PASS` when all ten calls return finite actions of shape `[1, 7]`. The synthetic instruction and observations only exercise the inference path. Measuring task success requires a separate LIBERO environment, initial states, and an evaluation loop.

## Policy inputs and outputs

Call `policy.select_action(obs)` once per step. Put all tensors on the same CUDA device as the policy. Use the same batch size `B` throughout an episode.

| Observation key | Shape or type | Values |
| --- | --- | --- |
| `observation.images.image` | `[B, 3, 256, 256]` | Main camera, RGB, float32 in [0, 1] |
| `observation.images.wrist_image` | `[B, 3, 256, 256]` | Wrist camera, RGB, float32 in [0, 1] |
| `observation.state` | `[B, 8]` | XYZ position in meters, axis-angle rotation in radians, and two gripper values |
| `task` | List of `B` strings | One English instruction per observation |

The policy normalizes inputs internally and returns a denormalized action tensor of shape `[B, 7]`.

- **Task selection** — `native_task_id` selects the adapter. The `task` string provides language input. For a rollout, use the instruction that matches the selected task.
- **Episode boundaries** — Keep both `policy` and `peft_model` alive. Call `policy.reset()` once at the start of each episode. Resetting every step clears the observation history and queued actions.
- **Switching tasks** — Load one policy per Python process. Start a fresh process when changing the suite or task ID. The bundled PEFT implementation shares adapter layer state across instances.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Missing checkpoint or offline cache error | The loader lists missing or empty files before loading the policy. Restore the listed files at the paths shown under [Checkpoints](#checkpoints), then retry. |
| Import error or unexpected network request | Start a clean Python process from the repository root. Load the policy before importing external LeRobot, PEFT, or Hugging Face modules. |
| No matching discriminator for a task | Check that the adapter directory matches `suite`, choose an ID from 0 to 9, and retry in a fresh process. |

## Scope and licensing

This repository contains the LIBERO inference path from `ReCo_main_method_20261123`. It omits the ReCo training pipeline, datasets, and evaluation scripts. The bundled framework code retains some shared training utilities.

See the [licensing notices](LICENSE), [LeRobot license](source/lerobot/LICENSE), [PEFT license](source/peft/LICENSE), and [backbone model card](models/ditflow_backbone/README.md). The root notice summarizes component licenses. No project-wide license has been specified.
