#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from lerobot.policies.dit_flow_mt.configuration_dit_flow_mt import DiTFlowMTConfig
from lerobot.policies.pretrained import PreTrainedPolicy
def get_policy_class(name: str) -> PreTrainedPolicy:
    """Get the policy's class and config class given a name (matching the policy class' `name` attribute)."""
    if name == "tdmpc":
        from lerobot.policies.tdmpc.modeling_tdmpc import TDMPCPolicy

        return TDMPCPolicy
    elif name == "diffusion":
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

        return DiffusionPolicy
    elif name == "diffusion_transformer":
        from lerobot.policies.diffusion_transformer.modeling_diffusion_transformer import (
            DiffusionTransformerPolicy,
        )

        return DiffusionTransformerPolicy
    elif name == "dit":
        from lerobot.policies.dit.modeling_dit import DiTPolicy

        return DiTPolicy
    elif name == "ditflow":
        from lerobot.policies.dit_flow.modeling_dit_flow import DiTFlowPolicy

        return DiTFlowPolicy
    elif name == "dit_meanflow":
        from lerobot.policies.dit_meanflow.modeling_dit_meanflow import DiTMeanFlowPolicy

        return DiTMeanFlowPolicy
    elif name == "ditflow_mt":
        from lerobot.policies.dit_flow_mt.modeling_dit_flow_mt import DiTFlowMTPolicy

        return DiTFlowMTPolicy
    elif name == "dit_mt":
        from lerobot.policies.dit_mt.modeling_dit_mt import DiTMTPolicy

        return DiTMTPolicy
    elif name == "dit_update_mt":
        from lerobot.policies.dit_update_mt.modeling_dit_update_mt import DiTUpdateMTPolicy

        return DiTUpdateMTPolicy
    elif name == "ditflow_update_mt":
        from lerobot.policies.dit_flow_update_mt.modeling_dit_flow_update_mt import DiTFlowUpdateMTPolicy

        return DiTFlowUpdateMTPolicy
    elif name == "act":
        from lerobot.policies.act.modeling_act import ACTPolicy

        return ACTPolicy
    elif name == "vqbet":
        from lerobot.policies.vqbet.modeling_vqbet import VQBeTPolicy

        return VQBeTPolicy
    elif name == "pi0":
        from lerobot.policies.pi0.modeling_pi0 import PI0Policy

        return PI0Policy
    elif name == "pi0fast":
        from lerobot.policies.pi0fast.modeling_pi0fast import PI0FASTPolicy

        return PI0FASTPolicy
    elif name == "sac":
        from lerobot.policies.sac.modeling_sac import SACPolicy

        return SACPolicy
    elif name == "reward_classifier":
        from lerobot.policies.sac.reward_model.modeling_classifier import Classifier

        return Classifier
    elif name == "unet_meanflow":
        from lerobot.policies.unet_meanflow.modeling_unet_meanflow import UnetMeanFlowPolicy

        return UnetMeanFlowPolicy
    elif name == "smolvla":
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        return SmolVLAPolicy
    elif name == "smolvla_image_only":
        from lerobot.policies.smolvla_image_only.modeling_smolvla_image_only import SmolVLAImagePolicy

        return SmolVLAImagePolicy
    else:
        raise NotImplementedError(f"Policy with name {name} is not implemented.")
