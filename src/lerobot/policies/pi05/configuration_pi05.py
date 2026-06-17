#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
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

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

DEFAULT_IMAGE_SIZE = 224


@PreTrainedConfig.register_subclass("pi05")
@dataclass
class PI05Config(PreTrainedConfig):
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    dtype: str = "float32"  # Options: "bfloat16", "float32"

    n_obs_steps: int = 1
    chunk_size: int = 50  # Number of action steps to predict, in openpi called "action_horizon"
    n_action_steps: int = 50  # Number of action steps to execute

    # Shorter state and action vectors will be padded to these dimensions
    max_state_dim: int = 32
    max_action_dim: int = 32

    # Flow matching parameters: see openpi `PI0Pytorch`
    num_inference_steps: int = 10
    # Inference Euler-step schedule. Default uniform spacing in τ ∈ [0, 1].
    # "power2_front_loaded": τ_k = 1 - (k/N)², spends more steps near τ=1
    # where the per-branch loss probe found the model is most miscalibrated.
    inference_schedule: str = "uniform"
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    min_period: float = 4e-3
    max_period: float = 4.0

    # Real-Time Chunking (RTC) configuration
    rtc_config: RTCConfig | None = None

    image_resolution: tuple[int, int] = (
        DEFAULT_IMAGE_SIZE,
        DEFAULT_IMAGE_SIZE,
    )  # see openpi `preprocessing_pytorch.py`

    # Add empty images. Used to add empty cameras when no image features are present.
    empty_cameras: int = 0

    tokenizer_max_length: int = 200  # see openpi `__post_init__`

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.QUANTILES,  # Pi0.5 uses quantiles for state
            "ACTION": NormalizationMode.QUANTILES,  # Pi0.5 uses quantiles for action
        }
    )

    # Training settings
    gradient_checkpointing: bool = False  # Enable gradient checkpointing for memory optimization
    compile_model: bool = False  # Whether to use torch.compile for model optimization
    compile_mode: str = "max-autotune"  # Torch compile mode
    device: str | None = None  # Device to use for the model (None = auto-detect)

    # Finetuning settings
    freeze_vision_encoder: bool = False  # Freeze only the vision encoder
    train_expert_only: bool = False  # Freeze entire VLM, train only action expert and projections

    # Classifier-free guidance (CFG): 4-way (full | state+vision | state only | uncond)
    cfg_enabled: bool = False  # Enable 4-way CFG during training: shared prefix, 4 suffix branches, averaged loss
    cfg_guidance_scale_vision: float = 1.0  # scale_v: vision effect (v_sv - v_s) in v = v_o + scale_s*(v_s-v_o) + scale_v*(v_sv-v_s) + scale_p*(v_svp-v_sv)
    cfg_guidance_scale_prompt: float = 1.0  # scale_p: prompt effect (v_svp - v_sv)
    cfg_guidance_scale_state: float = 1.0  # scale_s: state effect (v_s - v_o)
    cfg_enabled_inference: bool = False  # Enable 4-way CFG during inference
    debug_save_attn_mask: bool = False  # If True, save last att_2d_masks to model._debug_attn_2d_masks (for tests/viz)

    # Learned guidance scale head: predicts per-sample, per-timestep (s_state, s_vision, s_prompt)
    cfg_scale_head_enabled: bool = False  # Replace fixed CFG scales with a learned MLP head
    cfg_scale_head_hidden_dim: int = 256  # Hidden dimension of the scale head MLP
    train_scale_head_only: bool = False  # Freeze entire model, train only the scale head

    # Scale-in-chunk: predict (s_state, s_vision, s_prompt) as extra suffix tokens
    # that attend to prefix only. The action branches cannot attend to the scale
    # tokens (velocities unaffected by scales at computation time); scales are
    # applied post-hoc via Shapley composition.
    #
    # Two training modes:
    #   - scale_in_chunk_per_branch_loss_weight = 0.0 → variant A (retrofit).
    #     Only the composition MSE drives training; use with train_scale_head_only
    #     + frozen 8-way CFG base checkpoint.
    #   - scale_in_chunk_per_branch_loss_weight > 0.0 → variant B1 (co-train).
    #     Loss = per_branch_loss_weight · mean_per_branch_mse + composition_mse.
    #     Use starting from a non-CFG PI0.5 checkpoint, everything trains.
    scale_in_chunk_enabled: bool = False
    scale_in_chunk_per_branch_loss_weight: float = 0.0

    # Optimizer settings: see openpi `AdamW`
    optimizer_lr: float = 2.5e-5  # see openpi `CosineDecaySchedule: peak_lr`
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0

    # Scheduler settings: see openpi `CosineDecaySchedule`
    # Note: These will auto-scale if --steps < scheduler_decay_steps
    # For example, --steps=3000 will scale warmup to 100 and decay to 3000
    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    tokenizer_max_length: int = 200  # see openpi `__post_init__`

    def __post_init__(self):
        super().__post_init__()

        # Validate configuration
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot be greater than chunk_size ({self.chunk_size})"
            )

        if self.paligemma_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid paligemma_variant: {self.paligemma_variant}")

        if self.action_expert_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid action_expert_variant: {self.action_expert_variant}")

        if self.dtype not in ["bfloat16", "float32"]:
            raise ValueError(f"Invalid dtype: {self.dtype}")

        if self.cfg_scale_head_enabled and not self.cfg_enabled:
            raise ValueError("cfg_scale_head_enabled requires cfg_enabled=True")

        if self.train_scale_head_only and not (
            self.cfg_scale_head_enabled or self.scale_in_chunk_enabled
        ):
            raise ValueError(
                "train_scale_head_only requires cfg_scale_head_enabled=True "
                "or scale_in_chunk_enabled=True"
            )

        if self.scale_in_chunk_enabled and not self.cfg_enabled:
            raise ValueError("scale_in_chunk_enabled requires cfg_enabled=True")
        if self.scale_in_chunk_enabled and self.cfg_scale_head_enabled:
            raise ValueError(
                "scale_in_chunk_enabled and cfg_scale_head_enabled are mutually exclusive"
            )

    def validate_features(self) -> None:
        """Validate and set up input/output features."""
        for i in range(self.empty_cameras):
            key = OBS_IMAGES + f".empty_camera_{i}"
            empty_camera = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(3, *self.image_resolution),  # Use configured image resolution
            )
            self.input_features[key] = empty_camera

        if OBS_STATE not in self.input_features:
            state_feature = PolicyFeature(
                type=FeatureType.STATE,
                shape=(self.max_state_dim,),  # Padded to max_state_dim
            )
            self.input_features[OBS_STATE] = state_feature

        if ACTION not in self.output_features:
            action_feature = PolicyFeature(
                type=FeatureType.ACTION,
                shape=(self.max_action_dim,),  # Padded to max_action_dim
            )
            self.output_features[ACTION] = action_feature

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
