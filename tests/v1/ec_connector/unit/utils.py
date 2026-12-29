# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared config builders for EC connector unit tests."""

import uuid

import torch
from transformers import Qwen2VLConfig, Qwen2VLTextConfig

from tests.config_utils import create_test_vllm_config
from vllm.config import DeviceConfig, VllmConfig
from vllm.config.ec_events import ECEventsConfig
from vllm.config.ec_transfer import ECRole, ECTransferConfig
from vllm.config.parallel import ParallelConfig

# The scheduler derives its per-load ack count from the PCP size only under the
# `mp` backend -- which also keeps the world size off the local GPU count, so
# TP > 1 stays expressible on a single-GPU host.
_EXECUTOR_BACKEND = "mp"
_PCP_SIZE = 1


_EMBED_WIDTH = 32
_DEFAULT_EC_CPU_BYTES = 1 << 20


def create_ec_vllm_config(
    *,
    ec_role: ECRole = "ec_both",
    tensor_parallel_size: int = 1,
    rank: int = 0,
    dtype: torch.dtype = torch.float16,
    embed_width: int = _EMBED_WIDTH,
    encoder_output_widths: dict[str, int] | None = None,
    ec_events_config: ECEventsConfig | None = None,
) -> VllmConfig:
    """Build an offline `VllmConfig` for EC connector unit tests.

    `ec_transfer_config`, `parallel_config`, and `model_config` are real config
    objects backed by an offline multimodal `Qwen2VLConfig`, so role
    derivation, rank arithmetic, multimodal validation, and
    `get_inputs_embeds_size()` behave as they do in production without
    contacting Hugging Face Hub.

    Args:
        ec_role: EC role this instance plays. `is_ec_producer` and
            `is_ec_consumer` are derived from it, as in production.
        tensor_parallel_size: TP degree.
        rank: Global rank of this worker.
        dtype: Encoder cache dtype.
        embed_width: Hidden / inputs-embedding width (`get_inputs_embeds_size()`).
        encoder_output_widths: Per-modality encoder output width, as a
            producer measures it at startup. Defaults to `embed_width`.
        ec_events_config: EC events config. Defaults to events disabled.

    Returns:
        A fully initialized `VllmConfig` carrying the configs above.

    """
    parallel_config = ParallelConfig(
        tensor_parallel_size=tensor_parallel_size,
        prefill_context_parallel_size=_PCP_SIZE,
        distributed_executor_backend=_EXECUTOR_BACKEND,
        rank=rank,
    )
    ec_transfer_config = ECTransferConfig(
        # The role properties report False unless a connector is named.
        ec_connector="ECCPUConnector",
        ec_role=ec_role,
        engine_id=str(uuid.uuid4()),
        ec_connector_extra_config={"ec_cpu_bytes": _DEFAULT_EC_CPU_BYTES},
    )
    ec_transfer_config.mm_encoder_output_widths = (
        dict.fromkeys(("image", "video", "audio"), embed_width)
        if encoder_output_widths is None
        else encoder_output_widths
    )

    num_attention_heads = tensor_parallel_size
    if (
        embed_width % (num_attention_heads * 2) == 0
        and embed_width // num_attention_heads >= 6
    ):
        head_dim = embed_width // num_attention_heads
    else:
        head_dim = 16
    head_dim_half = head_dim // 2
    hf_config = Qwen2VLConfig(
        architectures=["Qwen2VLForConditionalGeneration"],
        text_config=Qwen2VLTextConfig(
            hidden_size=embed_width,
            intermediate_size=embed_width * 2,
            num_hidden_layers=1,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=1,
            head_dim=head_dim,
            vocab_size=152064,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 1000000.0,
                "mrope_section": [1, 1, head_dim_half - 2],
            },
        ),
    )
    vllm_config = create_test_vllm_config(
        hf_config,
        model_config_kwargs={"dtype": dtype},
        parallel_config=parallel_config,
        ec_transfer_config=ec_transfer_config,
        ec_events_config=ec_events_config,
        device_config=DeviceConfig("cpu"),
    )
    vllm_config.instance_id = f"ec-test-{uuid.uuid4()}"
    return vllm_config
