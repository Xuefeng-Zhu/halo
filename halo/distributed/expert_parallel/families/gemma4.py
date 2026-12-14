"""EP layer for Gemma-4 routed experts (the router is in the parent decoder layer)."""

from __future__ import annotations

import functools
import logging
from pathlib import Path

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.hardware import available_host_ram_bytes
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.moe.family_specs import GEMMA4
from halo.runtime.ranks import get_global_world_size


class EPGemma4MoELayer(EPMoELayerBase):
    """EP layer for ``Gemma4TextExperts``. Gemma4 inlines MoE compute in its decoder layer, so only the experts are
    replaced; the sibling router stays FSDP-managed and bf16 (fp32 would reach DeepEP's bf16-only combine)."""

    HF_MODULE_NAMES = ("Gemma4TextExperts",)
    FAMILY = GEMMA4

    # The router is a sibling module in the decoder layer, so only expert grad-sync hooks register.
    _ROUTER_ATTR = None
    _SIBLING_ROUTER_ATTR = "router"

    def install_sibling_router_agreement(self, parent: nn.Module) -> None:
        super().install_sibling_router_agreement(parent)
        if self.ep_size == 2 and self.expert_tp_size == 1 and type(parent).__name__ == "Gemma4TextDecoderLayer":
            _install_store(type(parent))

    @classmethod
    def _find_experts_container(cls, layer: nn.Module) -> nn.Module:
        """The wrapped module is itself the expert container."""
        return layer

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        """No-op: the sibling ``Gemma4TextRouter`` passes the routing decision in already made."""

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Match ``Gemma4TextExperts.forward``: tokens are already flat ``[B*S, H]``."""
        return self._dispatch_compute_combine(
            hidden_states, top_k_index.long(), top_k_weights.float(), hidden_states.dtype
        )


logger = logging.getLogger(__name__)
_MIB = 1 << 20


class ActivationStore(torch.autograd.graph.saved_tensors_hooks):
    """Keep dense decoder activations in their original dtype and stride on pinned host memory."""

    def __init__(self, layer: nn.Module, budget: int = 1 << 40):
        self.weights = {p.untyped_storage() for p in layer.parameters() if not hasattr(p, "to_local")}
        self.copied = 0
        self.remaining = budget
        super().__init__(self.pack, self.unpack)

    def __exit__(self, *exc):
        self.weights.clear()
        return super().__exit__(*exc)

    def pack(self, tensor):
        if (
            type(tensor) is not torch.Tensor
            or not tensor.is_cuda
            or tensor.dtype not in (torch.bfloat16, torch.float32)
            or tensor.nbytes < _MIB
            or (tensor.is_leaf and tensor.requires_grad)
            or not (tensor.is_contiguous() or (tensor.ndim == 4 and tensor.transpose(1, 2).is_contiguous()))
            or tensor.untyped_storage() in self.weights
        ):
            return tensor.detach()
        # The caching pinned allocator rounds each request to the next power of two.
        charge = 1 << (tensor.nbytes - 1).bit_length()
        if charge > self.remaining:
            return tensor.detach()
        self.remaining -= charge
        host = torch.empty_strided(tensor.size(), tensor.stride(), dtype=tensor.dtype, device="cpu", pin_memory=True)
        host.copy_(tensor, non_blocking=True)
        self.copied += tensor.nbytes
        return host, tensor.device, torch.cuda.current_stream(tensor.device).record_event()

    @staticmethod
    def unpack(saved):
        if isinstance(saved, torch.Tensor):
            return saved
        host, device, copied = saved
        torch.cuda.current_stream(device).wait_event(copied)
        return host.to(device, non_blocking=True, memory_format=torch.preserve_format)


def _activation_allowance(root: Path, available: int) -> int:
    """Per-rank pinned allowance. Only fall back to v1 when the v2 limit file is absent."""
    if available <= 0:
        return 0
    try:
        try:
            limit = (root / "memory.max").read_text().strip()
            current = root / "memory.current"
        except FileNotFoundError:
            limit = str(int((root / "memory/memory.limit_in_bytes").read_text()))
            current = root / "memory/memory.usage_in_bytes"
        if limit != "max":
            used = int(current.read_text())
            if used < 0:
                return 0
            available = min(available, int(limit) - used)
    except (OSError, ValueError):
        return 0
    # Split between the two ranks and leave one quarter free for other allocations.
    return max(0, available) * 3 // 8


@functools.cache
def _host_budget() -> int:
    return _activation_allowance(Path("/sys/fs/cgroup"), available_host_ram_bytes() or 0)


def offloaded_layers(config, tokens: int, device_bytes: int) -> int:
    """Size the resident suffix for full-parameter BF16 training with AdamW on a single EP pair."""
    if not tokens:
        return 0
    layers, width = config.num_hidden_layers, config.hidden_size
    # Eight bytes per logit for the BF16 softcap pair and FP32 loss.
    head = tokens * config.vocab_size * 8
    # Each assignment retains its sorted input, gate/up, product and down output for backward.
    routed = 2 * config.top_k_experts * (2 * width + 3 * config.moe_intermediate_size)
    # Include attention, normalization, routing and the parallel dense branch.
    block = tokens * (routed + 43 * width)
    # Reserve 60% for parameter shards, gradients, AdamW moments, communication and fragmentation.
    remaining = max(0, device_bytes * 40 // 100 - head)
    # For shapes over budget, leave extra room for attention scores and uneven expert loads.
    shortfall = max(0, layers - remaining // block)
    return min(layers, shortfall * 2 + (shortfall + 1) // 2)


def _eligible(layer, x) -> bool:
    experts = getattr(layer, "experts", None)
    if (
        torch.compiler.is_compiling()
        or not isinstance(experts, EPGemma4MoELayer)
        or not layer.training
        or not torch.is_grad_enabled()
    ):
        return False
    config = experts.ep_config
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and not layer.gradient_checkpointing
        and active_recompute_scope() is None
        and config.stage_world_size == config.ep_size == get_global_world_size() == 2
        and config.expert_tp_size == config.num_ep_groups == 1
        and config.node_local
        and not (config.fp32_experts or config.fp32_router or config.experts_fsdp_managed)
        and config.expert_lora is None
        and experts._lowp is None
        and experts._use_grouped_mm
        and experts.gate_up_proj.requires_grad
        and experts.down_proj.requires_grad
        and experts.gate_up_proj.dtype == experts.down_proj.dtype == torch.bfloat16
        and type(layer.self_attn).__name__ == "Gemma4TextAttention"
        and layer.self_attn.q_proj.weight.requires_grad
        and layer.self_attn.q_proj.weight.dtype == torch.bfloat16
        and layer.self_attn.q_proj.weight.shape[0] == layer.config.num_attention_heads * layer.self_attn.head_dim
        and torch.cuda.get_device_capability(x.device) == (9, 0)
        and not torch.cuda.is_current_stream_capturing()
    )


def _install_store(owner: type) -> None:
    original = owner.forward
    if getattr(original, "_gemma_store", False):
        return

    @functools.wraps(original)
    def forward(layer, hidden_states, *args, **kwargs):
        if not _eligible(layer, hidden_states):
            return original(layer, hidden_states, *args, **kwargs)
        tokens = hidden_states.shape[0] * hidden_states.shape[1]
        capacity = torch.cuda.get_device_properties(hidden_states.device).total_memory
        count = offloaded_layers(layer.config, tokens, capacity)
        if layer.layer_idx >= count:
            return original(layer, hidden_states, *args, **kwargs)
        budget = _host_budget() // count
        if not budget:
            if not getattr(layer, "_store_skipped", False):
                if layer.layer_idx == 0:
                    logger.warning(
                        "Cannot establish a safe host memory budget for Gemma4 EP2. Keeping activations on GPU."
                    )
                layer._store_skipped = True
            return original(layer, hidden_states, *args, **kwargs)
        store = ActivationStore(layer, budget)
        with store:
            result = original(layer, hidden_states, *args, **kwargs)
        if layer.layer_idx == 0 and not getattr(layer, "_store_announced", False):
            logger.info(
                f"Gemma4 EP2 saved activation offload: {count} layers, {budget // _MIB} MiB host budget per layer, first layer copied {store.copied // _MIB} MiB"
            )
            layer._store_announced = True
        return result

    forward._gemma_store = True
    patch_layer_forward(owner, forward)
