"""
Fast State Dict Extraction for FSDP Migration

This module provides optimized state dict extraction that bypasses the overhead
of `get_state_dict()` by directly accessing FSDP's internal `_local_shard` buffers.

Key insight: Since we use `dcp.save(..., no_dist=True)`, we don't need the
collective coordination that ShardedTensor provides. We only need the raw
local shard data.

Performance:
- get_state_dict(): ~4 seconds for 8B model
- FastLocalStateExtractor.extract_state_dicts(): ~100-300ms

Usage:
    # After FSDP init:
    extractor = FastLocalStateExtractor(fsdp_model, optimizer)

    # During migration (replaces get_state_dict):
    model_state, optim_state = extractor.extract_state_dicts(model, optimizer)
"""

import logging
import warnings
from typing import Dict, Any, Optional, Tuple, List

import torch
import torch.nn as nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

logger = logging.getLogger(__name__)


def _check_fsdp_internals_available() -> bool:
    """Check if required FSDP internal APIs are available."""
    try:
        from torch.distributed.fsdp._common_utils import _get_module_fsdp_state
        return True
    except ImportError:
        return False


class FastLocalStateExtractor:
    """
    Extract local shards without ShardedTensor overhead.

    This class caches FSDP metadata at initialization and provides fast
    extraction of model and optimizer state by directly accessing internal
    `_local_shard` buffers.

    The metadata cached includes:
    - Parameter FQNs from `flat_param._fqns`
    - Full tensor shapes from `flat_param._shapes`
    - Shard info from `flat_param._shard_param_infos`
    - Shard offsets (rank * shard_size)

    Limitations:
    - Relies on FSDP private APIs (`_local_shard`, `_shard_param_infos`)
    - May break with future PyTorch versions
    - Falls back to get_state_dict() if APIs are missing
    """

    def __init__(self, model: FSDP, optimizer: torch.optim.Optimizer):
        """
        Cache metadata on first call.

        Args:
            model: FSDP-wrapped model
            optimizer: Optimizer for the model
        """
        self._model_metadata: Dict[str, Dict[str, Any]] = {}
        self._optim_param_to_fqn: Dict[int, str] = {}
        self._flat_param_to_fqns: Dict[int, List[str]] = {}
        self._use_fallback = False
        self._model_ref = model
        self._optimizer_ref = optimizer

        if not _check_fsdp_internals_available():
            logger.warning(
                "FSDP internal APIs not available, falling back to get_state_dict()"
            )
            self._use_fallback = True
            return

        self._build_metadata_cache(model, optimizer)

    def _build_metadata_cache(self, model: FSDP, optimizer: torch.optim.Optimizer):
        """
        Cache FQNs, shapes, offsets - called once at init.

        This method iterates through all FSDP modules and extracts:
        - Parameter FQNs and their positions in the flat parameter
        - Shard offsets for extracting the local shard data
        - Optimizer param-to-FQN mapping for state extraction

        Args:
            model: FSDP-wrapped model
            optimizer: Optimizer for the model
        """
        from torch.distributed.fsdp._common_utils import _get_module_fsdp_state

        logger.info("Building FSDP metadata cache for fast extraction...")

        # Track which flat_params we've already processed to avoid duplicates
        processed_flat_params = set()

        # Iterate through all FSDP modules
        for fsdp_module in FSDP.fsdp_modules(model):
            state = _get_module_fsdp_state(fsdp_module)
            if state is None:
                continue

            # Check for handles (FSDP internal structure)
            handles = []
            if hasattr(state, '_handle') and state._handle is not None:
                handles = [state._handle]
            elif hasattr(state, '_handles') and state._handles:
                handles = state._handles

            for handle in handles:
                if not hasattr(handle, 'flat_param'):
                    continue

                flat_param = handle.flat_param

                # Skip if we've already processed this flat_param
                flat_param_id = id(flat_param)
                if flat_param_id in processed_flat_params:
                    continue
                processed_flat_params.add(flat_param_id)

                # Check if this is use_orig_params mode
                use_orig_params = getattr(handle, '_use_orig_params', False)

                if not hasattr(flat_param, '_fqns'):
                    logger.warning(
                        f"flat_param missing _fqns attribute, skipping"
                    )
                    continue

                fqns_for_this_flat_param = []

                for i, fqn in enumerate(flat_param._fqns):
                    # Get shard info
                    if not hasattr(flat_param, '_shard_param_infos'):
                        continue

                    shard_info = flat_param._shard_param_infos[i]

                    # Only include parameters that are in this rank's shard
                    if not shard_info.in_shard:
                        continue

                    self._model_metadata[fqn] = {
                        'flat_param_ref': flat_param,
                        'flat_param_id': flat_param_id,
                        'param_index': i,
                        'offset': shard_info.offset_in_shard,
                        'numel': shard_info.numel_in_shard,
                        'shape': flat_param._shapes[i] if hasattr(flat_param, '_shapes') else None,
                        'use_orig_params': use_orig_params,
                    }
                    fqns_for_this_flat_param.append(fqn)

                self._flat_param_to_fqns[flat_param_id] = fqns_for_this_flat_param

        # Build optimizer param -> FQN mapping
        # With use_orig_params=True, named_parameters() returns the original params
        for name, param in model.named_parameters():
            self._optim_param_to_fqn[id(param)] = name

        logger.info(
            f"  Cached {len(self._model_metadata)} parameters, "
            f"{len(self._optim_param_to_fqn)} optimizer param mappings"
        )

    def extract_state_dicts(
        self,
        model: Optional[FSDP] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        """
        Extract fresh data using cached metadata (~100-300ms).

        This method directly accesses the GPU buffers to extract the current
        parameter values without creating ShardedTensor wrappers.

        Args:
            model: FSDP-wrapped model (optional, uses cached reference if not provided)
            optimizer: Optimizer (optional, uses cached reference if not provided)

        Returns:
            Tuple of (model_state_dict, optimizer_state_dict)
        """
        if self._use_fallback:
            return self._fallback_get_state_dict(model or self._model_ref, optimizer or self._optimizer_ref)

        model = model or self._model_ref
        optimizer = optimizer or self._optimizer_ref

        model_state = self._extract_model_state()
        optim_state = self._extract_optimizer_state(optimizer)

        return model_state, optim_state

    def _extract_model_state(self) -> Dict[str, torch.Tensor]:
        """
        Extract model state by directly accessing _local_shard buffers.

        Returns:
            Dictionary mapping FQN to tensor data
        """
        model_state = {}

        for fqn, meta in self._model_metadata.items():
            flat_param = meta['flat_param_ref']
            start = meta['offset']
            end = start + meta['numel']

            # Get the local shard buffer
            # Check for mixed precision: use _mp_shard if available, else _local_shard
            if hasattr(flat_param, '_mp_shard') and flat_param._mp_shard is not None:
                local_shard = flat_param._mp_shard
            elif hasattr(flat_param, '_local_shard'):
                local_shard = flat_param._local_shard
            else:
                # Fallback: flat_param itself might be the data
                local_shard = flat_param.data

            # Extract the slice for this parameter
            # Clone to detach from the internal buffer
            model_state[fqn] = local_shard[start:end].clone()

        return model_state

    def _extract_optimizer_state(
        self, optimizer: torch.optim.Optimizer
    ) -> Dict[str, Any]:
        """
        Extract optimizer state using the same shard offsets.

        For Adam/AdamW, this extracts:
        - exp_avg (first moment)
        - exp_avg_sq (second moment)
        - step counter

        Args:
            optimizer: The optimizer to extract state from

        Returns:
            Optimizer state dict in the format expected by DCP
        """
        optim_state = {"state": {}}

        # Get optimizer state for each parameter
        for param_id, fqn in self._optim_param_to_fqn.items():
            # Find the parameter object by id
            param = None
            for p in optimizer.param_groups[0]['params']:
                if id(p) == param_id:
                    param = p
                    break

            if param is None or param not in optimizer.state:
                continue

            state = optimizer.state[param]

            # Extract state tensors (exp_avg, exp_avg_sq for Adam)
            param_state = {}
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    # Get the corresponding metadata to find the shard offset
                    if fqn in self._model_metadata:
                        meta = self._model_metadata[fqn]
                        start = meta['offset']
                        end = start + meta['numel']

                        # For fused optimizers, state tensors have same shape as param
                        # For non-fused, they might be flat
                        if value.numel() == meta['numel']:
                            param_state[key] = value.clone()
                        else:
                            # State tensor is larger (full flat param), slice it
                            param_state[key] = value[start:end].clone()
                    else:
                        # No metadata, just clone
                        param_state[key] = value.clone()
                else:
                    # Non-tensor state (like step counter)
                    param_state[key] = value

            if param_state:
                optim_state["state"][fqn] = param_state

        # Copy param_groups (minus the actual param references)
        optim_state["param_groups"] = []
        for group in optimizer.param_groups:
            group_copy = {k: v for k, v in group.items() if k != 'params'}
            optim_state["param_groups"].append(group_copy)

        return optim_state

    def _fallback_get_state_dict(
        self, model: FSDP, optimizer: torch.optim.Optimizer
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Fallback to standard get_state_dict() if fast extraction fails.

        Args:
            model: FSDP-wrapped model
            optimizer: Optimizer

        Returns:
            Tuple of (model_state_dict, optimizer_state_dict)
        """
        from torch.distributed.checkpoint.state_dict import get_state_dict

        logger.warning("Using fallback get_state_dict() - performance will be slower")
        return get_state_dict(model, optimizer)


def fast_restore_from_saved_data(
    model: FSDP,
    optimizer: torch.optim.Optimizer,
    saved_model_state: Dict[str, torch.Tensor],
    saved_optim_state: Dict[str, Any],
    extractor: FastLocalStateExtractor,
) -> None:
    """
    Copy saved tensors directly to model parameters (~100ms).

    This function bypasses set_state_dict() overhead by directly writing
    to the FSDP internal `_local_shard` buffers.

    Args:
        model: FSDP-wrapped model (must have same structure as when saved)
        optimizer: Optimizer for the model
        saved_model_state: Model state dict from extract_state_dicts()
        saved_optim_state: Optimizer state dict from extract_state_dicts()
        extractor: FastLocalStateExtractor with cached metadata
    """
    if extractor._use_fallback:
        _fallback_restore(model, optimizer, saved_model_state, saved_optim_state)
        return

    logger.info("Fast restoring model and optimizer state...")

    # Restore model parameters
    for fqn, meta in extractor._model_metadata.items():
        if fqn not in saved_model_state:
            logger.warning(f"FQN {fqn} not found in saved state, skipping")
            continue

        flat_param = meta['flat_param_ref']
        start = meta['offset']
        end = start + meta['numel']

        # Get the local shard buffer
        if hasattr(flat_param, '_mp_shard') and flat_param._mp_shard is not None:
            local_shard = flat_param._mp_shard
        elif hasattr(flat_param, '_local_shard'):
            local_shard = flat_param._local_shard
        else:
            local_shard = flat_param.data

        # Copy saved data to the buffer
        saved_data = saved_model_state[fqn]
        local_shard[start:end].copy_(saved_data)

    logger.info(f"  Restored {len(saved_model_state)} model parameters")

    # Restore optimizer state
    if saved_optim_state and "state" in saved_optim_state:
        _restore_optimizer_state(optimizer, saved_optim_state, extractor)

    logger.info("  Fast restore complete")


def _restore_optimizer_state(
    optimizer: torch.optim.Optimizer,
    saved_optim_state: Dict[str, Any],
    extractor: FastLocalStateExtractor,
) -> None:
    """
    Restore optimizer state by directly copying to state tensors.

    Args:
        optimizer: Optimizer to restore
        saved_optim_state: Saved optimizer state dict
        extractor: FastLocalStateExtractor with metadata
    """
    saved_state = saved_optim_state.get("state", {})

    for param_id, fqn in extractor._optim_param_to_fqn.items():
        if fqn not in saved_state:
            continue

        # Find the parameter object
        param = None
        for p in optimizer.param_groups[0]['params']:
            if id(p) == param_id:
                param = p
                break

        if param is None:
            continue

        # Ensure optimizer state exists for this param
        if param not in optimizer.state:
            optimizer.state[param] = {}

        saved_param_state = saved_state[fqn]

        for key, value in saved_param_state.items():
            if isinstance(value, torch.Tensor):
                if key in optimizer.state[param]:
                    # Copy to existing tensor
                    optimizer.state[param][key].copy_(value)
                else:
                    # Create new tensor
                    optimizer.state[param][key] = value.clone()
            else:
                # Non-tensor state
                optimizer.state[param][key] = value

    logger.info(f"  Restored optimizer state for {len(saved_state)} parameters")


def _fallback_restore(
    model: FSDP,
    optimizer: torch.optim.Optimizer,
    saved_model_state: Dict[str, Any],
    saved_optim_state: Dict[str, Any],
) -> None:
    """
    Fallback restore using standard set_state_dict().

    Args:
        model: FSDP-wrapped model
        optimizer: Optimizer
        saved_model_state: Model state dict
        saved_optim_state: Optimizer state dict
    """
    from torch.distributed.checkpoint.state_dict import set_state_dict, StateDictOptions

    logger.warning("Using fallback set_state_dict() - performance will be slower")

    set_state_dict(
        model=model,
        optimizers=optimizer,
        model_state_dict=saved_model_state,
        optim_state_dict=saved_optim_state,
        options=StateDictOptions(strict=False),
    )


def build_sharded_tensor_templates(
    model: FSDP,
    optimizer: torch.optim.Optimizer,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Build ShardedTensor templates WITHOUT collective operations.

    This function creates template structures that dcp.load() expects, without
    the NCCL allgather operations in get_state_dict(). It uses the same FSDP
    internal APIs as FastLocalStateExtractor to access metadata directly.

    This is used by Worker E during migration to avoid the collective
    get_state_dict() call, which would require staying workers to participate.
    Instead, Worker E can build templates independently and load checkpoint data.

    Args:
        model: FSDP-wrapped model
        optimizer: Optimizer for the model

    Returns:
        Tuple of (model_state_dict, optim_state_dict) with ShardedTensor templates
    """
    from torch.distributed._shard.sharded_tensor import ShardedTensor, ShardedTensorMetadata, TensorProperties, Shard
    from torch.distributed._shard.sharding_spec import ChunkShardingSpec
    from torch.distributed._shard.metadata import ShardMetadata
    from torch.distributed.fsdp._common_utils import _get_module_fsdp_state
    import torch.distributed as dist

    logger.info("Building ShardedTensor templates (non-collective)...")

    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    model_state: Dict[str, Any] = {}
    optim_state: Dict[str, Any] = {"state": {}}

    processed_flat_params = set()

    # Build map from FSDP module id -> clean module path (without _fsdp_wrapped_module)
    fsdp_module_to_path = {}
    for name, module in model.named_modules():
        # Check if this module is an FSDP instance
        if isinstance(module, FSDP):
            # Clean the name: remove '_fsdp_wrapped_module.' prefix/suffix
            clean_name = name.replace('_fsdp_wrapped_module.', '').replace('._fsdp_wrapped_module', '')
            # Also handle case where entire name is just '_fsdp_wrapped_module'
            if clean_name == '_fsdp_wrapped_module':
                clean_name = ''
            fsdp_module_to_path[id(module)] = clean_name

    # Iterate through all FSDP modules to build templates
    for fsdp_module in FSDP.fsdp_modules(model):
        state = _get_module_fsdp_state(fsdp_module)
        if state is None:
            continue

        # Get the module's path prefix
        module_prefix = fsdp_module_to_path.get(id(fsdp_module), '')

        handles = []
        if hasattr(state, '_handle') and state._handle is not None:
            handles = [state._handle]
        elif hasattr(state, '_handles') and state._handles:
            handles = state._handles

        for handle in handles:
            if not hasattr(handle, 'flat_param'):
                continue

            flat_param = handle.flat_param
            flat_param_id = id(flat_param)

            if flat_param_id in processed_flat_params:
                continue
            processed_flat_params.add(flat_param_id)

            if not hasattr(flat_param, '_fqns') or not hasattr(flat_param, '_shard_param_infos'):
                continue

            for i, fqn in enumerate(flat_param._fqns):
                # Construct full FQN by prepending module path
                if module_prefix:
                    full_fqn = f"{module_prefix}.{fqn}"
                else:
                    full_fqn = fqn

                if i == 0:  # Just first one per flat_param to debug FQN paths
                    logger.debug(f"    flat_param._fqns[0]: {fqn} -> full_fqn: {full_fqn}")
                shard_info = flat_param._shard_param_infos[i]
                # Note: We need templates for ALL parameters, not just those in our shard.
                # DCP needs the full template structure to create its load plan.
                # For parameters not in our local shard, we create ShardedTensor with empty local_shards.

                # Get full tensor shape and dtype
                full_shape = flat_param._shapes[i] if hasattr(flat_param, '_shapes') else None
                if full_shape is None:
                    continue

                dtype = flat_param.dtype
                # full_shape is already N-D, e.g., torch.Size([32064, 4096])

                # Build ShardedTensor metadata for this parameter
                # For DCP format, shard along dimension 0 (standard for weight matrices)
                dim0_size = full_shape[0]
                shards_metadata = []
                base_shard_size = dim0_size // world_size
                remainder = dim0_size % world_size
                offset = 0

                for r in range(world_size):
                    # Standard sharding: first `remainder` ranks get +1
                    shard_size = base_shard_size + (1 if r < remainder else 0)

                    # N-D offsets and sizes: only first dim is sharded
                    # e.g., for shape (32064, 4096): offsets=[offset, 0], sizes=[shard_size, 4096]
                    shard_offsets = [offset] + [0] * (len(full_shape) - 1)
                    shard_sizes = [shard_size] + list(full_shape[1:])

                    shard_metadata = ShardMetadata(
                        shard_offsets=shard_offsets,
                        shard_sizes=shard_sizes,
                        placement=f"rank:{r}/cuda:{r % torch.cuda.device_count()}"
                    )
                    shards_metadata.append(shard_metadata)
                    offset += shard_size

                # Create tensor properties
                tensor_properties = TensorProperties(
                    dtype=dtype,
                    layout=torch.strided,
                    requires_grad=False,
                    memory_format=torch.contiguous_format,
                    pin_memory=False,
                )

                # Create ShardedTensor metadata with ORIGINAL N-D shape
                sharded_tensor_metadata = ShardedTensorMetadata(
                    shards_metadata=shards_metadata,
                    size=full_shape,  # Original N-D shape, not 1D
                    tensor_properties=tensor_properties,
                )

                # Create local shard with N-D shape
                local_shard_metadata = shards_metadata[rank]
                local_tensor = torch.zeros(
                    local_shard_metadata.shard_sizes,  # N-D shape, e.g., [8016, 4096]
                    dtype=dtype,
                    device=flat_param.device,
                )
                local_shard = Shard(tensor=local_tensor, metadata=local_shard_metadata)

                sharded_tensor = ShardedTensor._init_from_local_shards_and_global_metadata(
                    local_shards=[local_shard],
                    sharded_tensor_metadata=sharded_tensor_metadata,
                    process_group=dist.distributed_c10d._get_default_group() if dist.is_initialized() else None,
                    init_rrefs=False,
                )

                model_state[full_fqn] = sharded_tensor

    # Debug: show model template keys (first 10)
    logger.info(f"  Model template keys (first 10): {list(model_state.keys())[:10]}")

    # Build optimizer state templates
    # Map parameter names to their metadata
    param_to_fqn = {}
    for name, param in model.named_parameters():
        # Clean the name to match checkpoint format (remove _fsdp_wrapped_module)
        clean_name = name.replace('_fsdp_wrapped_module.', '')
        param_to_fqn[id(param)] = clean_name

    # Debug: show named_parameters FQNs (first 10)
    logger.info(f"  named_parameters FQNs (first 10): {list(param_to_fqn.values())[:10]}")

    # For each parameter in the optimizer, create template state
    # We need templates for ALL parameters, not just those with local shards
    for param_group in optimizer.param_groups:
        for param in param_group['params']:
            param_id = id(param)
            if param_id not in param_to_fqn:
                continue

            fqn = param_to_fqn[param_id]
            if fqn not in model_state:
                continue

            # Create optimizer state template (matches model state shape)
            # For Adam/AdamW: exp_avg, exp_avg_sq, step
            # Always use ShardedTensor with empty local shards - DCP will populate during load
            param_state = {}

            # Get the ShardedTensor metadata from model state
            model_sharded = model_state[fqn]
            sharded_metadata = model_sharded.metadata()

            for state_name in ['exp_avg', 'exp_avg_sq']:
                # Create local shard matching metadata size
                local_shard_md = sharded_metadata.shards_metadata[rank]
                local_tensor = torch.zeros(
                    local_shard_md.shard_sizes,
                    dtype=sharded_metadata.tensor_properties.dtype,
                    device='cuda',
                )
                local_shard = Shard(tensor=local_tensor, metadata=local_shard_md)

                state_sharded = ShardedTensor._init_from_local_shards_and_global_metadata(
                    local_shards=[local_shard],
                    sharded_tensor_metadata=sharded_metadata,
                    process_group=dist.distributed_c10d._get_default_group() if dist.is_initialized() else None,
                    init_rrefs=False,
                )
                param_state[state_name] = state_sharded

            # step is a scalar, not sharded
            param_state['step'] = torch.tensor(0, dtype=torch.float32)

            optim_state['state'][fqn] = param_state

    # Copy param_groups structure (without params list)
    optim_state['param_groups'] = []
    for group in optimizer.param_groups:
        group_copy = {k: v for k, v in group.items() if k != 'params'}
        optim_state['param_groups'].append(group_copy)

    logger.info(f"  Built templates for {len(model_state)} model parameters, "
                f"{len(optim_state['state'])} optimizer states")

    return model_state, optim_state


def apply_checkpoint_to_fsdp(
    model: FSDP,
    optimizer: torch.optim.Optimizer,
    model_state: Dict[str, Any],
    optim_state: Dict[str, Any],
) -> None:
    """
    Apply DCP-loaded checkpoint to FSDP model without collective operations.

    After dcp.load(), checkpoint contains ShardedTensors. This extracts the
    local shard data and copies directly to FSDP's internal buffers.

    This is used by Worker E during migration to avoid the collective
    operations in fsdp_model.load_state_dict() which would cause a deadlock
    (since staying workers A-D use fast_restore_from_saved_data() instead).

    Args:
        model: FSDP-wrapped model
        optimizer: Optimizer for the model
        model_state: Model state dict from dcp.load() (contains ShardedTensors)
        optim_state: Optimizer state dict from dcp.load() (contains ShardedTensors)
    """
    from torch.distributed._shard.sharded_tensor import ShardedTensor
    from torch.distributed.fsdp._common_utils import _get_module_fsdp_state

    logger.info("Applying checkpoint to FSDP (direct copy, no collectives)...")

    # Build FQN -> (flat_param, offset, numel) mapping
    fqn_to_shard_info: Dict[str, Dict[str, Any]] = {}
    processed_flat_params = set()

    for fsdp_module in FSDP.fsdp_modules(model):
        state = _get_module_fsdp_state(fsdp_module)
        if state is None:
            continue

        handles = []
        if hasattr(state, '_handle') and state._handle is not None:
            handles = [state._handle]
        elif hasattr(state, '_handles') and state._handles:
            handles = state._handles

        for handle in handles:
            if not hasattr(handle, 'flat_param'):
                continue

            flat_param = handle.flat_param
            flat_param_id = id(flat_param)

            if flat_param_id in processed_flat_params:
                continue
            processed_flat_params.add(flat_param_id)

            if not hasattr(flat_param, '_fqns') or not hasattr(flat_param, '_shard_param_infos'):
                continue

            for i, fqn in enumerate(flat_param._fqns):
                shard_info = flat_param._shard_param_infos[i]
                if not shard_info.in_shard:
                    continue

                fqn_to_shard_info[fqn] = {
                    'flat_param': flat_param,
                    'offset': shard_info.offset_in_shard,
                    'numel': shard_info.numel_in_shard,
                }

    # Copy model state
    model_params_restored = 0
    for fqn, value in model_state.items():
        # Extract local tensor from ShardedTensor if needed
        if isinstance(value, ShardedTensor):
            local_shards = value.local_shards()
            if local_shards:
                local_tensor = local_shards[0].tensor
            else:
                logger.warning(f"ShardedTensor {fqn} has no local shards, skipping")
                continue
        else:
            local_tensor = value

        if fqn not in fqn_to_shard_info:
            # Try without leading prefix (DCP may add "model." prefix)
            alt_fqn = fqn.replace("model.", "", 1) if fqn.startswith("model.") else f"model.{fqn}"
            if alt_fqn in fqn_to_shard_info:
                fqn = alt_fqn
            else:
                continue

        info = fqn_to_shard_info[fqn]
        flat_param = info['flat_param']
        start = info['offset']
        end = start + info['numel']

        # Get destination buffer
        if hasattr(flat_param, '_mp_shard') and flat_param._mp_shard is not None:
            dest_buffer = flat_param._mp_shard
        elif hasattr(flat_param, '_local_shard'):
            dest_buffer = flat_param._local_shard
        else:
            dest_buffer = flat_param.data

        # Handle shape mismatch: local_tensor might be shaped, dest is flat
        src_flat = local_tensor.flatten()
        if src_flat.numel() != info['numel']:
            logger.warning(
                f"Size mismatch for {fqn}: src={src_flat.numel()}, dst={info['numel']}, skipping"
            )
            continue

        dest_buffer[start:end].copy_(src_flat)
        model_params_restored += 1

    logger.info(f"  Restored {model_params_restored} model parameters")

    # Copy optimizer state
    # Build param -> FQN mapping for optimizer
    param_to_fqn = {}
    for name, param in model.named_parameters():
        param_to_fqn[id(param)] = name

    optim_params_restored = 0
    if optim_state and "state" in optim_state:
        saved_state = optim_state["state"]

        for fqn, param_state in saved_state.items():
            # Find the corresponding parameter
            target_param = None
            for name, param in model.named_parameters():
                if name == fqn:
                    target_param = param
                    break

            if target_param is None:
                continue

            # Ensure optimizer state exists
            if target_param not in optimizer.state:
                optimizer.state[target_param] = {}

            for key, value in param_state.items():
                if isinstance(value, ShardedTensor):
                    local_shards = value.local_shards()
                    if local_shards:
                        local_tensor = local_shards[0].tensor
                    else:
                        continue
                elif isinstance(value, torch.Tensor):
                    local_tensor = value
                else:
                    # Non-tensor state (step counter, etc.)
                    optimizer.state[target_param][key] = value
                    continue

                if key in optimizer.state[target_param]:
                    optimizer.state[target_param][key].copy_(local_tensor.flatten())
                else:
                    optimizer.state[target_param][key] = local_tensor.flatten().clone()

            optim_params_restored += 1

    logger.info(f"  Restored optimizer state for {optim_params_restored} parameters")
    logger.info("  Checkpoint applied (direct copy, no collectives)")
