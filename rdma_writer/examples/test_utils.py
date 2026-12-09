"""Utilities for checkpoint testing and verification."""

import hashlib
import json
import torch
from pathlib import Path


def compute_tensor_checksum(tensor: torch.Tensor) -> str:
    """Compute SHA256 checksum of tensor data."""
    # Move to CPU and convert to bytes
    data = tensor.detach().cpu().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def compute_state_dict_checksums(state_dict: dict) -> dict:
    """Compute checksums for all tensors in state dict.

    Returns:
        dict: {tensor_fqn: {checksum, shape, dtype}, ...}
    """
    checksums = {}

    def process_dict(d, prefix=""):
        for key, value in d.items():
            fqn = f"{prefix}.{key}" if prefix else key

            if isinstance(value, torch.Tensor):
                checksums[fqn] = {
                    "checksum": compute_tensor_checksum(value),
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                }
            elif isinstance(value, dict):
                process_dict(value, prefix=fqn)

    process_dict(state_dict)
    return checksums


def save_verification_file(checksums: dict, checkpoint_id: str, filepath: str = "checkpoint_verification.json"):
    """Save verification data to file for comparison."""
    data = {
        "checkpoint_id": checkpoint_id,
        "checksums": checksums,
    }
    Path(filepath).write_text(json.dumps(data, indent=2))


def load_verification_file(filepath: str = "checkpoint_verification.json") -> dict:
    """Load verification data from file."""
    return json.loads(Path(filepath).read_text())


def verify_state_dict(state_dict: dict, expected_checksums: dict) -> tuple[bool, list[str]]:
    """Verify state dict matches expected checksums.

    Returns:
        tuple: (all_match, list_of_mismatches)
    """
    actual_checksums = compute_state_dict_checksums(state_dict)
    mismatches = []

    # Check all expected keys exist
    for key in expected_checksums:
        if key not in actual_checksums:
            mismatches.append(f"Missing tensor: {key}")
            continue

        expected = expected_checksums[key]
        actual = actual_checksums[key]

        if expected["checksum"] != actual["checksum"]:
            mismatches.append(
                f"Checksum mismatch: {key}\n"
                f"  Expected: {expected['checksum'][:16]}...\n"
                f"  Actual:   {actual['checksum'][:16]}..."
            )

        if expected["shape"] != actual["shape"]:
            mismatches.append(
                f"Shape mismatch: {key}\n"
                f"  Expected: {expected['shape']}\n"
                f"  Actual:   {actual['shape']}"
            )

    # Check for unexpected keys
    for key in actual_checksums:
        if key not in expected_checksums:
            mismatches.append(f"Unexpected tensor: {key}")

    return len(mismatches) == 0, mismatches
