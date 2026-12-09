"""Utility functions for RDMA checkpoint."""

from __future__ import annotations

import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def check_rdma_available() -> bool:
    """
    Check if RDMA devices are available on this system.

    Returns:
        True if RDMA devices are found, False otherwise
    """
    try:
        from pyverbs.device import Context
        import pyverbs.device as d

        # Try to get list of devices
        devices = d.get_device_list()
        return len(devices) > 0
    except Exception as e:
        logger.debug(f"RDMA check failed: {e}")
        return False


def get_rdma_devices() -> list[str]:
    """
    Get list of available RDMA device names.

    Returns:
        List of device names (e.g., ['mlx5_0', 'mlx5_1'])
    """
    try:
        import pyverbs.device as d

        devices = d.get_device_list()
        return [dev.name.decode() if isinstance(dev.name, bytes) else dev.name
                for dev in devices]
    except Exception as e:
        logger.warning(f"Failed to enumerate RDMA devices: {e}")
        return []


def get_rdma_device_info(device_name: str | None = None) -> dict:
    """
    Get information about an RDMA device.

    Args:
        device_name: Device name (e.g., 'mlx5_0'). If None, uses first available.

    Returns:
        Dictionary with device info or error
    """
    try:
        from pyverbs.device import Context
        import pyverbs.device as d

        if device_name is None:
            devices = get_rdma_devices()
            if not devices:
                return {"error": "No RDMA devices found"}
            device_name = devices[0]

        ctx = Context(name=device_name)
        attr = ctx.query_device()

        return {
            "name": device_name,
            "vendor_id": attr.vendor_id,
            "max_qp": attr.max_qp,
            "max_cq": attr.max_cq,
            "max_mr": attr.max_mr,
            "max_qp_wr": attr.max_qp_wr,
            "max_cqe": attr.max_cqe,
        }
    except Exception as e:
        return {"error": str(e)}


def get_device_ip_address(device_name: str) -> str | None:
    """Get IP address of network interface bound to RDMA device.

    Maps: mlx5_0 → eno1 → 192.0.2.100
    Uses /sys/class/infiniband/{device}/device/net/ to find interface.

    Args:
        device_name: RDMA device name (e.g., 'mlx5_0')

    Returns:
        IP address string or None if not found
    """
    import socket
    import fcntl
    import struct

    # Find network interface for this RDMA device
    net_path = f"/sys/class/infiniband/{device_name}/device/net"
    if not os.path.exists(net_path):
        logger.debug(f"No network interface path found for device {device_name}")
        return None

    interfaces = os.listdir(net_path)
    if not interfaces:
        logger.debug(f"No interfaces found in {net_path}")
        return None

    iface = interfaces[0]  # Usually one interface per RDMA device

    # Get IP of this interface
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        ip = socket.inet_ntoa(fcntl.ioctl(
            sock.fileno(),
            0x8915,  # SIOCGIFADDR
            struct.pack('256s', iface.encode()[:15])
        )[20:24])
        logger.debug(f"Device {device_name} -> interface {iface} -> IP {ip}")
        return ip
    except OSError as e:
        logger.debug(f"Failed to get IP for interface {iface}: {e}")
        return None


def estimate_checkpoint_time(
    size_bytes: int,
    bandwidth_gbps: float = 100.0,  # e.g., 100 Gbps for ConnectX-6
) -> float:
    """
    Estimate checkpoint time based on network bandwidth.

    Args:
        size_bytes: Checkpoint size in bytes
        bandwidth_gbps: Network bandwidth in Gbps

    Returns:
        Estimated time in seconds
    """
    bandwidth_bytes = bandwidth_gbps * 1e9 / 8
    return size_bytes / bandwidth_bytes
