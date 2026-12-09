# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Live Migration Experiment

Demonstrates live worker migration using RDMA checkpoint transfer.
A worker can be migrated out while training continues with a replacement.
"""
