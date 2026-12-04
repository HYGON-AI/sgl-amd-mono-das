# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from functools import cache

import torch


@cache
def is_gfx938(device):
    return (
        device.type == "cuda"
        and torch.version.hip is not None
        and torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]
        == "gfx938"
    )
