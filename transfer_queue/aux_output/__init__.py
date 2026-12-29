# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2026 The TransferQueue Team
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

"""Auxiliary object-store integration for TransferQueue KV operations."""

from .checkpoint import load_aux_checkpoint, save_aux_checkpoint
from .client_ops import (
    AuxClientState,
    expand_clear_fields,
    get_with_aux,
    map_exists_fields,
    normalize_kv_meta,
    put_with_aux,
    strip_virtual_fields,
)
from .ref import AUX_HIDDEN_SLOT, AUX_SLOT, AUX_SLOTS, AUX_TEACHER_HIDDEN_SLOT, AUX_TEACHER_SLOT, AuxRef

__all__ = [
    "AUX_HIDDEN_SLOT",
    "AUX_SLOT",
    "AUX_SLOTS",
    "AUX_TEACHER_HIDDEN_SLOT",
    "AUX_TEACHER_SLOT",
    "AuxClientState",
    "AuxRef",
    "expand_clear_fields",
    "get_with_aux",
    "load_aux_checkpoint",
    "map_exists_fields",
    "normalize_kv_meta",
    "put_with_aux",
    "save_aux_checkpoint",
    "strip_virtual_fields",
]
