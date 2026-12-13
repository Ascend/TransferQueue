# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 The TransferQueue Team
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

from .base import BaseSampler
from .grpo_group_n_sampler import GRPOGroupNSampler
from .rank_aware_sampler import RankAwareSampler
from .seqlen_balanced_sampler import SeqlenBalancedSampler
from .sequential_sampler import SequentialSampler

_BUILTIN_SAMPLERS: dict[str, type[BaseSampler]] = {
    "SequentialSampler": SequentialSampler,
    "GRPOGroupNSampler": GRPOGroupNSampler,
    "RankAwareSampler": RankAwareSampler,
    "SeqlenBalancedSampler": SeqlenBalancedSampler,
}


def resolve_sampler(sampler: BaseSampler | type[BaseSampler] | str | None = None) -> BaseSampler:
    """Resolve a sampler instance, subclass, built-in name, or ``None`` into a ``BaseSampler`` instance.

    Args:
        sampler: A ``BaseSampler`` instance, ``BaseSampler`` subclass, built-in sampler class name,
            or ``None`` (which defaults to ``SequentialSampler()``).

    Returns:
        An initialized ``BaseSampler`` instance.

    Raises:
        ValueError: If ``sampler`` is a string that does not match a built-in ``BaseSampler`` subclass.
        TypeError: If ``sampler`` is not ``None``, a ``str``, a ``BaseSampler`` instance, or subclass.
    """
    if sampler is None:
        return SequentialSampler()
    if isinstance(sampler, BaseSampler):
        return sampler
    if isinstance(sampler, type) and issubclass(sampler, BaseSampler):
        return sampler()
    if isinstance(sampler, str):
        cls = _BUILTIN_SAMPLERS.get(sampler)
        if cls is None:
            raise ValueError(f"Could not find sampler {sampler}")
        return cls()
    raise TypeError(
        f"sampler {getattr(sampler, '__name__', repr(sampler))} must be an instance or subclass of BaseSampler"
    )


__all__ = [
    "BaseSampler",
    "SequentialSampler",
    "GRPOGroupNSampler",
    "RankAwareSampler",
    "SeqlenBalancedSampler",
    "resolve_sampler",
]
