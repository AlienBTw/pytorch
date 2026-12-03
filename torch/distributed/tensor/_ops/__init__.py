# Copyright (c) Meta Platforms, Inc. and affiliates
from torch.distributed.tensor._api import DTensor

from ._conv_ops import *  # noqa: F403
from ._embedding_ops import *  # noqa: F403
from ._math_ops import *  # noqa: F403
from ._matrix_ops import *  # noqa: F403
from ._pointwise_ops import *  # noqa: F403
from ._random_ops import *  # noqa: F403
from ._tensor_ops import *  # noqa: F403
from ._view_ops import *  # noqa: F403
from .autogen import auto_register_op_variants


auto_register_op_variants()

# DTensor's own strategies are all registered now. Recording them lets the
# propagator apply special cases written for them (squeeze_copy's rewrite and
# _op_to_selected_strategy_check) only while a user has not registered another
# rule for the op (see _uses_built_in_rule).
DTensor._op_dispatcher.sharding_propagator._record_built_in_rules()
