"""
Machine Learning Backend Abstraction Layer

Supports both MLX (macOS Apple Silicon) and PyTorch (Linux/CUDA) backends.
Set environment variable ML_BACKEND to either 'mlx' or 'pytorch'.
Default: 'mlx' on Darwin (macOS), 'pytorch' otherwise.
"""

from __future__ import annotations
import os
import sys
from contextlib import nullcontext

# Determine backend from environment or platform
_backend = os.environ.get(
    "ML_BACKEND", "mlx" if sys.platform == "darwin" else "pytorch"
).lower()

if _backend == "mlx":
    try:
        import mlx.core as mx
        import mlx.nn as nn

        # MLX backend
        BACKEND = "mlx"
        array = mx.array
        Module = nn.Module
        Linear = nn.Linear

        def softplus(x):
            return nn.softplus(x)

        def sigmoid(x):
            return mx.sigmoid(x)

        def squeeze(x, axis=-1):
            return mx.squeeze(x, axis=axis)

        def sum(x, axis=-1):
            return mx.sum(x, axis=axis)

        def clip(x, min=None, max=None):
            return mx.clip(x, min, max)

        def maximum(x, y):
            return mx.maximum(x, y)

        def exp(x):
            return mx.exp(x)

        def take(x, indices, axis=0):
            """Take elements from array along axis"""
            return mx.take(x, indices, axis=axis)

        def max(x, axis=None):
            """Max along axis"""
            return mx.max(x, axis=axis)

        def eval(*args):
            return mx.eval(*args)

        def inference_mode():
            return nullcontext()

        def zeros(shape, dtype=None):
            return mx.zeros(shape, dtype=dtype or mx.float32)

        def load_weights(model, path, strict=True):
            """Load model weights from safetensors file"""
            model.load_weights(str(path), strict=strict)

        def as_numpy(x, dtype=None):
            """Convert array to numpy"""
            import numpy as np

            arr = np.asarray(x)
            return arr.astype(dtype) if dtype is not None else arr

        float32 = mx.float32
        int8 = mx.int8
        int32 = mx.int32

    except ImportError:
        raise ImportError(
            "MLX backend requested but mlx not installed. "
            "Install with: pip install mlx\n"
            "Or set ML_BACKEND=pytorch to use PyTorch instead."
        )

elif _backend == "pytorch":
    try:
        import torch
        import torch.nn as nn_torch
        from safetensors.torch import load_file

        # PyTorch backend
        BACKEND = "pytorch"

        class Module(nn_torch.Module):
            """PyTorch Module with MLX-compatible methods"""

            def freeze(self, recurse=False, keys=None, strict=False):
                """MLX compatibility: freeze parameters"""
                if keys:
                    for key in keys:
                        if hasattr(self, key):
                            getattr(self, key).requires_grad = False
                else:
                    for param in self.parameters(recurse=recurse):
                        param.requires_grad = False

        Linear = nn_torch.Linear

        def array(data, dtype=None):
            """Create tensor from data"""
            if isinstance(data, torch.Tensor):
                return data.to(dtype) if dtype else data
            return torch.tensor(data, dtype=dtype or torch.float32)

        def softplus(x):
            return torch.nn.functional.softplus(x)

        def sigmoid(x):
            return torch.sigmoid(x)

        def squeeze(x, axis=-1):
            return torch.squeeze(x, dim=axis)

        def sum(x, axis=-1):
            return torch.sum(x, dim=axis)

        def clip(x, min=None, max=None):
            return torch.clamp(x, min=min, max=max)

        def maximum(x, y):
            if isinstance(y, (int, float)):
                y = torch.tensor(y, dtype=x.dtype, device=x.device)
            return torch.maximum(x, y)

        def exp(x):
            return torch.exp(x)

        def take(x, indices, axis=0):
            """Take elements from array along axis"""
            import numpy as np
            if not isinstance(indices, torch.Tensor):
                indices = torch.from_numpy(np.asarray(indices, dtype=np.int64))
            return torch.index_select(x, axis, indices.long())

        def max(x, axis=None):
            """Max along axis"""
            if axis is None:
                return torch.max(x)
            return torch.max(x, dim=axis).values

        def eval(*args):
            for value in args:
                if isinstance(value, nn_torch.Module):
                    value.eval()
            return args[0] if len(args) == 1 else args

        def inference_mode():
            return torch.inference_mode()

        def zeros(shape, dtype=None):
            if isinstance(shape, int):
                shape = (shape,)
            return torch.zeros(shape, dtype=dtype or torch.float32)

        def load_weights(model, path, strict=True):
            """Load model weights from safetensors file"""
            state_dict = load_file(str(path))
            incompatible = model.load_state_dict(state_dict, strict=strict)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise RuntimeError(
                    'Checkpoint mismatch: '
                    f'missing={incompatible.missing_keys}, '
                    f'unexpected={incompatible.unexpected_keys}'
                )

        def as_numpy(x, dtype=None):
            """Convert tensor to numpy"""
            import numpy as np

            if isinstance(x, torch.Tensor):
                arr = x.detach().cpu().numpy()
            else:
                arr = np.asarray(x)
            return arr.astype(dtype) if dtype is not None else arr

        float32 = torch.float32
        int8 = torch.int8
        int32 = torch.int32

    except ImportError:
        raise ImportError(
            "PyTorch backend requested but torch not installed. "
            "Install with: pip install torch safetensors\n"
            "Or set ML_BACKEND=mlx to use MLX instead (macOS only)."
        )

else:
    raise ValueError(f"Invalid ML_BACKEND='{_backend}'. Must be 'mlx' or 'pytorch'.")


def register_buffer(module, name, tensor):
    """
    Register a buffer (non-trainable parameter) in a backend-agnostic way.

    For MLX: assigns directly as attribute
    For PyTorch: uses register_buffer
    """
    if BACKEND == "mlx":
        setattr(module, name, tensor)
    else:  # pytorch
        if isinstance(tensor, torch.Tensor):
            module.register_buffer(name, tensor)
        else:
            module.register_buffer(name, array(tensor))


def register_parameter(module, name, tensor, requires_grad=True):
    """
    Register a parameter in a backend-agnostic way.

    For MLX: assigns directly as attribute
    For PyTorch: uses register_parameter with nn.Parameter
    """
    if BACKEND == "mlx":
        setattr(module, name, tensor)
    else:  # pytorch
        if isinstance(tensor, torch.Tensor):
            module.register_parameter(
                name, nn_torch.Parameter(tensor, requires_grad=requires_grad)
            )
        else:
            module.register_parameter(
                name, nn_torch.Parameter(array(tensor), requires_grad=requires_grad)
            )


def init_linear_weights_zero(linear_layer):
    """
    Initialize linear layer weights and bias to zeros in a backend-agnostic way.
    """
    if BACKEND == "mlx":
        linear_layer.weight = zeros(linear_layer.weight.shape, dtype=float32)
        linear_layer.bias = zeros(linear_layer.bias.shape, dtype=float32)
    else:  # pytorch
        with torch.no_grad():
            nn_torch.init.zeros_(linear_layer.weight)
            if linear_layer.bias is not None:
                nn_torch.init.zeros_(linear_layer.bias)


def from_numpy(arr):
    """
    Create array/tensor from numpy array in a backend-agnostic way.
    """
    if BACKEND == "mlx":
        return mx.array(arr)
    else:  # pytorch
        return torch.from_numpy(arr)


def stack(arrays, axis=0):
    """
    Stack arrays/tensors in a backend-agnostic way.
    """
    if BACKEND == "mlx":
        return mx.stack(arrays, axis=axis)
    else:  # pytorch
        return torch.stack(arrays, dim=axis)


def index_select(input, dim, index):
    """
    Select elements from input along dimension in a backend-agnostic way.
    """
    if BACKEND == "mlx":
        return mx.take(input, index, axis=dim)
    else:  # pytorch
        if not isinstance(index, torch.Tensor):
            import numpy as np
            index = torch.from_numpy(np.asarray(index, dtype=np.int64))
        return torch.index_select(input, dim, index.long())


def where(condition, x, y):
    """
    Select elements from x or y based on condition in a backend-agnostic way.
    """
    if BACKEND == "mlx":
        return mx.where(condition, x, y)
    else:  # pytorch
        return torch.where(condition, x, y)


def cumsum(x, axis=None):
    """
    Cumulative sum in a backend-agnostic way.
    """
    if BACKEND == "mlx":
        return mx.cumsum(x, axis=axis)
    else:  # pytorch
        return torch.cumsum(x, dim=axis)


def pad(x, pad_width, mode="constant", constant_values=0):
    """
    Pad array/tensor in a backend-agnostic way.
    """
    if BACKEND == "mlx":
        return mx.pad(x, pad_width, constant_values=constant_values)
    else:  # pytorch
        # PyTorch pad uses (left, right, top, bottom) format
        # Convert from numpy-style pad_width
        if isinstance(pad_width, (list, tuple)) and len(pad_width) == 2:
            # Assuming 2D with format ((dim0_before, dim0_after), (dim1_before, dim1_after))
            pad_pytorch = (pad_width[1][0], pad_width[1][1])  # For last dimension
            return torch.nn.functional.pad(
                x, pad_pytorch, mode="constant", value=constant_values
            )
        return torch.nn.functional.pad(
            x, pad_width, mode="constant", value=constant_values
        )


def to_dtype(x, dtype):
    """
    Convert array/tensor to a specific dtype in a backend-agnostic way.
    """
    if BACKEND == "mlx":
        return x.astype(dtype)
    else:  # pytorch
        return x.to(dtype)


def tensor(data, dtype=None):
    """
    Create a scalar tensor/array in a backend-agnostic way.
    """
    if BACKEND == "mlx":
        return mx.array(data, dtype=dtype or mx.float32)
    else:  # pytorch
        return torch.tensor(data, dtype=dtype or torch.float32)


def max(x, axis=None, keepdims=False):
    """
    Max reduction in a backend-agnostic way.
    Returns a single value or array depending on axis.
    For PyTorch, returns just the values (not the indices).
    """
    if BACKEND == "mlx":
        return mx.max(x, axis=axis, keepdims=keepdims)
    else:  # pytorch
        if axis is None:
            return torch.max(x)
        result = torch.max(x, dim=axis)
        # torch.max returns (values, indices) when dim is specified
        return result[0] if isinstance(result, tuple) else result


print(f"Using ML backend: {BACKEND}")
