# ML Backend Support

This codebase supports both **MLX** (macOS Apple Silicon) and **PyTorch** (Linux/CUDA) backends through an abstraction layer.

## Installation

### For macOS (Apple Silicon)
```bash
pip install mlx numpy pandas geopandas matplotlib safetensors pyarrow
```

### For Linux/Windows
```bash
pip install torch numpy pandas geopandas matplotlib safetensors pyarrow
```

## Backend Selection

The backend is automatically selected based on your platform:
- **macOS (Darwin)**: MLX backend (default)
- **Linux/Windows**: PyTorch backend (default)

### Manual Override

Set the `ML_BACKEND` environment variable to force a specific backend:

```bash
# Use MLX backend
export ML_BACKEND=mlx

# Use PyTorch backend
export ML_BACKEND=pytorch
```

## Implementation Details

The `ml_backend.py` module provides a unified API that works with both MLX and PyTorch:

- Automatically imports the appropriate library
- Provides common operations (`array`, `softplus`, `sigmoid`, etc.)
- Handles model weight loading from safetensors files
- Manages parameter registration (buffers vs parameters)

All model files import from `ml_backend` instead of directly from MLX or PyTorch, making the code portable across platforms.

## Example

```python
from support import ml_backend as ml

# This works with both backends
x = ml.array([1.0, 2.0, 3.0], dtype=ml.float32)
y = ml.softplus(x)
```

The backend being used is printed when the module is imported:
```
Using ML backend: pytorch
```
or
```
Using ML backend: mlx
```
