# Memory Bandwidth Benchmark

A Windows utility for measuring memory bandwidth performance for both CPU and GPU.

## Features

- Measures CPU memory bandwidth (read, write, copy)
- Measures GPU memory bandwidth (if CUDA available)
- Supports Windows platform
- Colorful terminal output

## Requirements

```bash
pip install numpy psutil gputil pywin32 pynvml colorama
```

### Optional (for CUDA GPU support)

```bash
pip install cupy-cuda12x
```

Replace `cupy-cuda12x` with your CUDA version (e.g., `cupy-cuda11x`).

## Usage

```bash
python ./MemoryBandwidth-win.py
```

Or run with just the filename:

```bash
python MemoryBandwidth-win.py
```

## License

MIT
