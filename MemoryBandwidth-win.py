"""
Memory Bandwidth Benchmark - CPU & GPU (Windows)
=================================================
Measures read, write, and copy memory bandwidth for both CPU and GPU.

Requirements:
    pip install numpy psutil gputil pywin32 pynvml colorama

Optional (for CUDA GPU):
    pip install cupy-cudaXXX  (replace XXX with your CUDA version, e.g. cupy-cuda12x)

Run:
    python memory_bandwidth.py
"""

import time
import sys
import platform
import struct
import ctypes
import subprocess
from datetime import datetime

# ── Third-party imports ────────────────────────────────────────────────────────
try:
    import numpy as np
except ImportError:
    sys.exit("numpy is required: pip install numpy")

try:
    import psutil
except ImportError:
    sys.exit("psutil is required: pip install psutil")

try:
    from colorama import init, Fore, Style
    init(autoreset=True)
    COLOR = True
except ImportError:
    COLOR = False

# ── Optional GPU imports ───────────────────────────────────────────────────────
try:
    import pynvml
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False

try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False

# ── Helpers ────────────────────────────────────────────────────────────────────

def col(text, color):
    if COLOR:
        return f"{color}{text}{Style.RESET_ALL}"
    return text

def header(title):
    line = "═" * 62
    print()
    print(col(f"╔{line}╗", Fore.CYAN))
    print(col(f"║  {title:<60}║", Fore.CYAN))
    print(col(f"╚{line}╝", Fore.CYAN))

def subheader(title):
    print()
    print(col(f"  ┌── {title} {'─'*(54-len(title))}┐", Fore.YELLOW))

def row(label, value, unit="", extra=""):
    label_str = f"  │  {label:<30}"
    value_str = f"{value:>12} {unit:<6}"
    extra_str = f"  {extra}" if extra else ""
    print(col(label_str, Fore.WHITE) + col(value_str, Fore.GREEN) + col(extra_str, Fore.MAGENTA))

def close_box():
    print(col(f"  └{'─'*58}┘", Fore.YELLOW))

def bytes_to_gb(b):
    return b / (1024 ** 3)

def fmt_bw(gb_s):
    if gb_s >= 1000:
        return f"{gb_s/1000:.2f}", "TB/s"
    return f"{gb_s:.2f}", "GB/s"

# ── System Info ────────────────────────────────────────────────────────────────

def get_system_info():
    header("System Information")
    subheader("OS & CPU")

    # OS
    row("OS", platform.system() + " " + platform.release())
    row("OS Version", platform.version()[:50])
    row("Architecture", platform.machine())

    # CPU name via registry (Windows)
    cpu_name = platform.processor()
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        cpu_name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        winreg.CloseKey(key)
    except Exception:
        pass
    row("CPU Model", cpu_name[:50])

    # Core counts
    row("Physical Cores", psutil.cpu_count(logical=False), "cores")
    row("Logical Cores",  psutil.cpu_count(logical=True),  "threads")

    # CPU frequency
    freq = psutil.cpu_freq()
    if freq:
        row("CPU Base Freq",  f"{freq.min:.0f}",  "MHz")
        row("CPU Max Freq",   f"{freq.max:.0f}",  "MHz")
        row("CPU Curr Freq",  f"{freq.current:.0f}", "MHz")

    # RAM
    vm = psutil.virtual_memory()
    row("Total RAM",     f"{bytes_to_gb(vm.total):.2f}", "GB")
    row("Available RAM", f"{bytes_to_gb(vm.available):.2f}", "GB")
    row("RAM Usage",     f"{vm.percent:.1f}", "%")

    # Page file
    sw = psutil.swap_memory()
    row("Page File Total", f"{bytes_to_gb(sw.total):.2f}", "GB")
    row("Page File Used",  f"{bytes_to_gb(sw.used):.2f}",  "GB")

    close_box()

# ── CPU Bandwidth ──────────────────────────────────────────────────────────────

def run_cpu_bandwidth(size_mb=512, iterations=5):
    """
    Benchmark CPU memory bandwidth using NumPy array operations.
    Tests: Sequential Read, Sequential Write, Copy (Triad), Dot Product.
    """
    header("CPU Memory Bandwidth Benchmark")
    n_elements = (size_mb * 1024 * 1024) // 8   # float64 = 8 bytes
    bytes_total = n_elements * 8

    print(f"\n  Array size : {size_mb} MB  |  dtype: float64  |  iterations: {iterations}\n")

    results = {}

    # ── Sequential READ ──────────────────────────────────────────────────────
    subheader("Sequential READ")
    times = []
    src = np.random.rand(n_elements).astype(np.float64)
    for _ in range(iterations):
        t0 = time.perf_counter()
        _ = np.sum(src)          # forces a full read pass
        t1 = time.perf_counter()
        times.append(t1 - t0)
    avg = sum(times) / len(times)
    bw  = bytes_total / avg / 1e9
    mn, mx = min(times), max(times)
    row("Avg Bandwidth", f"{bw:.2f}", "GB/s")
    row("Avg Latency",   f"{avg*1000:.3f}", "ms")
    row("Best  Latency", f"{mn*1000:.3f}", "ms", f"→ {bytes_total/mn/1e9:.2f} GB/s")
    row("Worst Latency", f"{mx*1000:.3f}", "ms", f"→ {bytes_total/mx/1e9:.2f} GB/s")
    close_box()
    results["read"] = bw

    # ── Sequential WRITE ─────────────────────────────────────────────────────
    subheader("Sequential WRITE")
    times = []
    dst = np.empty(n_elements, dtype=np.float64)
    for _ in range(iterations):
        t0 = time.perf_counter()
        dst[:] = 3.14159          # full write pass
        t1 = time.perf_counter()
        times.append(t1 - t0)
    avg = sum(times) / len(times)
    bw  = bytes_total / avg / 1e9
    mn, mx = min(times), max(times)
    row("Avg Bandwidth", f"{bw:.2f}", "GB/s")
    row("Avg Latency",   f"{avg*1000:.3f}", "ms")
    row("Best  Latency", f"{mn*1000:.3f}", "ms", f"→ {bytes_total/mn/1e9:.2f} GB/s")
    row("Worst Latency", f"{mx*1000:.3f}", "ms", f"→ {bytes_total/mx/1e9:.2f} GB/s")
    close_box()
    results["write"] = bw

    # ── COPY (STREAM Triad equivalent) ───────────────────────────────────────
    subheader("Memory COPY  (Read + Write)")
    times = []
    src = np.random.rand(n_elements).astype(np.float64)
    dst = np.empty_like(src)
    for _ in range(iterations):
        t0 = time.perf_counter()
        np.copyto(dst, src)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    avg  = sum(times) / len(times)
    # copy touches src (read) + dst (write) = 2× bytes
    bw   = 2 * bytes_total / avg / 1e9
    mn, mx = min(times), max(times)
    row("Avg Bandwidth", f"{bw:.2f}", "GB/s", "(read+write)")
    row("Avg Latency",   f"{avg*1000:.3f}", "ms")
    row("Best  Latency", f"{mn*1000:.3f}", "ms", f"→ {2*bytes_total/mn/1e9:.2f} GB/s")
    row("Worst Latency", f"{mx*1000:.3f}", "ms", f"→ {2*bytes_total/mx/1e9:.2f} GB/s")
    close_box()
    results["copy"] = bw

    # ── Triad: a = b + scalar*c ──────────────────────────────────────────────
    subheader("TRIAD  a[:] = b[:] + 2.5 * c[:]")
    times = []
    a = np.empty(n_elements, dtype=np.float64)
    b = np.random.rand(n_elements).astype(np.float64)
    c = np.random.rand(n_elements).astype(np.float64)
    scalar = 2.5
    for _ in range(iterations):
        t0 = time.perf_counter()
        np.add(b, scalar * c, out=a)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    avg = sum(times) / len(times)
    bw  = 3 * bytes_total / avg / 1e9   # reads b,c  writes a
    mn, mx = min(times), max(times)
    row("Avg Bandwidth", f"{bw:.2f}", "GB/s", "(3 arrays)")
    row("Avg Latency",   f"{avg*1000:.3f}", "ms")
    row("Best  Latency", f"{mn*1000:.3f}", "ms", f"→ {3*bytes_total/mn/1e9:.2f} GB/s")
    row("Worst Latency", f"{mx*1000:.3f}", "ms", f"→ {3*bytes_total/mx/1e9:.2f} GB/s")
    close_box()
    results["triad"] = bw

    # ── DOT PRODUCT (compute-bound but memory-limited) ───────────────────────
    subheader("DOT PRODUCT  (memory-limited compute)")
    times = []
    x = np.random.rand(n_elements).astype(np.float64)
    y = np.random.rand(n_elements).astype(np.float64)
    for _ in range(iterations):
        t0 = time.perf_counter()
        _ = np.dot(x, y)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    avg = sum(times) / len(times)
    bw  = 2 * bytes_total / avg / 1e9
    row("Avg Bandwidth", f"{bw:.2f}", "GB/s")
    row("Avg Latency",   f"{avg*1000:.3f}", "ms")
    close_box()
    results["dot"] = bw

    return results

# ── GPU Info (NVML) ───────────────────────────────────────────────────────────

def get_gpu_info_nvml():
    if not PYNVML_AVAILABLE:
        return []
    try:
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        gpus  = []
        for i in range(count):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode()
            mem  = pynvml.nvmlDeviceGetMemoryInfo(h)
            gpus.append({
                "index": i, "name": name,
                "total_mb": mem.total // (1024**2),
                "free_mb":  mem.free  // (1024**2),
                "used_mb":  mem.used  // (1024**2),
            })
        pynvml.nvmlShutdown()
        return gpus
    except Exception as e:
        print(col(f"  [NVML] {e}", Fore.RED if COLOR else ""))
        return []

# ── GPU Bandwidth (CuPy) ──────────────────────────────────────────────────────

def run_gpu_bandwidth_cupy(size_mb=512, iterations=5, gpu_index=0):
    if not CUPY_AVAILABLE:
        return None

    header(f"GPU Memory Bandwidth Benchmark  (CuPy · GPU {gpu_index})")
    cp.cuda.Device(gpu_index).use()

    n_elements = (size_mb * 1024 * 1024) // 4   # float32 = 4 bytes
    bytes_total = n_elements * 4

    print(f"\n  Array size : {size_mb} MB  |  dtype: float32  |  iterations: {iterations}\n")

    results = {}

    def sync():
        cp.cuda.Stream.null.synchronize()

    # ── Device → Device READ (sum) ───────────────────────────────────────────
    subheader("GPU Sequential READ  (device→device)")
    times = []
    src_d = cp.random.rand(n_elements, dtype=cp.float32)
    sync()
    for _ in range(iterations):
        sync()
        t0 = time.perf_counter()
        _ = cp.sum(src_d)
        sync()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    avg = sum(times) / len(times)
    bw  = bytes_total / avg / 1e9
    mn, mx = min(times), max(times)
    row("Avg Bandwidth", f"{bw:.2f}", "GB/s")
    row("Avg Latency",   f"{avg*1000:.3f}", "ms")
    row("Best  Latency", f"{mn*1000:.3f}", "ms", f"→ {bytes_total/mn/1e9:.2f} GB/s")
    row("Worst Latency", f"{mx*1000:.3f}", "ms", f"→ {bytes_total/mx/1e9:.2f} GB/s")
    close_box()
    results["read"] = bw

    # ── Device WRITE ─────────────────────────────────────────────────────────
    subheader("GPU Sequential WRITE  (device→device)")
    times = []
    dst_d = cp.empty(n_elements, dtype=cp.float32)
    sync()
    for _ in range(iterations):
        sync()
        t0 = time.perf_counter()
        dst_d[:] = 3.14159
        sync()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    avg = sum(times) / len(times)
    bw  = bytes_total / avg / 1e9
    mn, mx = min(times), max(times)
    row("Avg Bandwidth", f"{bw:.2f}", "GB/s")
    row("Avg Latency",   f"{avg*1000:.3f}", "ms")
    row("Best  Latency", f"{mn*1000:.3f}", "ms", f"→ {bytes_total/mn/1e9:.2f} GB/s")
    row("Worst Latency", f"{mx*1000:.3f}", "ms", f"→ {bytes_total/mx/1e9:.2f} GB/s")
    close_box()
    results["write"] = bw

    # ── Device COPY ──────────────────────────────────────────────────────────
    subheader("GPU Memory COPY  (Read + Write)")
    times = []
    src_d = cp.random.rand(n_elements, dtype=cp.float32)
    dst_d = cp.empty_like(src_d)
    sync()
    for _ in range(iterations):
        sync()
        t0 = time.perf_counter()
        cp.copyto(dst_d, src_d)
        sync()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    avg = sum(times) / len(times)
    bw  = 2 * bytes_total / avg / 1e9
    mn, mx = min(times), max(times)
    row("Avg Bandwidth", f"{bw:.2f}", "GB/s", "(read+write)")
    row("Avg Latency",   f"{avg*1000:.3f}", "ms")
    row("Best  Latency", f"{mn*1000:.3f}", "ms", f"→ {2*bytes_total/mn/1e9:.2f} GB/s")
    row("Worst Latency", f"{mx*1000:.3f}", "ms", f"→ {2*bytes_total/mx/1e9:.2f} GB/s")
    close_box()
    results["copy"] = bw

    # ── Host → Device (PCIe upload) ──────────────────────────────────────────
    subheader("PCIe UPLOAD  (host → device)")
    times = []
    host_arr = np.random.rand(n_elements).astype(np.float32)
    for _ in range(iterations):
        sync()
        t0 = time.perf_counter()
        dev_arr = cp.asarray(host_arr)
        sync()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    avg = sum(times) / len(times)
    bw  = bytes_total / avg / 1e9
    row("Avg Bandwidth", f"{bw:.2f}", "GB/s")
    row("Avg Latency",   f"{avg*1000:.3f}", "ms")
    close_box()
    results["pcie_upload"] = bw

    # ── Device → Host (PCIe download) ────────────────────────────────────────
    subheader("PCIe DOWNLOAD  (device → host)")
    times = []
    src_d = cp.random.rand(n_elements, dtype=cp.float32)
    sync()
    for _ in range(iterations):
        sync()
        t0 = time.perf_counter()
        _ = cp.asnumpy(src_d)
        sync()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    avg = sum(times) / len(times)
    bw  = bytes_total / avg / 1e9
    row("Avg Bandwidth", f"{bw:.2f}", "GB/s")
    row("Avg Latency",   f"{avg*1000:.3f}", "ms")
    close_box()
    results["pcie_download"] = bw

    # ── Triad ────────────────────────────────────────────────────────────────
    subheader("GPU TRIAD  a[:] = b[:] + 2.5 * c[:]")
    times = []
    a_d = cp.empty(n_elements, dtype=cp.float32)
    b_d = cp.random.rand(n_elements, dtype=cp.float32)
    c_d = cp.random.rand(n_elements, dtype=cp.float32)
    sync()
    for _ in range(iterations):
        sync()
        t0 = time.perf_counter()
        cp.add(b_d, 2.5 * c_d, out=a_d)
        sync()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    avg = sum(times) / len(times)
    bw  = 3 * bytes_total / avg / 1e9
    row("Avg Bandwidth", f"{bw:.2f}", "GB/s", "(3 arrays)")
    row("Avg Latency",   f"{avg*1000:.3f}", "ms")
    close_box()
    results["triad"] = bw

    return results

# ── Summary ───────────────────────────────────────────────────────────────────

def print_summary(cpu_res, gpu_res, gpu_infos):
    header("Summary")

    subheader("CPU Memory Bandwidth")
    labels = {"read": "Sequential Read", "write": "Sequential Write",
              "copy": "Memory Copy", "triad": "Triad", "dot": "Dot Product"}
    for k, label in labels.items():
        if k in cpu_res:
            v, u = fmt_bw(cpu_res[k])
            row(label, v, u)
    close_box()

    if gpu_infos:
        subheader("GPU Information")
        for g in gpu_infos:
            row(f"GPU {g['index']}", g['name'][:48])
            row(f"  VRAM Total",    f"{g['total_mb']:,}", "MB")
            row(f"  VRAM Used",     f"{g['used_mb']:,}",  "MB")
            row(f"  VRAM Free",     f"{g['free_mb']:,}",  "MB")
        close_box()

    if gpu_res:
        subheader("GPU Memory Bandwidth")
        glabels = {"read": "Device Read", "write": "Device Write",
                   "copy": "Device Copy", "triad": "Triad",
                   "pcie_upload": "PCIe Upload (H→D)",
                   "pcie_download": "PCIe Download (D→H)"}
        for k, label in glabels.items():
            if k in gpu_res:
                v, u = fmt_bw(gpu_res[k])
                row(label, v, u)
        close_box()
    else:
        subheader("GPU Benchmark")
        print(col("  │  CuPy not available – GPU bandwidth not measured.           │",
                  Fore.RED if COLOR else ""))
        print(col("  │  Install: pip install cupy-cuda12x  (match your CUDA ver.)  │",
                  Fore.RED if COLOR else ""))
        close_box()

    print()
    print(col(f"  Benchmark completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", Fore.CYAN))
    print()

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if platform.system() != "Windows":
        print("⚠  This script is designed for Windows. Some features may differ on other OS.")

    # ── Print header ──────────────────────────────────────────────────────────
    print()
    print(col("  ╔══════════════════════════════════════════════════════════════╗", Fore.CYAN if COLOR else ""))
    print(col("  ║      Memory Bandwidth Benchmark  –  CPU & GPU (Windows)     ║", Fore.CYAN if COLOR else ""))
    print(col("  ╚══════════════════════════════════════════════════════════════╝", Fore.CYAN if COLOR else ""))

    # ── System info ───────────────────────────────────────────────────────────
    get_system_info()

    # ── GPU info (NVML) ───────────────────────────────────────────────────────
    gpu_infos = get_gpu_info_nvml()
    if gpu_infos:
        header("GPU Hardware Info  (NVML)")
        subheader("Detected NVIDIA GPUs")
        for g in gpu_infos:
            row(f"GPU {g['index']} Name",  g['name'][:48])
            row(f"GPU {g['index']} VRAM",  f"{g['total_mb']:,}", "MB")
        close_box()
    else:
        print(col("\n  [INFO] No NVIDIA GPUs detected via NVML (or pynvml not installed).", Fore.YELLOW if COLOR else ""))

    # ── CPU benchmark ─────────────────────────────────────────────────────────
    cpu_res = run_cpu_bandwidth(size_mb=512, iterations=5)

    # ── GPU benchmark ─────────────────────────────────────────────────────────
    if CUPY_AVAILABLE:
        gpu_res = run_gpu_bandwidth_cupy(size_mb=512, iterations=5, gpu_index=0)
    else:
        gpu_res = None

    # ── Summary ───────────────────────────────────────────────────────────────
    print_summary(cpu_res, gpu_res, gpu_infos)


if __name__ == "__main__":
    main()