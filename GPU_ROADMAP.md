# muxML GPU Parallelization Blueprint

This document outlines the architectural roadmap for migrating the `muxML` CPU-bound (NumPy/Numba) engine to a fully GPU-native pipeline. This migration is strictly required for executing high-resolution, multi-billion node staggered temporal lag projections across distributed High-Performance Computing (HPC) clusters.

## 1. Matrix Dot-Products (The CuPy Drop-In)

The most computationally expensive operations in `muxML` are the bipartite matrix multiplications used to calculate co-occurrences ($U = M_A^T \cdot M_B$). In dense matrix scenarios (e.g., aggregating multiple years), this $\mathcal{O}(N_c \cdot N_p^2)$ operation will bottleneck even highly optimized BLAS CPU libraries.

**The Roadmap:**
*   **Dependency Addition:** Integrate `cupy` as the primary GPU backend.
*   **Memory Management:** Implement Host-to-Device (H2D) transfers before execution: `M_A_gpu = cp.asarray(M_A)`.
*   **Execution:** Swap `np.dot` / `@` with `cp.dot` to farm the linear algebra operations directly to NVIDIA Tensor Cores.
*   **Return Transfer:** Implement Device-to-Host (D2H) transfers post-execution: `return cp.asnumpy(U)` (or keep on GPU if feeding directly into PyTorch).

## 2. JIT Statistics (Numba CUDA Kernels)

The Hypergeometric Null Model (`_hypergeometric_z_score_numba`) currently relies on CPU parallelization via `@njit(fastmath=True)`. While fast, iterating over millions of matrix cells sequentially is inherently limited by CPU core counts.

**The Roadmap:**
*   **Kernel Definition:** Refactor the nested `for` loops into a flattened CUDA Kernel using `@cuda.jit`.
*   **Thread Mapping:** Map the 2D matrix coordinates to the GPU grid/block architecture:
    ```python
    i, j = cuda.grid(2)
    if i < rows and j < cols:
        # Calculate Expected Value, Variance, and Z-score for U[i, j]
    ```
*   **Massive Concurrency:** Instead of computing cell-by-cell, hundreds of thousands of matrix edges will have their Z-scores and Variances calculated simultaneously in isolated GPU threads.

## 3. RCA Vectorization (Zero-Loop Broadcasting)

The current `calculate_rca_matrix` function is already $100\%$ vectorized in pure NumPy. 

**The Roadmap:**
*   Because there are zero Python-level iterations, porting RCA to the GPU requires strictly zero logic changes.
*   By replacing `np.sum` and `np.where` with their `cp.sum` and `cp.where` equivalents, the entire $\mathcal{O}(N_c \cdot N_p)$ RCA execution block can be passed directly to the GPU VRAM, returning results almost instantaneously.

## 4. PyTorch Geometric (PyG) Integration

The ultimate goal of `muxML` is to feed cleanly into downstream Machine Learning architectures (Approach B: Heterogeneous Graph Attention Networks).

**The Roadmap:**
*   Instead of pulling data back to the CPU via `.asnumpy()`, retain the GPU-computed Density and Proximity matrices in VRAM.
*   Use `torch.utils.dlpack.from_dlpack(M_gpu.toDlpack())` for zero-copy memory transfers between CuPy arrays and PyTorch Tensors.
*   This achieves a true **Zero-CPU-Overhead Pipeline**: Raw data is loaded into VRAM, matrices are projected/filtered via CuPy/Numba, and the resulting tensors are directly passed to PyTorch Graph Neural Networks without ever returning to system RAM.
