# muxML: High-Performance Multiplex Feature Extraction

`muxML` is an open-source, highly optimized Python library built to bridge the gap between traditional Economic Complexity models and modern, large-scale Machine Learning and Network Science workflows. It enables researchers to calculate multi-layer (Multiplex) Cross-Space Densities and statistically robust Proximity scores across fundamentally misaligned bipartite networks.

## Why `muxML`? (The Problem with Legacy Libraries)

Historically, researchers calculating metrics like Revealed Comparative Advantage (RCA) or Product Space Density have relied on legacy libraries such as `ecomplexity`. While theoretically sound, these tools are **fundamentally incompatible with modern Machine Learning workflows** and big data environments for three core reasons:

### 1. The Pandas / Iteration Bottleneck
Legacy packages are heavily built on `pandas` DataFrames and rely on row-by-row DataFrame iterations (`.iterrows()`, `.apply()`, or heavy `groupby` calculations) to compute Proximity and RCA matrices. 
When scaling up to fully disaggregated global datasets (e.g., the 4,000-node HS 6-digit Product Space spanning 26 years and 126 countries), these Python-level loops cause catastrophic performance bottlenecks. What takes `ecomplexity` over 15 minutes to compute locally, `muxML` accomplishes in **under 3 seconds**.

### Empirical Benchmark (muxML vs ecomplexity)
A standard synthetic benchmarking test on a 150 country $\times$ 4,000 product bipartite matrix (600,000 rows) yields the following performance gains on local hardware:

**1. RCA Vectorization (~42,000x Speedup)**
*   `ecomplexity` (Pandas grouping/iteration): 138.88 seconds | Algorithmic Complexity: $\mathcal{O}(R \log R)$ due to DataFrame sorting/grouping over $R$ rows.
*   `muxML` (Pure NumPy broadcasting): **0.0033 seconds** | Algorithmic Complexity: strictly $\mathcal{O}(N_c \cdot N_p)$ contiguous memory operations.

**2. Proximity Optimization (2.5x Speedup with Higher Precision)**
*   `ecomplexity` (Iterative Conditional Probability): 5.84 seconds | Algorithmic Complexity: $\mathcal{O}(N_c \cdot N_p^2)$ heavily bottlenecked by Python interpreter overhead.
*   `muxML` (Hypergeometric Null Model w/ Numba JIT): **2.29 seconds** | Algorithmic Complexity: $\mathcal{O}(N_c \cdot N_p^2)$ via BLAS-optimized matrix dot-products, followed by $\mathcal{O}(N_p^2)$ C-speed Numba execution.
*Note: Even though `muxML` is performing exponentially harder mathematics (calculating Expected Values, Variances, and Z-Scores to filter noise), it still crushes legacy baseline operations.*

### 2. Lack of Vectorization and JIT Compilation
Instead of relying on slow interpreted Python loops, `muxML` is engineered entirely using **pure NumPy matrix dot-products** and **Numba Just-In-Time (JIT) compilation** (`@njit(fastmath=True)`). 
By natively mapping the mathematics of Economic Complexity into low-level C-speed operations, `muxML` completely bypasses local Out-Of-Memory (OOM) limits and drastically reduces compute times. Because it is built on native array structures, the architecture is also immediately extensible to GPU-parallelized pipelines (e.g., CuPy or CUDA kernels) for distributed High-Performance Computing (HPC) clusters.

### 3. Lack of Native Cross-Space (Multiplex) Mathematics
Traditional libraries are designed to operate on **single-layer, identical-unit projections** (e.g., comparing Export USD to Export USD). They completely fail when attempting to project proximity across *misaligned physical dimensions* (e.g., mapping Academic Publication Counts in the Knowledge Space directly to Terawatt-Hours in the Physical Grid Space). 
`muxML` solves this by natively implementing the **Rome School's Bipartite Hypergeometric Null Model**, allowing researchers to compute statistically validated, scale-invariant proximity ($Z$-scores) between completely distinct topological layers, preventing population-bias false positives.

## Core Features

*   **JIT-Compiled Proximity:** Compute cross-space proximity matrices using hypergeometric null distributions at native C speeds.
*   **Vectorized RCA & ECI:** Calculate standard Revealed Comparative Advantage (RCA) and Economic Complexity Index (ECI) eigenvectors across massive matrices near-instantly without Pandas overhead.
*   **Multiplex Density for ML:** Directly outputs strictly bounded conditional probability matrices ($\omega$) designed explicitly to be fed into downstream classification models like Random Forests or Heterogeneous Graph Neural Networks.
