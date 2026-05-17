import time
import numpy as np
import pandas as pd
from muxml.fast_math import calculate_rca_matrix, calculate_proximity_discrete
import warnings
warnings.filterwarnings('ignore')

try:
    from ecomplexity import ecomplexity
    from ecomplexity import proximity
except ImportError:
    print("ecomplexity is not installed. Please pip install ecomplexity to run this benchmark.")
    import sys
    sys.exit(1)

def run_benchmark():
    # 1. Generate Synthetic Data
    # 150 countries, 4000 products (similar to Phase 2 Product Space)
    n_c = 150
    n_p = 4000
    
    print(f"Generating synthetic trade data ({n_c} countries x {n_p} products)...")
    np.random.seed(42)
    # create a sparse random matrix of exports
    # Let's create a dataframe in long format for ecomplexity
    c_ids = np.repeat(np.arange(n_c), n_p)
    p_ids = np.tile(np.arange(n_p), n_c)
    exports = np.random.lognormal(mean=2, sigma=1, size=n_c * n_p)
    
    df = pd.DataFrame({
        'country': c_ids,
        'product': p_ids,
        'export_val': exports,
        'year': 2020
    })
    
    # Create the bipartite RCA matrix for muxml manually first just to get M
    # Or just let muxML do it from the pivot
    pivot = df.pivot(index='country', columns='product', values='export_val').fillna(0)
    export_matrix = pivot.values
    
    print("\n--- Benchmarking RCA Calculation ---")
    
    # muxML RCA
    start = time.time()
    rca_mux = calculate_rca_matrix(export_matrix)
    M_mux = (rca_mux >= 1.0).astype(int)
    mux_rca_time = time.time() - start
    print(f"muxML RCA Time: {mux_rca_time:.4f} seconds")
    
    # ecomplexity RCA
    # ecomplexity calculates RCA + ECI + Proximity all in different ways, let's just run ecomplexity.ecomplexity
    cols = {'time':'year', 'loc':'country', 'prod':'product', 'val':'export_val'}
    start = time.time()
    res_ecomp = ecomplexity(df, cols)
    ecomp_rca_time = time.time() - start
    print(f"ecomplexity Total Compute Time (RCA+ECI): {ecomp_rca_time:.4f} seconds")
    
    print("\n--- Benchmarking Proximity Calculation ---")
    
    # muxML Proximity
    start = time.time()
    phi_mux = calculate_proximity_discrete(M_mux)
    mux_prox_time = time.time() - start
    print(f"muxML Proximity Time: {mux_prox_time:.4f} seconds")
    
    # ecomplexity Proximity
    start = time.time()
    phi_ecomp = proximity(df, cols)
    ecomp_prox_time = time.time() - start
    print(f"ecomplexity Proximity Time: {ecomp_prox_time:.4f} seconds")
    
    print("\n--- SUMMARY ---")
    print(f"muxML Proximity Speedup: {ecomp_prox_time / mux_prox_time:.1f}x faster")
    
if __name__ == '__main__':
    run_benchmark()
