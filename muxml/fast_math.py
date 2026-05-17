import numpy as np
import pandas as pd
try:
    from numba import njit
except ImportError:
    # Graceful degradation if Numba is not installed
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

@njit(fastmath=True)
def _hypergeometric_z_score_numba(U, k_A, k_B, N_c):
    """
    JIT-compiled, C-speed hypergeometric null model projection.
    
    Literature Definition: Catalán et al. (2022) / Pugliese et al. (2019). 
    This calculates the statistically validated proximity (phi) between upstream and 
    downstream nodes by comparing empirical co-occurrence against a hypergeometric 
    null distribution (probability of drawing overlapping connections by chance).
    Formula: z_{ij} = (U_{ij} - E(U_{ij})) / sqrt(Var(U_{ij}))
    
    
    Args:
        U (numpy.ndarray): The empirical co-occurrence matrix (Nodes_A x Nodes_B).
        k_A (numpy.ndarray): The degrees (row sums) of the upstream Bipartite matrix A.
        k_B (numpy.ndarray): The degrees (row sums) of the downstream Bipartite matrix B.
        N_c (int): The total number of countries (or primary projectors) in the system.
        
    Returns:
        numpy.ndarray: The cross-space proximity matrix (phi) bounded at [0, inf),
                       representing statistically significant Z-scores.
    """
    rows, cols = U.shape
    phi = np.zeros((rows, cols))
    
    for i in range(rows):
        for j in range(cols):
            if k_A[i] == 0 or k_B[j] == 0:
                continue
                
            E_U = (k_A[i] * k_B[j]) / N_c
            
            # Avoid division by zero
            if N_c <= 1:
                continue
                
            Var_U = (k_A[i] * k_B[j] * (N_c - k_A[i]) * (N_c - k_B[j])) / ((N_c**2) * (N_c - 1))
            
            if Var_U > 0:
                z = (U[i, j] - E_U) / np.sqrt(Var_U)
                if z > 0:
                    phi[i, j] = z
                
    return phi

def get_bipartite_matrix(df, countries, nodes, node_col='node'):
    """
    Creates a dense, binary Bipartite Adjacency Matrix (NumPy array) from a pandas DataFrame.
    
    Args:
        df (pd.DataFrame): The input dataframe containing country and node mappings.
        countries (list): List of all unique countries (determines row order).
        nodes (list): List of all unique nodes (determines column order).
        node_col (str): The column name in the dataframe representing the node (e.g., 'topic').
        
    Returns:
        numpy.ndarray: A binary matrix of shape (len(countries), len(nodes)).
    """
    # Create a pivot table. Reindex ensures the exact shape and order.
    # We must eliminate duplicates if any before pivoting
    df_clean = df.drop_duplicates(subset=['country', node_col])
    pivot = df_clean.pivot(index='country', columns=node_col, values='M')
    pivot = pivot.reindex(index=countries, columns=nodes).fillna(0)
    return pivot.values

def get_hypergeometric_phi_vectorized(M_A_np, M_B_np, N_c):
    """
    Calculates the Cross-Space Proximity Matrix using optimized Numba routines.
    
    This function bridges two topologically distinct layers by performing a bipartite
    matrix multiplication to find co-occurrences, and then filtering out noise using 
    a Hypergeometric null model.
    
    Args:
        M_A_np (numpy.ndarray): Upstream binary bipartite matrix (Countries x Nodes_A).
        M_B_np (numpy.ndarray): Downstream binary bipartite matrix (Countries x Nodes_B).
        N_c (int): Total number of countries in the network.
        
    Returns:
        numpy.ndarray: The statistically validated Cross-Space Proximity Matrix (Nodes_A x Nodes_B).
    """
    # Co-occurrence is the dot product of transposed M_A and M_B
    U = M_A_np.T @ M_B_np
    
    # Degrees
    k_A = M_A_np.sum(axis=0)
    k_B = M_B_np.sum(axis=0)
    
    # Run Numba compilation
    phi_matrix = _hypergeometric_z_score_numba(U, k_A, k_B, N_c)
    return phi_matrix

def calculate_density_vectorized(M_A_np, phi_matrix):
    """
    Calculates the Cross-Space Multiplex Density using vectorized linear algebra.
    
    Literature Definition: Extended from Hidalgo et al. (2007). Density represents the 
    conditional probability (or physical capability bottleneck) of a country transitioning 
    to a downstream node based on its existing upstream portfolio weighted by topological proximity.
    Formula: omega_j = sum_i (M_i * phi_{ij}) / sum_i (phi_{ij})
    
    Args:
        M_A_np (numpy.ndarray): Upstream binary bipartite matrix (Countries x Nodes_A).
        phi_matrix (numpy.ndarray): Cross-Space Proximity Matrix (Nodes_A x Nodes_B).
        
    Returns:
        numpy.ndarray: A (Countries x Nodes_B) continuous matrix representing 
                       the bounded Density scores [0, 1].
    """
    numerator = M_A_np @ phi_matrix
    denominator = phi_matrix.sum(axis=0)
    
    # Divide safely
    density = np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator!=0)
    return density

def create_density_dataframe(density_matrix, countries, nodes_B, density_col_name):
    """
    Converts a dense Density Matrix back into an unpivoted, edge-list style DataFrame.
    
    Args:
        density_matrix (numpy.ndarray): The computed density values (Countries x Nodes_B).
        countries (list): List of country names (matching matrix rows).
        nodes_B (list): List of downstream node names (matching matrix columns).
        density_col_name (str): The name to assign to the final density value column.
        
    Returns:
        pd.DataFrame: A tidy DataFrame with columns: ['country', 'target', density_col_name].
    """
    df = pd.DataFrame(density_matrix, index=countries, columns=nodes_B)
    df = df.reset_index().melt(id_vars='index', var_name='target', value_name=density_col_name)
    df = df.rename(columns={'index': 'country'})
    return df

def calculate_rca_matrix(V):
    """
    Calculates the Revealed Comparative Advantage (RCA) matrix entirely in vectorized NumPy.
    
    Literature Definition: Balassa (1965). RCA is a measure of relative advantage or disadvantage 
    in a specific class of goods or capabilities.
    Formula: RCA_{cp} = (V_{cp} / sum_p V_{cp}) / (sum_c V_{cp} / sum_{c,p} V_{cp})
    
    Args:
        V (np.ndarray): A 2D numpy array where rows are countries and columns are products/topics.
                        Contains raw values (e.g., export USD or publication counts).
                        
    Returns:
        np.ndarray: The RCA matrix.
    """
    country_totals = np.sum(V, axis=1, keepdims=True)
    product_totals = np.sum(V, axis=0, keepdims=True)
    global_total = np.sum(V)
    
    # Avoid division by zero
    country_totals = np.where(country_totals == 0, 1, country_totals)
    product_totals = np.where(product_totals == 0, 1, product_totals)
    
    numerator = V / country_totals
    denominator = product_totals / global_total
    
    return numerator / denominator

def calculate_proximity_discrete(M):
    """
    Calculates the discrete proximity matrix via the Rome School Bipartite Hypergeometric Null Model.
    
    Literature Definition: Pugliese et al. (2019) "Complex network of global innovation".
    Normalizes co-occurrences against the expected overlap of two independent binomial distributions,
    creating a statistically rigorous, scale-invariant proximity metric.
    
    Formula: phi_{ij} = max(0, (U_{ij} - E[U_{ij}]) / sigma_{U_{ij}})
    """
    N = M.shape[0] # Total number of countries
    
    # Co-occurrence matrix: U_{ij} = sum_c M_{ci} M_{cj}
    U = M.T @ M
    
    # Ubiquity: k_i = sum_c M_{ci}
    k = np.sum(M, axis=0)
    
    k_i = k[:, np.newaxis]
    k_j = k[np.newaxis, :]
    
    # Expected co-occurrences
    E_U = (k_i * k_j) / N
    
    # Variance
    if N <= 1:
        return np.zeros_like(U, dtype=float)
        
    variance = (k_i * k_j * (N - k_i) * (N - k_j)) / (N**2 * (N - 1))
    sigma = np.sqrt(variance) + 1e-10 # Add epsilon to avoid division by zero
    
    # Hypergeometric Proximity
    phi = (U - E_U) / sigma
    phi = np.maximum(0, phi)
    
    # Set self-proximity to 1.0 
    np.fill_diagonal(phi, 1.0)
    
    return phi

def calculate_complexity_eci(M):
    """
    Calculates the Economic Complexity Index (ECI) via eigenvector decomposition.
    
    Literature Definition: Hidalgo & Hausmann (2009) "The Building Blocks of Economic Complexity".
    Bypasses the iterative Method of Reflections. ECI is the eigenvector corresponding to 
    the second largest eigenvalue of the proximity-weighted network matrix (M_tilde).
    Formula: M_tilde = D_c^{-1} M D_p^{-1} M^T
    
    Args:
        M (np.ndarray): 2D binary matrix.
        
    Returns:
        np.ndarray: The standardized ECI scores for each country (rows).
    """
    import scipy.sparse.linalg as sla
    
    k_c = np.sum(M, axis=1).astype(float)
    k_p = np.sum(M, axis=0).astype(float)
    
    k_c_inv = np.zeros_like(k_c)
    k_c_inv[k_c > 0] = 1.0 / k_c[k_c > 0]
    
    k_p_inv = np.zeros_like(k_p)
    k_p_inv[k_p > 0] = 1.0 / k_p[k_p > 0]
    
    # M_tilde = D_c^{-1} M D_p^{-1} M^T
    M_weighted = M * k_p_inv
    M_tilde = np.diag(k_c_inv) @ M @ M_weighted.T
    
    # Find the second largest right eigenvector
    try:
        vals, vecs = sla.eigs(M_tilde, k=2, which='LR')
    except:
        vals, vecs = np.linalg.eig(M_tilde)
        
    vals = np.real(vals)
    vecs = np.real(vecs)
    
    # Sort eigenvalues descending
    idx = vals.argsort()[::-1]
    vals = vals[idx]
    vecs = vecs[:, idx]
    
    # ECI is the eigenvector corresponding to the 2nd largest eigenvalue
    eci = vecs[:, 1]
    
    # Standardize
    eci_std = np.std(eci)
    if eci_std > 0:
        eci = (eci - np.mean(eci)) / eci_std
    else:
        eci = eci - np.mean(eci)
        
    return eci
