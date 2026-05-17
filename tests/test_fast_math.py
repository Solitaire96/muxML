import pytest
import numpy as np
import pandas as pd
import sys
import os

# Ensure src is in the python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from muxml.fast_math import (
    get_bipartite_matrix,
    get_hypergeometric_phi_vectorized,
    calculate_density_vectorized,
    create_density_dataframe
)

@pytest.fixture
def mock_bipartite_data():
    """Returns a simple mock dataframe mimicking a bipartite network (countries -> nodes)."""
    return pd.DataFrame({
        'country': ['C1', 'C1', 'C2', 'C3'],
        'node': ['N1', 'N2', 'N1', 'N3'],
        'M': [1, 1, 1, 1]
    })

def test_get_bipartite_matrix(mock_bipartite_data):
    countries = ['C1', 'C2', 'C3', 'C4'] # C4 has no links
    nodes = ['N1', 'N2', 'N3']
    
    matrix = get_bipartite_matrix(mock_bipartite_data, countries, nodes, 'node')
    
    assert matrix.shape == (4, 3)
    
    # C1 has N1 and N2
    assert matrix[0, 0] == 1.0
    assert matrix[0, 1] == 1.0
    assert matrix[0, 2] == 0.0
    
    # C4 has nothing
    assert np.all(matrix[3, :] == 0.0)

def test_get_hypergeometric_phi_vectorized():
    # 5 countries
    N_c = 5
    
    # M_A (5 countries x 2 nodes)
    # Node A0 is made by C0, C1, C2
    # Node A1 is made by C3, C4
    M_A = np.array([
        [1, 0],
        [1, 0],
        [1, 0],
        [0, 1],
        [0, 1]
    ])
    
    # M_B (5 countries x 2 nodes)
    # Node B0 is made by C0, C1 (highly correlated with A0)
    # Node B1 is made by C2, C3, C4
    M_B = np.array([
        [1, 0],
        [1, 0],
        [0, 1],
        [0, 1],
        [0, 1]
    ])
    
    phi = get_hypergeometric_phi_vectorized(M_A, M_B, N_c)
    
    assert phi.shape == (2, 2)
    # A0 and B0 co-occur twice (C0, C1)
    # Expected U = (3 * 2) / 5 = 1.2
    # Actual U = 2. Actual > Expected, so phi should be > 0
    assert phi[0, 0] > 0
    
    # A1 and B0 co-occur 0 times
    # Expected U = (2 * 2) / 5 = 0.8
    # Actual = 0. z-score is negative, so phi should be exactly 0
    assert phi[1, 0] == 0.0

def test_calculate_density_vectorized():
    # 2 countries, 2 Upstream nodes
    M_A = np.array([
        [1, 1], # C0 has both
        [1, 0]  # C1 has only node 0
    ])
    
    # 2 upstream nodes, 1 downstream node
    phi = np.array([
        [2.0], # A0 -> B0 proximity
        [3.0]  # A1 -> B0 proximity
    ])
    
    density = calculate_density_vectorized(M_A, phi)
    
    assert density.shape == (2, 1)
    
    # C0 density = (1*2.0 + 1*3.0) / (2.0 + 3.0) = 5.0 / 5.0 = 1.0
    assert np.isclose(density[0, 0], 1.0)
    
    # C1 density = (1*2.0 + 0*3.0) / (2.0 + 3.0) = 2.0 / 5.0 = 0.4
    assert np.isclose(density[1, 0], 0.4)

def test_create_density_dataframe():
    density_matrix = np.array([
        [0.5, 0.8],
        [0.2, 0.9]
    ])
    countries = ['C1', 'C2']
    nodes = ['T1', 'T2']
    
    df = create_density_dataframe(density_matrix, countries, nodes, 'density_val')
    
    assert list(df.columns) == ['country', 'target', 'density_val']
    assert len(df) == 4
    
    # Check specific value
    val = df[(df['country'] == 'C2') & (df['target'] == 'T1')]['density_val'].values[0]
    assert np.isclose(val, 0.2)
