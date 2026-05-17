import numpy as np
from muxml.fast_math import calculate_rca_matrix, calculate_proximity_discrete, calculate_complexity_eci

def test_calculate_rca_matrix():
    # 2 countries, 3 products
    # C1: P1=10, P2=0, P3=0 (only exports P1)
    # C2: P1=0,  P2=10, P3=10
    V = np.array([
        [10.0, 0.0, 0.0],
        [0.0, 10.0, 10.0]
    ])
    
    rca = calculate_rca_matrix(V)
    
    # Country 1 total = 10, Product 1 total = 10, Global total = 30
    # C1 P1 RCA = (10/10) / (10/30) = 1 / 0.333 = 3.0
    assert np.isclose(rca[0, 0], 3.0)
    # C1 P2 RCA = (0/10) / (10/30) = 0.0
    assert np.isclose(rca[0, 1], 0.0)

def test_calculate_proximity_discrete():
    # 3 countries, 3 products
    # M represents binary RCA >= 1
    M = np.array([
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1]
    ])
    
    phi = calculate_proximity_discrete(M)
    
    # Ubiquity of P0 = 2, P1 = 2, P2 = 2
    # Co-occurrence P0 & P1 = C0(P0,P1)=1 (only country 0 produces both)
    # phi_{0,1} = 1 / max(2, 2) = 0.5
    assert np.isclose(phi[0, 1], 0.5)
    assert np.isclose(phi[1, 0], 0.5)
    
    # Diagonal should be 0
    assert np.isclose(phi[0, 0], 0.0)

def test_calculate_complexity_eci():
    # 4 countries, 4 products (dense)
    M = np.array([
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [0, 1, 1, 1],
        [0, 0, 1, 1]
    ])
    
    eci = calculate_complexity_eci(M)
    
    # Ensure it's standardized
    assert np.isclose(np.mean(eci), 0.0, atol=1e-7)
    assert np.isclose(np.std(eci), 1.0, atol=1e-7)
    
    # Ensure vector length matches countries
    assert len(eci) == 4
