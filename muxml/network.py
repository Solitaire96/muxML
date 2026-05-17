import pandas as pd
from muxml.fast_math import calculate_rca_matrix, calculate_proximity_discrete
import numpy as np

def calculate_rca_and_proximity(df, loc_col, prod_col, val_col):
    """
    Calculates RCA and Proximity using our custom, high-performance vectorized math engine.
    Completely bypasses the legacy ecomplexity package.
    """
    print(f"Calculating RCA and Proximity for {loc_col} and {prod_col} (Vectorized)...")
    
    # We must calculate this year by year to replicate panel data behavior
    rca_dfs = []
    prox_dfs = []
    
    for year in df['year'].unique():
        df_year = df[df['year'] == year]
        
        # Deduplicate to avoid pivot errors
        df_year = df_year.groupby([loc_col, prod_col])[val_col].sum().reset_index()
        
        # Pivot to matrix
        pivot = df_year.pivot(index=loc_col, columns=prod_col, values=val_col).fillna(0)
        countries = pivot.index.tolist()
        products = pivot.columns.tolist()
        V = pivot.values
        
        # Calculate RCA
        rca_matrix = calculate_rca_matrix(V)
        
        # Calculate Proximity
        M = (rca_matrix >= 1.0).astype(int)
        phi_matrix = calculate_proximity_discrete(M)
        
        # Unpivot RCA
        rca_df = pd.DataFrame(rca_matrix, index=countries, columns=products)
        rca_df = rca_df.reset_index().rename(columns={'index': loc_col})
        rca_df = rca_df.melt(id_vars=loc_col, var_name=prod_col, value_name='rca')
        rca_df['year'] = year
        rca_dfs.append(rca_df)
        
        # Unpivot Proximity (only need to save it once, typically using the final year or averaged)
        # We will save the proximity for the final year to build the graph
        if year == df['year'].max():
            prox_df = pd.DataFrame(phi_matrix, index=products, columns=products)
            prox_df = prox_df.reset_index().melt(id_vars='index', var_name=f'{prod_col}_2', value_name='proximity')
            prox_df = prox_df.rename(columns={'index': f'{prod_col}_1'})
            prox_dfs.append(prox_df)
            
    final_rca_df = pd.concat(rca_dfs, ignore_index=True)
    final_prox_df = prox_dfs[0] if prox_dfs else pd.DataFrame()
    
    return final_rca_df, final_prox_df

def build_networkx_graph(prox_df, prod_col, use_mst=True, threshold=0.1):
    """
    Builds a NetworkX graph from a proximity DataFrame instantly using native edgelists.
    """
    try:
        import networkx as nx
        
        # Remove self loops
        df_no_loops = prox_df[prox_df[f'{prod_col}_1'] != prox_df[f'{prod_col}_2']]
        
        if not use_mst:
            # Filter by threshold for small networks to show full dense structure
            df_no_loops = df_no_loops[df_no_loops['proximity'] > threshold]
            
        # Build the full graph first
        G_full = nx.from_pandas_edgelist(df_no_loops, source=f'{prod_col}_1', target=f'{prod_col}_2', edge_attr='proximity')
        
        if len(G_full.nodes) == 0:
            return G_full
            
        if use_mst:
            # Extract Maximum Spanning Tree to prevent hairball layouts and guarantee connectedness
            G = nx.maximum_spanning_tree(G_full, weight='proximity')
            return G
            
        return G_full
    except ImportError:
        print("Warning: networkx not found.")
        return None

def plot_network(G, title, filename):
    """
    Draws the NetworkX graph and saves it as a PNG image.
    """
    try:
        import matplotlib.pyplot as plt
        import networkx as nx
        import os
        
        if not G or len(G.nodes) == 0:
            print(f"Skipping plot for {title} (Graph is empty)")
            return
            
        # If the graph is massively dense, iteratively prune the leaves (degree=1) 
        # to reveal the core backbone of the network for clean visualization.
        # We use a copy so we don't modify the original graph object passed in.
        G_plot = G.copy()
        while len(G_plot.nodes) > 150:
            leaves = [node for node, degree in dict(G_plot.degree()).items() if degree == 1]
            if not leaves:
                break # Break if there are no leaves left (shouldn't happen in an MST until it's very small)
            G_plot.remove_nodes_from(leaves)
            
        plt.figure(figsize=(8, 6))
        
        # Node sizes based on degree. Scale down massively for large graphs to prevent overlap.
        d = dict(G_plot.degree)
        if len(G_plot.nodes) > 50:
            node_sizes = [v * 40 for v in d.values()]
            alpha_val = 0.6
        else:
            node_sizes = [v * 1000 for v in d.values()]
            alpha_val = 0.8
        
        # Edge weights (filtered to strong connections)
        edges = G_plot.edges(data=True)
        weights = [data['proximity'] * 5 for u, v, data in edges]
        
        # Run the spring layout physics simulation
        pos = nx.spring_layout(G_plot, k=0.8, seed=42)
        
        nx.draw_networkx_nodes(G_plot, pos, node_size=node_sizes, node_color='skyblue', alpha=alpha_val)
        nx.draw_networkx_edges(G_plot, pos, width=weights, edge_color='gray', alpha=0.6)
        
        # Only draw labels for smaller graphs to prevent unreadable hairballs
        if len(G_plot.nodes) <= 50:
            nx.draw_networkx_labels(G_plot, pos, font_size=10, font_family='sans-serif', font_weight='bold')
            # Add edge labels to show exact strength
            edge_labels = {(u, v): f"{data['proximity']:.2f}" for u, v, data in edges}
            nx.draw_networkx_edge_labels(G_plot, pos, edge_labels=edge_labels, font_size=8, font_color='red')
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.axis('off')
        
        os.makedirs("images", exist_ok=True)
        plt.tight_layout()
        plt.savefig(f"images/{filename}", dpi=300)
        plt.close()
        print(f"Saved network visualization to images/{filename}")
        
    except ImportError:
        print("Warning: matplotlib not found. Cannot plot networks.")

