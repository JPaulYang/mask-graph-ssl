import matplotlib.pyplot as plt
import networkx as nx
from rdkit import Chem
from rdkit.Chem import rdDepictor
import matplotlib.cm as cm
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

def get_molecule_graph_from_smiles(smiles, data):
    mol = Chem.MolFromSmiles(smiles)
    
    # compute 2D coordinates
    rdDepictor.Compute2DCoords(mol)
    
    G = nx.Graph()
    
    # Add atom as node to the graph and save the 2d coordinates
    for atom in mol.GetAtoms():
        pos = mol.GetConformer().GetAtomPosition(atom.GetIdx())
        G.add_node(atom.GetIdx(), pos=(pos.x, pos.y), element=atom.GetSymbol())
    
    # add bond as edge to the graph
    for bond in mol.GetBonds():
        G.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
    # obtain the original order of nodes
    node_order = list(range(data.num_nodes))
    
    # add the original index of nodes to the graph
    for i, node in enumerate(G.nodes()):
        G.nodes[node]['original_idx'] = node_order[i]

    return G

def adjust_positions_for_disconnected_graphs(G, base_offset=1):
    """
    adjust the positions of nodes in disconnected graphs
    :param G: NetworkX graph
    :param base_offset: the offset between disconnected graphs
    :return: node positions after adjustment
    """
    # initialize the positions of nodes
    pos = nx.get_node_attributes(G, 'pos')
    
    # obtain the connected components of the graph
    subgraphs = list(nx.connected_components(G))
    
    # offset between disconnected graphs
    offset = np.array([base_offset, 0])
    
    # initialize the current offset
    current_offset = np.array([0, 0])
    
    # adjust the positions of nodes in disconnected graphs
    for subgraph in subgraphs:
        # for each node in the subgraph, apply the offset
        for node in subgraph:
            pos[node] = np.array(pos[node]) + current_offset
        
        # update the current offset by adding the offset
        current_offset += offset
    
    return pos

def visualize_molecule_graph(G, motif_atom_tensor, prob_vector, file_path, step):
    # get the positions of nodes
    # pos = {node: G.nodes[node]['pos'] for node in G.nodes()}
    pos = adjust_positions_for_disconnected_graphs(G, base_offset=0)

    # get the labels of nodes (element symbol)
    labels = {node: f"{G.nodes[node]['element']}-{G.nodes[node]['original_idx']}" for node in G.nodes()}
    # labels = {node: G.nodes[node]['element'] for node in G.nodes()}
    
    # create a colormap
    cmap_cw = cm.get_cmap('coolwarm')

    # create a color vector for nodes
    node_colors = np.zeros(len(G.nodes()))


    # color nodes based on motif weights
    for i, row in enumerate(motif_atom_tensor):
        motif_weight = prob_vector[i]
        for atom_idx in row:
            if atom_idx != motif_atom_tensor.max().item():  # exclude padding index
                node_colors[atom_idx] += motif_weight
    

    # create a custom colormap
    coolwarm = plt.cm.get_cmap('coolwarm', 128)  # get coolwarm colormap with 128 colors
    colors = coolwarm(np.linspace(0, 1, 128))  
    # colors = np.vstack((coolwarm(np.linspace(0, 1, 128)), np.ones((128, 4)) * [0.5, 0, 0.5, 1])) 
    cmap_name = 'custom_cmap'
    custom_cmap = LinearSegmentedColormap.from_list(cmap_name, colors)

    # normalize colors
    # norm = plt.Normalize(vmin=node_colors.min(), vmax=node_colors.max())
    # normalized_colors = cmap(norm(node_colors))
    norm = plt.Normalize(vmin=0, vmax=0.25)
    normalized_colors = cmap_cw(norm(node_colors))

    # create a figure
    fig, ax = plt.subplots(figsize=(15, 8))

    # draw the graph
    nx.draw(G, pos, with_labels=False, node_color=normalized_colors, node_size=300, edge_color='gray', cmap=cmap_cw, ax=ax)

    # add labels to nodes
    nx.draw_networkx_labels(G, pos, labels, font_size=7, font_color='black', ax=ax)
    
    # add a colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap_cw, norm=norm)
    sm.set_array([])  # only display the colorbar without the actual data
    cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
    
    cbar.set_ticks([0.0, 0.05, 0.1, 0.15, 0.2, 0.25])  # set the ticks of the colorbar
    cbar.set_ticklabels([f'{x:.2f}' for x in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]])
    cbar.set_label('Motif Weight', rotation=270, labelpad=15)
    
    plt.title(f"Molecule Graph Visualization with Colored Motifs at Epoch {step}")
    plt.savefig(file_path, format='png', bbox_inches='tight', dpi=300)  
    return None






if __name__ == '__main__':
    pass
    # example code for visualizing molecule graph
    from graphgps.train.custom_train import create_vis_data

    data = create_vis_data(device='cuda')
    product_smiles = 'CC(C)(C)OC(=O)C1=CC=C(C=C1)N'
    reactant_smiles = 'CC(C)(C)OC(=O)C1=CC=CC=C1'

    reaction_smiles = f"{reactant_smiles}>>{product_smiles}"
    G = get_molecule_graph_from_smiles(reaction_smiles,
                                    data=data)


    visualize_molecule_graph(G,data.motif_atom_tensor,[1,2,3,4,5,6,7,8,9,0,1,2,3,4,5,6], file_path='./visual/test_vis.png')
