import os
import torch
import random
import pandas as pd
import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import AllChem

from torch_geometric.data import Data
from torch_geometric.data import InMemoryDataset
from torch_geometric.data import Batch
from itertools import repeat, product, chain
# MolTree class to extract motif indices; Vocab class for motif vocabulary
from graphgps.masking.mol_tree import MolTree, Vocab

from graphgps.persistence_homology.data_utils_Pi import compute_persistence_image
from torch_geometric.utils import to_networkx

import time
from tqdm import tqdm
from torch_geometric.graphgym.config import cfg
from graphgps.transform.posenc_stats import compute_posenc_stats

from joblib import Parallel, delayed
import multiprocessing

# allowable node and edge features
allowable_features = {
    'possible_atomic_num_list' : list(range(1, 119)),
    'possible_formal_charge_list' : [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
    'possible_chirality_list' : [
        Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
        Chem.rdchem.ChiralType.CHI_OTHER
    ],
    'possible_hybridization_list' : [
        Chem.rdchem.HybridizationType.S,
        Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2, Chem.rdchem.HybridizationType.UNSPECIFIED
    ],
    'possible_numH_list' : [0, 1, 2, 3, 4, 5, 6, 7, 8],
    'possible_implicit_valence_list' : [0, 1, 2, 3, 4, 5, 6],
    'possible_degree_list' : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'possible_bonds' : [
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC,
        # added bond type (This may cause problem)
        Chem.rdchem.BondType.DATIVE
    ],
    'possible_bond_dirs' : [ # only for double bond stereo information
        Chem.rdchem.BondDir.NONE,
        Chem.rdchem.BondDir.ENDUPRIGHT,
        Chem.rdchem.BondDir.ENDDOWNRIGHT
    ]
}


# process single molecules chunk for parallel processing
def process_smiles_chunk(smiles_chunk, zinc_id_chunk, vocab, position):
    data_list_chunk = []  
    data_smiles_list_chunk = []  
    
    for i in tqdm(range(len(smiles_chunk)), position=position):
        s = smiles_chunk[i]
        rdkit_mol = AllChem.MolFromSmiles(s)
        if rdkit_mol is not None:  
            data = process_smiles_motif(rdkit_mol, s, i, zinc_id_chunk, vocab)
            data_list_chunk.append(data)
            data_smiles_list_chunk.append(s)
    
    return data_list_chunk, data_smiles_list_chunk 

# process reaction molecules chunk for parallel processing
def process_smiles_reaction_chunk(smiles_route_chunk, id_trunk, vocab, mol_reactant_dict, position):
    data_list_chunk = [] 
    data_smiles_list_chunk = [] 
    
    for i in tqdm(range(len(smiles_route_chunk)), position=position):
        product_smiles = smiles_route_chunk[i]
        product_mol = AllChem.MolFromSmiles(product_smiles)
        if product_mol is not None: 
            all_routes_data_chunk = process_smiles_route_new_D(mol_reactant_dict, product_mol, product_smiles, 2000000+id_trunk[i], vocab)
            data_list_chunk.extend(all_routes_data_chunk)
            data_smiles_list_chunk.append(product_smiles)
    
    return data_list_chunk, data_smiles_list_chunk

def mol_to_graph_data_obj_simple(mol):
    """
    Converts rdkit mol object to graph Data object required by the pytorch
    geometric package. NB: Uses simplified atom and bond features, and represent
    as indices
    :param mol: rdkit mol object
    :return: graph data object with the attributes: x, edge_index, edge_attr
    """
    # atoms
    num_atom_features = 7   # atom type,  chirality tag
    atom_features_list = []
    for atom in mol.GetAtoms():
        atom_feature = ([allowable_features['possible_atomic_num_list'].index(
            atom.GetAtomicNum())] + [allowable_features[
            'possible_chirality_list'].index(atom.GetChiralTag())] 
        # + [allowable_features['possible_hybridization_list'].index(atom.GetHybridization())]
        # # + [allowable_features['possible_numH_list'].index(atom.GetTotalNumHs())]
        # # + [allowable_features['possible_implicit_valence_list'].index(atom.GetImplicitValence())]
        # # + [allowable_features['possible_degree_list'].index(atom.GetDegree())]
        # + [allowable_features['possible_formal_charge_list'].index(atom.GetFormalCharge())]
        )

        atom_features_list.append(atom_feature)
    x = torch.tensor(np.array(atom_features_list), dtype=torch.long)

    # bonds
    num_bond_features = 2   # bond type, bond direction
    if len(mol.GetBonds()) > 0: # mol has bonds
        edges_list = []
        edge_features_list = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            edge_feature = [allowable_features['possible_bonds'].index(
                bond.GetBondType())] + [allowable_features[
                                            'possible_bond_dirs'].index(
                bond.GetBondDir())]
            edges_list.append((i, j))
            edge_features_list.append(edge_feature)
            edges_list.append((j, i))
            edge_features_list.append(edge_feature)

        # data.edge_index: Graph connectivity in COO format with shape [2, num_edges]
        edge_index = torch.tensor(np.array(edges_list).T, dtype=torch.long)

        # data.edge_attr: Edge feature matrix with shape [num_edges, num_edge_features]
        edge_attr = torch.tensor(np.array(edge_features_list),
                                 dtype=torch.long)
    else:   # mol has no bonds
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, num_bond_features), dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    return data


def graph_data_obj_to_mol_simple(data_x, data_edge_index, data_edge_attr):
    """
    Convert pytorch geometric data obj to rdkit mol object. NB: Uses simplified
    atom and bond features, and represent as indices.
    :param: data_x:
    :param: data_edge_index:
    :param: data_edge_attr
    :return:
    """
    mol = Chem.RWMol()

    # atoms
    atom_features = data_x.cpu().numpy()
    num_atoms = atom_features.shape[0]
    for i in range(num_atoms):
        atomic_num_idx, chirality_tag_idx = atom_features[i]
        atomic_num = allowable_features['possible_atomic_num_list'][atomic_num_idx]
        chirality_tag = allowable_features['possible_chirality_list'][chirality_tag_idx]
        atom = Chem.Atom(atomic_num)
        atom.SetChiralTag(chirality_tag)
        mol.AddAtom(atom)

    # bonds
    edge_index = data_edge_index.cpu().numpy()
    edge_attr = data_edge_attr.cpu().numpy()
    num_bonds = edge_index.shape[1]
    for j in range(0, num_bonds, 2):
        begin_idx = int(edge_index[0, j])
        end_idx = int(edge_index[1, j])
        bond_type_idx, bond_dir_idx = edge_attr[j]
        bond_type = allowable_features['possible_bonds'][bond_type_idx]
        bond_dir = allowable_features['possible_bond_dirs'][bond_dir_idx]
        mol.AddBond(begin_idx, end_idx, bond_type)
        # set bond direction
        new_bond = mol.GetBondBetweenAtoms(begin_idx, end_idx)
        new_bond.SetBondDir(bond_dir)

    # Chem.SanitizeMol(mol) # fails for COC1=CC2=C(NC(=N2)[S@@](=O)CC2=NC=C(
    # C)C(OC)=C2C)C=C1, when aromatic bond is possible
    # when we do not have aromatic bonds
    # Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_KEKULIZE)

    return mol

def graph_data_obj_to_nx_simple(data):
    """
    Converts graph Data object required by the pytorch geometric package to
    network x data object. NB: Uses simplified atom and bond features,
    and represent as indices. NB: possible issues with recapitulating relative
    stereochemistry since the edges in the nx object are unordered.
    :param data: pytorch geometric Data object
    :return: network x object
    """
    G = nx.Graph()

    # atoms
    atom_features = data.x.cpu().numpy()
    num_atoms = atom_features.shape[0]
    for i in range(num_atoms):
        atomic_num_idx, chirality_tag_idx = atom_features[i]
        G.add_node(i, atom_num_idx=atomic_num_idx, chirality_tag_idx=chirality_tag_idx)
        pass

    # bonds
    edge_index = data.edge_index.cpu().numpy()
    edge_attr = data.edge_attr.cpu().numpy()
    num_bonds = edge_index.shape[1]
    for j in range(0, num_bonds, 2):
        begin_idx = int(edge_index[0, j])
        end_idx = int(edge_index[1, j])
        bond_type_idx, bond_dir_idx = edge_attr[j]
        if not G.has_edge(begin_idx, end_idx):
            G.add_edge(begin_idx, end_idx, bond_type_idx=bond_type_idx,
                       bond_dir_idx=bond_dir_idx)

    return G

def nx_to_graph_data_obj_simple(G):
    """
    Converts nx graph to pytorch geometric Data object. Assume node indices
    are numbered from 0 to num_nodes - 1. NB: Uses simplified atom and bond
    features, and represent as indices. NB: possible issues with
    recapitulating relative stereochemistry since the edges in the nx
    object are unordered.
    :param G: nx graph obj
    :return: pytorch geometric Data object
    """
    # atoms
    num_atom_features = 2  # atom type,  chirality tag
    atom_features_list = []
    for _, node in G.nodes(data=True):
        atom_feature = [node['atom_num_idx'], node['chirality_tag_idx']]
        atom_features_list.append(atom_feature)
    x = torch.tensor(np.array(atom_features_list), dtype=torch.long)

    # bonds
    num_bond_features = 2  # bond type, bond direction
    if len(G.edges()) > 0:  # mol has bonds
        edges_list = []
        edge_features_list = []
        for i, j, edge in G.edges(data=True):
            edge_feature = [edge['bond_type_idx'], edge['bond_dir_idx']]
            edges_list.append((i, j))
            edge_features_list.append(edge_feature)
            edges_list.append((j, i))
            edge_features_list.append(edge_feature)

        # data.edge_index: Graph connectivity in COO format with shape [2, num_edges]
        edge_index = torch.tensor(np.array(edges_list).T, dtype=torch.long)

        # data.edge_attr: Edge feature matrix with shape [num_edges, num_edge_features]
        edge_attr = torch.tensor(np.array(edge_features_list),
                                 dtype=torch.long)
    else:   # mol has no bonds
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, num_bond_features), dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    return data

def get_gasteiger_partial_charges(mol, n_iter=12):
    """
    Calculates list of gasteiger partial charges for each atom in mol object.
    :param mol: rdkit mol object
    :param n_iter: number of iterations. Default 12
    :return: list of computed partial charges for each atom.
    """
    Chem.rdPartialCharges.ComputeGasteigerCharges(mol, nIter=n_iter,
                                                  throwOnParamFailure=True)
    partial_charges = [float(a.GetProp('_GasteigerCharge')) for a in
                       mol.GetAtoms()]
    return partial_charges

def create_standardized_mol_id(smiles):
    """

    :param smiles:
    :return: inchi
    """
    if check_smiles_validity(smiles):
        # remove stereochemistry
        smiles = AllChem.MolToSmiles(AllChem.MolFromSmiles(smiles),
                                     isomericSmiles=False)
        mol = AllChem.MolFromSmiles(smiles)
        if mol != None: # to catch weird issue with O=C1O[al]2oc(=O)c3ccc(cn3)c3ccccc3c3cccc(c3)c3ccccc3c3cc(C(F)(F)F)c(cc3o2)-c2ccccc2-c2cccc(c2)-c2ccccc2-c2cccnc21
            if '.' in smiles: # if multiple species, pick largest molecule
                mol_species_list = split_rdkit_mol_obj(mol)
                largest_mol = get_largest_mol(mol_species_list)
                inchi = AllChem.MolToInchi(largest_mol)
            else:
                inchi = AllChem.MolToInchi(mol)
            return inchi
        else:
            return
    else:
        return

class MoleculeDataset(InMemoryDataset):
    def __init__(self,
                 root,
                 #data = None,
                 #slices = None,
                 transform=None,
                 pre_transform=None,
                 pre_filter=None,
                 dataset='zinc250k',
                 empty=False):
        """
        Adapted from qm9.py. Disabled the download functionality
        :param root: directory of the dataset, containing a raw and processed
        dir. The raw dir should contain the file containing the smiles, and the
        processed dir can either empty or a previously processed file
        :param dataset: name of the dataset. Currently only implemented for
        zinc250k, chembl_with_labels, tox21, hiv, bace, bbbp, clintox, esol,
        freesolv, lipophilicity, muv, pcba, sider, toxcast
        :param empty: if True, then will not load any data obj. For
        initializing empty dataset
        """
        self.dataset = dataset
        self.root = root

        super(MoleculeDataset, self).__init__(root, transform, pre_transform,
                                                 pre_filter)
        self.transform, self.pre_transform, self.pre_filter = transform, pre_transform, pre_filter

        if not empty:
            self.data, self.slices = torch.load(self.processed_paths[0])


    def get(self, idx):
        data = Data()
        for key in self._data.keys():
            item, slices = self._data[key], self.slices[key]
            s = list(repeat(slice(None), item.dim()))
            s[data.__cat_dim__(key, item)] = slice(slices[idx],slices[idx + 1])
            data[key] = item[s]
        return data


    @property
    def raw_file_names(self):
        file_name_list = os.listdir(self.raw_dir)
        # assert len(file_name_list) == 1     # currently assume we have a
        # # single raw file
        return file_name_list

    @property
    def processed_file_names(self):
        return 'geometric_data_processed.pt'

    def download(self):
        raise NotImplementedError('Must indicate valid location of raw data. '
                                  'No download allowed')

    def process(self):
        data_smiles_list = []
        data_list = []
        # motif_vocab
   
        if self.dataset == 'zinc_standard_agent':
            n_jobs = 64
            vocab_path = './dataset/zinc_standard_agent/vocab/motif_vocab.txt'
            vocab_list = [smiles.strip("\r\n ") for smiles in open(vocab_path)]
            vocab = Vocab(vocab_list)
            
            input_path = self.raw_paths[0]
            input_df = pd.read_csv(input_path, sep=',', dtype='str')
            smiles_list_origin = list(input_df['smiles'])
            zinc_id_list = list(range(len(smiles_list_origin)))
            
            # separate in trunks
            chunk_size = len(smiles_list_origin) // n_jobs
            smiles_chunks = [smiles_list_origin[i:i + chunk_size] for i in range(0, len(smiles_list_origin), chunk_size)]
            zinc_id_chunks = [zinc_id_list[i:i + chunk_size] for i in range(0, len(zinc_id_list), chunk_size)]

            results = Parallel(n_jobs=n_jobs, backend='multiprocessing')(delayed(process_smiles_chunk)(smiles_chunks[i], zinc_id_chunks[i], vocab, i) 
                                                                         for i in tqdm(range(len(smiles_chunks)), desc="Data preprocessing (parallel)"))
            for data_list_chunk, data_smiles_list_chunk in results:
                data_list.extend(data_list_chunk)
                data_smiles_list.extend(data_smiles_list_chunk)
        elif self.dataset == 'zinc_standard_agent_pagerank':
            n_jobs = 64
            vocab_path = './dataset/zinc_standard_agent_pagerank/vocab/motif_vocab.txt'
            vocab_list = [smiles.strip("\r\n ") for smiles in open(vocab_path)]
            vocab = Vocab(vocab_list)
            
            input_path = self.raw_paths[0]
            input_df = pd.read_csv(input_path, sep=',', dtype='str')
            smiles_list_origin = list(input_df['smiles'])
            zinc_id_list = list(range(len(smiles_list_origin)))
            
            # separate in trunks
            chunk_size = len(smiles_list_origin) // n_jobs
            smiles_chunks = [smiles_list_origin[i:i + chunk_size] for i in range(0, len(smiles_list_origin), chunk_size)]
            zinc_id_chunks = [zinc_id_list[i:i + chunk_size] for i in range(0, len(zinc_id_list), chunk_size)]

            results = Parallel(n_jobs=n_jobs, backend='multiprocessing')(delayed(process_smiles_chunk)(smiles_chunks[i], zinc_id_chunks[i], vocab, i) 
                                                                         for i in tqdm(range(len(smiles_chunks)), desc="Data preprocessing (parallel)"))
            for data_list_chunk, data_smiles_list_chunk in results:
                data_list.extend(data_list_chunk)
                data_smiles_list.extend(data_smiles_list_chunk)
          
        elif self.dataset == 'tox21':
            smiles_list, rdkit_mol_objs, labels = \
                _load_tox21_dataset(self.raw_paths[0], filter=True)
            for i in tqdm(range(len(smiles_list))):
                rdkit_mol = rdkit_mol_objs[i]
                ## convert aromatic bonds to double bonds
                #Chem.SanitizeMol(rdkit_mol,
                                 #sanitizeOps=Chem.SanitizeFlags.SANITIZE_KEKULIZE)
                data = mol_to_graph_data_obj_simple(rdkit_mol)
                # add 0 as react indicator as no reaction route in downstream datasets
                data = create_null_react_indicator(data)
                # manually add mol id
                data.id = torch.tensor([i])  # id here is the index of the mol in
                # the dataset
                data.y = torch.tensor(labels[i, :])
                data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
                data_list.append(data)
                data_smiles_list.append(smiles_list[i])

        elif self.dataset == 'hiv':
            smiles_list, rdkit_mol_objs, labels = \
                _load_hiv_dataset(self.raw_paths[0], filter=True)
            for i in tqdm(range(len(smiles_list))):
                rdkit_mol = rdkit_mol_objs[i]
                # # convert aromatic bonds to double bonds
                # Chem.SanitizeMol(rdkit_mol,
                #                  sanitizeOps=Chem.SanitizeFlags.SANITIZE_KEKULIZE)
                data = mol_to_graph_data_obj_simple(rdkit_mol)
                # add 0 as react indicator as no reaction route in downstream datasets
                data = create_null_react_indicator(data)
                # manually add mol id
                data.id = torch.tensor([i])  # id here is the index of the mol in
                # the dataset
                data.y = torch.tensor([labels[i]])
                data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
                data_list.append(data)
                data_smiles_list.append(smiles_list[i])
        elif self.dataset == 'bace':
            smiles_list, rdkit_mol_objs, folds, labels = \
                _load_bace_dataset(self.raw_paths[0], filter=True)
            for i in tqdm(range(len(smiles_list))):
                rdkit_mol = rdkit_mol_objs[i]
                # # convert aromatic bonds to double bonds
                # Chem.SanitizeMol(rdkit_mol,
                #                  sanitizeOps=Chem.SanitizeFlags.SANITIZE_KEKULIZE)
                data = mol_to_graph_data_obj_simple(rdkit_mol)
                # add 0 as react indicator as no reaction route in downstream datasets
                data = create_null_react_indicator(data)
                # manually add mol id

                data.id = torch.tensor([i])  # id here is the index of the mol in
                # the dataset
                data.y = torch.tensor([labels[i]])
                data.fold = torch.tensor([folds[i]])

                data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)

                data_list.append(data)
                data_smiles_list.append(smiles_list[i])

        elif self.dataset == 'bbbp':
            smiles_list, rdkit_mol_objs, labels = \
                _load_bbbp_dataset(self.raw_paths[0], filter=True)
            for i in tqdm(range(len(smiles_list))):
                rdkit_mol = rdkit_mol_objs[i]
                if rdkit_mol != None:
                    # # convert aromatic bonds to double bonds
                    # Chem.SanitizeMol(rdkit_mol,
                    #                  sanitizeOps=Chem.SanitizeFlags.SANITIZE_KEKULIZE)
                    data = mol_to_graph_data_obj_simple(rdkit_mol)
                    
                    # add 0 as react indicator as no reaction route in downstream datasets
                    data = create_null_react_indicator(data)
                    # manually add mol id
                    data.id = torch.tensor([i])  # id here is the index of the mol in
                    # the dataset
                    data.y = torch.tensor([labels[i]])
                    data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
                    data_list.append(data)
                    data_smiles_list.append(smiles_list[i])

        elif self.dataset == 'clintox':
            smiles_list, rdkit_mol_objs, labels = \
                _load_clintox_dataset(self.raw_paths[0])
            for i in tqdm(range(len(smiles_list))):
                rdkit_mol = rdkit_mol_objs[i]
                if rdkit_mol != None:
                    # # convert aromatic bonds to double bonds
                    # Chem.SanitizeMol(rdkit_mol,
                    #                  sanitizeOps=Chem.SanitizeFlags.SANITIZE_KEKULIZE)
                    data = mol_to_graph_data_obj_simple(rdkit_mol)
                    # add 0 as react indicator as no reaction route in downstream datasets
                    data = create_null_react_indicator(data)
                    # manually add mol id
                    data.id = torch.tensor([i])  # id here is the index of the mol in
                    # the dataset
                    data.y = torch.tensor(labels[i, :])
                    data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
                    data_list.append(data)
                    data_smiles_list.append(smiles_list[i])

        elif self.dataset == 'muv':
            smiles_list, rdkit_mol_objs, labels = \
                _load_muv_dataset(self.raw_paths[0], filter=True)
            for i in tqdm(range(len(smiles_list))):
                rdkit_mol = rdkit_mol_objs[i]
                # # convert aromatic bonds to double bonds
                # Chem.SanitizeMol(rdkit_mol,
                #                  sanitizeOps=Chem.SanitizeFlags.SANITIZE_KEKULIZE)
                data = mol_to_graph_data_obj_simple(rdkit_mol)
                # add 0 as react indicator as no reaction route in downstream datasets
                data = create_null_react_indicator(data)
                # manually add mol id
                data.id = torch.tensor([i])  # id here is the index of the mol in
                # the dataset
                data.y = torch.tensor(labels[i, :])
                data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
                data_list.append(data)
                data_smiles_list.append(smiles_list[i])

        elif self.dataset == 'sider':
            smiles_list, rdkit_mol_objs, labels = \
                _load_sider_dataset(self.raw_paths[0], filter=True)
            for i in tqdm(range(len(smiles_list))):
                rdkit_mol = rdkit_mol_objs[i]
                # # convert aromatic bonds to double bonds
                # Chem.SanitizeMol(rdkit_mol,
                #                  sanitizeOps=Chem.SanitizeFlags.SANITIZE_KEKULIZE)
                data = mol_to_graph_data_obj_simple(rdkit_mol)
                # add 0 as react indicator as no reaction route in downstream datasets
                data = create_null_react_indicator(data)
                # manually add mol id
                data.id = torch.tensor(
                    [i])  # id here is the index of the mol in
                # the dataset
                data.y = torch.tensor(labels[i, :])
                data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
                data_list.append(data)
                data_smiles_list.append(smiles_list[i])
                
        elif self.dataset == 'toxcast':
            smiles_list, rdkit_mol_objs, labels = \
                _load_toxcast_dataset(self.raw_paths[0], filter=True)
            for i in tqdm(range(len(smiles_list))):
                rdkit_mol = rdkit_mol_objs[i]
                if rdkit_mol != None:
                    # # convert aromatic bonds to double bonds
                    # Chem.SanitizeMol(rdkit_mol,
                    #                  sanitizeOps=Chem.SanitizeFlags.SANITIZE_KEKULIZE)
                    data = mol_to_graph_data_obj_simple(rdkit_mol)
                    # manually add mol id
                    data.id = torch.tensor(
                        [i])  # id here is the index of the mol in
                    # the dataset
                    data.y = torch.tensor(labels[i, :])
                    # add 0 as react indicator as no reaction route in downstream datasets
                    data = create_null_react_indicator(data)
                    data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
                    data_list.append(data)
                    data_smiles_list.append(smiles_list[i])


        elif self.dataset == 'esol':
            smiles_list, rdkit_mol_objs, labels = \
                _load_esol_dataset(self.raw_paths[0])
            for i in tqdm(range(len(smiles_list))):
                rdkit_mol = rdkit_mol_objs[i]
                # if rdkit_mol != None:
                data = mol_to_graph_data_obj_simple(rdkit_mol)
                # add 0 as react indicator as no reaction route in downstream datasets
                data = create_null_react_indicator(data)
                # manually add mol id
                data.id = torch.tensor([i])

                # the dataset
                data.y = torch.tensor([labels[i]])
                data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
                data_list.append(data)
                data_smiles_list.append(smiles_list[i])
        elif self.dataset == 'freesolv':
            smiles_list, rdkit_mol_objs, labels = \
                _load_freesolv_dataset(self.raw_paths[0])
            for i in tqdm(range(len(smiles_list))):
                rdkit_mol = rdkit_mol_objs[i]
                data = mol_to_graph_data_obj_simple(rdkit_mol)
                # add 0 as react indicator as no reaction route in downstream datasets
                data = create_null_react_indicator(data)
                # manually add mol id
                data.id = torch.tensor([i])
                # the dataset
                data.y = torch.tensor([labels[i]])
                data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
                data_list.append(data)
                data_smiles_list.append(smiles_list[i])
        elif self.dataset == 'cep':
            smiles_list, rdkit_mol_objs, labels = \
                _load_cep_dataset(self.raw_paths[0])
            for i in tqdm(range(len(smiles_list))):
                rdkit_mol = rdkit_mol_objs[i]
                data = mol_to_graph_data_obj_simple(rdkit_mol)
                # add 0 as react indicator as no reaction route in downstream datasets
                data = create_null_react_indicator(data)
                # manually add mol id
                data.id = torch.tensor([i])
                # the dataset
                data.y = torch.tensor([labels[i]])
                data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
                data_list.append(data)
                data_smiles_list.append(smiles_list[i])
        elif self.dataset == 'malaria':
            smiles_list, rdkit_mol_objs, labels = \
                _load_malaria_dataset(self.raw_paths[0])
            for i in tqdm(range(len(smiles_list))):
                rdkit_mol = rdkit_mol_objs[i]
                data = mol_to_graph_data_obj_simple(rdkit_mol)
                # add 0 as react indicator as no reaction route in downstream datasets
                data = create_null_react_indicator(data)
                # manually add mol id
                data.id = torch.tensor([i])
                # the dataset
                data.y = torch.tensor([labels[i]])
                data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
                data_list.append(data)
                data_smiles_list.append(smiles_list[i])
        
        elif self.dataset == 'lipophilicity':
            smiles_list, rdkit_mol_objs, labels = \
                _load_lipophilicity_dataset(self.raw_paths[0])
            for i in tqdm(range(len(smiles_list))):
                rdkit_mol = rdkit_mol_objs[i]
                data = mol_to_graph_data_obj_simple(rdkit_mol)
                # add 0 as react indicator as no reaction route in downstream datasets
                data = create_null_react_indicator(data)
                # manually add mol id
                data.id = torch.tensor([i])
                # the dataset
                data.y = torch.tensor([labels[i]])
                data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
                data_list.append(data)
                data_smiles_list.append(smiles_list[i])
        elif self.dataset == 'pkis':
            smiles_list, rdkit_mol_objs, labels = \
                _load_pkis_dataset(self.raw_paths[0], ['CLS_EGFR','CLS_KIT','CLS_RET','CLS_LOK','CLS_SLK'], filter=True)
            for i in range(len(smiles_list)):
                print(i)
                rdkit_mol = rdkit_mol_objs[i]
                # # convert aromatic bonds to double bonds
                # Chem.SanitizeMol(rdkit_mol,
                #                  sanitizeOps=Chem.SanitizeFlags.SANITIZE_KEKULIZE)
                data = mol_to_graph_data_obj_simple(rdkit_mol)
                data = create_null_react_indicator(data)
                data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
                # manually add mol id
                data.id = torch.tensor(
                    [i])  # id here is the index of the mol in
                # the dataset
                data.y = torch.tensor(labels[i, :])
                data_list.append(data)
                data_smiles_list.append(smiles_list[i])

        else:
            raise ValueError('Invalid dataset name')

        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]

        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        # write data_smiles_list in processed paths
        data_smiles_series = pd.Series(data_smiles_list)
        data_smiles_series.to_csv(os.path.join(self.processed_dir,
                                               'smiles.csv'), index=False, header=False)

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])


def check_smiles_validity(smiles):
    try:
        m = Chem.MolFromSmiles(smiles)
        if m:
            return True
        else:
            return False
    except:
        return False

def split_rdkit_mol_obj(mol):
    """
    Split rdkit mol object containing multiple species or one species into a
    list of mol objects or a list containing a single object respectively
    :param mol:
    :return:
    """
    smiles = AllChem.MolToSmiles(mol, isomericSmiles=True)
    smiles_list = smiles.split('.')
    mol_species_list = []
    for s in smiles_list:
        if check_smiles_validity(s):
            mol_species_list.append(AllChem.MolFromSmiles(s))
    return mol_species_list

def get_largest_mol(mol_list):
    """
    Given a list of rdkit mol objects, returns mol object containing the
    largest num of atoms. If multiple containing largest num of atoms,
    picks the first one
    :param mol_list:
    :return:
    """
    num_atoms_list = [len(m.GetAtoms()) for m in mol_list]
    largest_mol_idx = num_atoms_list.index(max(num_atoms_list))
    return mol_list[largest_mol_idx]

# dont include the motifs
def process_smiles(rdkit_mol, smiles, index, zinc_id_list):
    # use the customized data class
    data = mol_to_graph_data_obj_simple(rdkit_mol)
    # manually add mol id
    # id = int(zinc_id_list[index].split('ZINC')[1].lstrip('0'))
    id = zinc_id_list[index]
    data.id = torch.tensor([id])
    # id here is zinc id value, stripped of leading zeros

    # add 0 as react indicator as no reaction route in downstream datasets
    data = create_null_react_indicator(data)

    # data.num_atom_in_route = torch.unique(data.route_indicator, return_counts = True)[1]

    # data = process_motif_data_attr(data, smiles, vocab)

    data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
    # data.pi_feature_graph = process_graph_topo_feature(data, filt="hks").unsqueeze(0)
    return data

def process_smiles_motif(rdkit_mol, smiles, index, zinc_id_list, vocab):
    # use the customized data class
    data = mol_to_graph_data_obj_simple(rdkit_mol)
    # manually add mol id
    # id = int(zinc_id_list[index].split('ZINC')[1].lstrip('0'))
    id = zinc_id_list[index]
    data.id = torch.tensor([id])
    # id here is zinc id value, stripped of leading zeros

    # add 0 as react indicator as no reaction route in downstream datasets
    data = create_null_react_indicator(data)

    # data.num_atom_in_route = torch.unique(data.route_indicator, return_counts = True)[1]

    data = process_motif_data_attr(data, smiles, vocab)

    data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
    # data.pi_feature_graph = process_graph_topo_feature(data, filt="hks").unsqueeze(0)
    return data

def process_smiles_motif_guacamol(rdkit_mol, smiles, index, zinc_id_list, vocab):
    # use the customized data class
    data = mol_to_graph_data_obj_simple(rdkit_mol)
    # manually add mol id
    id = zinc_id_list[index]
    data.id = torch.tensor([id])
    # id here is zinc id value, stripped of leading zeros

    # add 0 as react indicator as no reaction route in downstream datasets
    data = create_null_react_indicator(data)

    # data.num_atom_in_route = torch.unique(data.route_indicator, return_counts = True)[1]

    data = process_motif_data_attr(data, smiles, vocab)

    data = compute_posenc_stats(data=data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)

    return data


# Plan C: Create a multi-graph to add the reactants
def process_smiles_route_new_C(mol_reactant_dict, rdkit_mol, smiles, index, vocab):
    # might need to solve the compatibility before the motif_masking part
    product_data = mol_to_graph_data_obj_simple(rdkit_mol)
    all_routes_data_list = []
    routes_smiles = mol_reactant_dict[smiles]
    id = index

    if mol_reactant_dict[smiles] != []:
        for route_smiles in routes_smiles:
            route_data_list = [product_data]
            for reactant_smiles in route_smiles:
                reactant_mol = AllChem.MolFromSmiles(reactant_smiles)
                if reactant_mol is not None:
                    reactant_data = mol_to_graph_data_obj_simple(reactant_mol)
                    route_data_list.append(reactant_data)
            route_data = MultiData.from_data_list(route_data_list)
            route_data.react_indicator = route_data.indicator
            del route_data.indicator

            route_data.id = torch.tensor([id])
            route_data = process_motif_data_attr(route_data, smiles, vocab)

            route_data = compute_posenc_stats(data=route_data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)

            all_routes_data_list.append(route_data) # may change to the one in BatchMasking
    else:
        route_data_list = [product_data]
        route_data = MultiData.from_data_list(route_data_list)
        route_data.react_indicator = route_data.indicator
        del route_data.indicator

        route_data.id = torch.tensor([id])
        route_data = process_motif_data_attr(route_data, smiles, vocab)
        route_data = compute_posenc_stats(data=route_data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
        all_routes_data_list.append(route_data) # may change to the one in BatchMasking


    return all_routes_data_list

# Plan D: Create a multi-graph to add the reactants, use concatenated smiles to create motif correspondence
def process_smiles_route_new_D(mol_reactant_dict, rdkit_mol, smiles, index, vocab):
    # might need to solve the compatibility before the motif_masking part
    product_data = mol_to_graph_data_obj_simple(rdkit_mol)
    all_routes_data_list = []
    routes_smiles_list = mol_reactant_dict[smiles]
    id = index

    if mol_reactant_dict[smiles] != []:
        for route_smiles_list in routes_smiles_list:
            route_data_list = [product_data]
            
            route_smiles = smiles

            for reactant_smiles in route_smiles_list:
                reactant_mol = AllChem.MolFromSmiles(reactant_smiles)
                route_smiles = route_smiles + '.' +reactant_smiles
                if reactant_mol is not None:
                    reactant_data = mol_to_graph_data_obj_simple(reactant_mol)
                    route_data_list.append(reactant_data)
            route_data = MultiData.from_data_list(route_data_list)
            route_data.react_indicator = route_data.indicator
            del route_data.indicator

            route_data.id = torch.tensor([id])
            
            route_data = process_motif_data_attr(route_data, route_smiles, vocab)
            if route_data == 0:
                print("Found one missing motif")
                continue

            route_data = compute_posenc_stats(data=route_data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
            # route_data.pi_feature_graph = process_graph_topo_feature(route_data, filt="hks").unsqueeze(0)
            all_routes_data_list.append(route_data) # may change to the one in BatchMasking
    else:
        route_data_list = [product_data]
        route_data = MultiData.from_data_list(route_data_list)
        route_data.react_indicator = route_data.indicator
        del route_data.indicator

        route_data.id = torch.tensor([id])
        route_data = process_motif_data_attr(route_data, smiles, vocab)
        route_data = compute_posenc_stats(data=route_data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
        # data.pi_feature = process_motif_topo_feature(data, motif_smiles_list, filt="hks")
        # route_data.pi_feature_graph = process_graph_topo_feature(route_data, filt="hks").unsqueeze(0)
        all_routes_data_list.append(route_data) # may change to the one in BatchMasking


    return all_routes_data_list

# Plan E: Create a multi-graph in downstream dataset
def process_smiles_route_new_E(mol_reactant_dict, rdkit_mol, smiles, index, y=0,fold=0):
    # might need to solve the compatibility before the motif_masking part
    product_data = mol_to_graph_data_obj_simple(rdkit_mol)
    all_routes_data_list = []
    routes_smiles_list = mol_reactant_dict[smiles]
    id = index

    if mol_reactant_dict[smiles] != []:
        for route_smiles_list in routes_smiles_list:
            route_data_list = [product_data]
            
            route_smiles = smiles

            for reactant_smiles in route_smiles_list:
                reactant_mol = AllChem.MolFromSmiles(reactant_smiles)
                route_smiles = route_smiles + '.' +reactant_smiles
                if reactant_mol is not None:
                    reactant_data = mol_to_graph_data_obj_simple(reactant_mol)
                    route_data_list.append(reactant_data)
            route_data = MultiData.from_data_list(route_data_list)
            route_data.react_indicator = route_data.indicator
            del route_data.indicator

            route_data.id = torch.tensor([id])
            
            if route_data == 0:
                print("Found one missing motif")
                continue

            route_data = compute_posenc_stats(data=route_data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
            route_data.y = y
            route_data.fold = fold

            all_routes_data_list.append(route_data) # may change to the one in BatchMasking
    else:
        route_data_list = [product_data]
        route_data = MultiData.from_data_list(route_data_list)
        route_data.react_indicator = route_data.indicator
        del route_data.indicator

        route_data.id = torch.tensor([id])
        route_data = compute_posenc_stats(data=route_data, pe_types=['LapPE','RWSE'], is_undirected=True,cfg = cfg)
        route_data.y = y
        route_data.fold = fold
        all_routes_data_list.append(route_data) # may change to the one in BatchMasking


    return all_routes_data_list

def process_motif_topo_feature(data, motif_smiles_list, filt = "degree"):
    pi_feature_list = []
    for i, motif_smiles in enumerate(motif_smiles_list):
        remove_node_indices = data.motifs[data.motif_indicators==i]
        node_mask = torch.ones(data.num_nodes,dtype=torch.bool)
        node_mask[remove_node_indices] = False

        new_x = data.x[node_mask]

        edge_mask = node_mask[data.edge_index[0]] & node_mask[data.edge_index[1]]
        new_edge_index = data.edge_index[:,edge_mask]   

        mapping = torch.full((data.num_nodes,), -1, dtype=torch.long)
        mapping[node_mask] = torch.arange(node_mask.sum())
        new_edge_index = mapping[new_edge_index]

        new_data = Data(x=new_x, edge_index=new_edge_index, y=data.y, edge_attr=data.edge_attr)
        g_nx_motif = to_networkx(new_data, to_undirected=True, node_attrs=['x'], edge_attrs=['edge_attr'])
        pi_feature_motif = torch.from_numpy(compute_persistence_image(g_nx_motif, filt)).float()
        pi_feature_list.append(pi_feature_motif)
    stacked_pi_feature = torch.stack(pi_feature_list)
    return stacked_pi_feature


def process_graph_topo_feature(data, filt = "degree"):
    g_nx_graph = to_networkx(data, to_undirected=True, node_attrs=['x'], edge_attrs=['edge_attr'])
    pi_feature_graph = torch.from_numpy(compute_persistence_image(g_nx_graph, filt)).float()
    return pi_feature_graph


def _load_tox21_dataset(input_path, filter = False):
    """

    :param input_path:
    :return: list of smiles, list of rdkit mol obj, np.array containing the
    labels
    """
    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['smiles']
    tasks = ['NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD',
       'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53']
    labels = input_df[tasks]
    if filter:
        indices = np.load("controlled_indices/tox21_controlled_indices.npy", allow_pickle=True)
        smiles_list = smiles_list.iloc[indices].reset_index(drop=True)
        labels = labels.iloc[indices].reset_index(drop=True)
        print(f"Filtered Tox21 dataset to size {len(smiles_list)}")
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]

    # convert 0 to -1
    labels = labels.replace(0, -1)
    # convert nan to 0
    labels = labels.fillna(0)
    assert len(smiles_list) == len(rdkit_mol_objs_list)
    assert len(smiles_list) == len(labels)
    return smiles_list, rdkit_mol_objs_list, labels.values

def _load_hiv_dataset(input_path, filter = False):
    """
    :param input_path:
    :return: list of smiles, list of rdkit mol obj, np.array containing the
    labels
    """
    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['smiles']
    labels = input_df['HIV_active']
    if filter:
        indices = np.load("controlled_indices/hiv_controlled_indices.npy", allow_pickle=True)
        smiles_list = smiles_list[indices].reset_index(drop=True)
        labels = labels[indices].reset_index(drop=True)
        print(f"Filtered HIV dataset to size {len(smiles_list)}")
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]
    # convert 0 to -1
    labels = labels.replace(0, -1)
    # there are no nans
    assert len(smiles_list) == len(rdkit_mol_objs_list)
    assert len(smiles_list) == len(labels)
    return smiles_list, rdkit_mol_objs_list, labels.values


############################################### import from TDC #########################
from tdc.benchmark_group import admet_group

def _load_tdc_dataset(name):
    """
    :param name: 'pgp_broccatelli'
    :return: list of smiles, list of rdkit mol obj, np.array containing the
    labels
    """
    group = admet_group(path = 'data_tdc/')
    benchmark = group.get(name)
    train_val, test = benchmark['train_val'], benchmark['test']
    input_df = pd.concat([train_val, test], ignore_index=True)
    smiles_list = input_df['Drug']
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]
    labels = input_df['Y']
    # convert 0 to -1
    labels = labels.replace(0, -1)
    # there are no nans
    assert len(smiles_list) == len(rdkit_mol_objs_list)
    assert len(smiles_list) == len(labels)
    return smiles_list, rdkit_mol_objs_list, labels.values

####################################################################################

def _load_bace_dataset(input_path, filter = False):
    """

    :param input_path:
    :return: list of smiles, list of rdkit mol obj, np.array
    containing indices for each of the 3 folds, np.array containing the
    labels
    """
    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['mol']
    labels = input_df['Class']
    folds = input_df['Model']
    if filter:
        indices = np.load("controlled_indices/bace_controlled_indices.npy", allow_pickle=True)
        smiles_list = smiles_list[indices].reset_index(drop=True)
        labels = labels[indices].reset_index(drop=True)
        folds = folds[indices].reset_index(drop=True)
        print(f"Filtered BACE dataset to size {len(smiles_list)}")
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]

    # convert 0 to -1
    labels = labels.replace(0, -1)
    # there are no nans
    folds = folds.replace('Train', 0)   # 0 -> train
    folds = folds.replace('Valid', 1)   # 1 -> valid
    folds = folds.replace('Test', 2)    # 2 -> test
    assert len(smiles_list) == len(rdkit_mol_objs_list)
    assert len(smiles_list) == len(labels)
    assert len(smiles_list) == len(folds)
    return smiles_list, rdkit_mol_objs_list, folds.values, labels.values

def _load_bbbp_dataset(input_path, filter = False):
    """

    :param input_path:
    :return: list of smiles, list of rdkit mol obj, np.array containing the
    labels
    """
    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['smiles']
    labels = input_df['p_np']
    if filter:
        indices = np.load("controlled_indices/bbbp_controlled_indices.npy", allow_pickle=True)
        smiles_list = smiles_list[indices].reset_index(drop=True)
        labels = labels[indices].reset_index(drop=True)
        print(f"Filtered BBBP dataset to size {len(smiles_list)}")
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]

    preprocessed_rdkit_mol_objs_list = [m if m != None else None for m in
                                                          rdkit_mol_objs_list]
    preprocessed_smiles_list = [AllChem.MolToSmiles(m) if m != None else
                                None for m in preprocessed_rdkit_mol_objs_list]
    # convert 0 to -1
    labels = labels.replace(0, -1)
    # there are no nans
    assert len(smiles_list) == len(preprocessed_rdkit_mol_objs_list)
    assert len(smiles_list) == len(preprocessed_smiles_list)
    assert len(smiles_list) == len(labels)
    return preprocessed_smiles_list, preprocessed_rdkit_mol_objs_list, \
           labels.values

def _load_clintox_dataset(input_path):
    """

    :param input_path:
    :return: list of smiles, list of rdkit mol obj, np.array containing the
    labels
    """
    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['smiles']
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]

    preprocessed_rdkit_mol_objs_list = [m if m != None else None for m in
                                        rdkit_mol_objs_list]
    preprocessed_smiles_list = [AllChem.MolToSmiles(m) if m != None else
                                None for m in preprocessed_rdkit_mol_objs_list]
    tasks = ['FDA_APPROVED', 'CT_TOX']
    labels = input_df[tasks]
    # convert 0 to -1
    labels = labels.replace(0, -1)
    # there are no nans
    assert len(smiles_list) == len(preprocessed_rdkit_mol_objs_list)
    assert len(smiles_list) == len(preprocessed_smiles_list)
    assert len(smiles_list) == len(labels)
    return preprocessed_smiles_list, preprocessed_rdkit_mol_objs_list, \
           labels.values


def _load_muv_dataset(input_path, filter = False):
    """

    :param input_path:
    :return: list of smiles, list of rdkit mol obj, np.array containing the
    labels
    """
    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['smiles']
    tasks = ['MUV-466', 'MUV-548', 'MUV-600', 'MUV-644', 'MUV-652', 'MUV-689',
       'MUV-692', 'MUV-712', 'MUV-713', 'MUV-733', 'MUV-737', 'MUV-810',
       'MUV-832', 'MUV-846', 'MUV-852', 'MUV-858', 'MUV-859']
    labels = input_df[tasks]
    if filter:
        indices = np.load("controlled_indices/muv_controlled_indices.npy", allow_pickle=True)
        smiles_list = smiles_list.iloc[indices].reset_index(drop=True)
        labels = labels.iloc[indices].reset_index(drop=True)
        print(f"Filtered MUV dataset to size {len(smiles_list)}")
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]

    # convert 0 to -1
    labels = labels.replace(0, -1)
    # convert nan to 0
    labels = labels.fillna(0)
    assert len(smiles_list) == len(rdkit_mol_objs_list)
    assert len(smiles_list) == len(labels)
    return smiles_list, rdkit_mol_objs_list, labels.values

def _load_sider_dataset(input_path, filter = False):
    """

    :param input_path:
    :return: list of smiles, list of rdkit mol obj, np.array containing the
    labels
    """
    input_df = pd.read_csv(input_path, sep=',')
    smiles_list_raw = input_df['smiles']
    tasks = ['Hepatobiliary disorders',
       'Metabolism and nutrition disorders', 'Product issues', 'Eye disorders',
       'Investigations', 'Musculoskeletal and connective tissue disorders',
       'Gastrointestinal disorders', 'Social circumstances',
       'Immune system disorders', 'Reproductive system and breast disorders',
       'Neoplasms benign, malignant and unspecified (incl cysts and polyps)',
       'General disorders and administration site conditions',
       'Endocrine disorders', 'Surgical and medical procedures',
       'Vascular disorders', 'Blood and lymphatic system disorders',
       'Skin and subcutaneous tissue disorders',
       'Congenital, familial and genetic disorders',
       'Infections and infestations',
       'Respiratory, thoracic and mediastinal disorders',
       'Psychiatric disorders', 'Renal and urinary disorders',
       'Pregnancy, puerperium and perinatal conditions',
       'Ear and labyrinth disorders', 'Cardiac disorders',
       'Nervous system disorders',
       'Injury, poisoning and procedural complications']
    labels = input_df.loc[indices, tasks]
    if filter:
        indices = np.load("controlled_indices/sider_controlled_indices.npy", allow_pickle=True)
        smiles_list_raw = smiles_list_raw.iloc[indices].reset_index(drop=True)
        labels = labels.iloc[indices].reset_index(drop=True)
        print(f"Filtered SIDER dataset to size {len(smiles_list_raw)}")
    smiles_list = []
    indices = []

    for i, s in enumerate(smiles_list_raw):
        # if "." in s:
        #     continue
        mol = AllChem.MolFromSmiles(s)
        if mol is not None:# and mol.GetNumAtoms() > 5 and mol.GetNumAtoms() <= 100:
            smiles_list.append(s)
            indices.append(i)

    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]



    # labels = input_df[tasks]
    # convert 0 to -1
    labels = labels.replace(0, -1)
    assert len(smiles_list) == len(rdkit_mol_objs_list)
    assert len(smiles_list) == len(labels)
    return smiles_list, rdkit_mol_objs_list, labels.values

def _load_toxcast_dataset(input_path, filter = False):
    """

    :param input_path:
    :return: list of smiles, list of rdkit mol obj, np.array containing the
    labels
    """
    # NB: some examples have multiple species, some example smiles are invalid
    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['smiles']
    tasks = list(input_df.columns)[1:]
    labels = input_df[tasks]
    if filter:
        indices = np.load("controlled_indices/toxcast_controlled_indices.npy", allow_pickle=True)
        smiles_list = smiles_list.iloc[indices].reset_index(drop=True)
        labels = labels.iloc[indices].reset_index(drop=True)
        print(f"Filtered ToxCast dataset to size {len(smiles_list)}")
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]
    # Some smiles could not be successfully converted
    # to rdkit mol object so them to None
    preprocessed_rdkit_mol_objs_list = [m if m != None else None for m in
                                        rdkit_mol_objs_list]
    preprocessed_smiles_list = [AllChem.MolToSmiles(m) if m != None else
                                None for m in preprocessed_rdkit_mol_objs_list]

    # convert 0 to -1
    labels = labels.replace(0, -1)
    # convert nan to 0
    labels = labels.fillna(0)
    assert len(smiles_list) == len(preprocessed_rdkit_mol_objs_list)
    assert len(smiles_list) == len(preprocessed_smiles_list)
    assert len(smiles_list) == len(labels)
    return preprocessed_smiles_list, preprocessed_rdkit_mol_objs_list, \
           labels.values


def _load_esol_dataset(input_path):
    # NB: some examples have multiple species
    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['smiles']
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]
    labels = input_df['measured log solubility in mols per litre']
    assert len(smiles_list) == len(rdkit_mol_objs_list)
    assert len(smiles_list) == len(labels)
    return smiles_list, rdkit_mol_objs_list, labels.values


# input_path = 'dataset/esol/raw/delaney-processed.csv'
# smiles_list, rdkit_mol_objs_list, labels = _load_esol_dataset(input_path)

def _load_freesolv_dataset(input_path):

    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['smiles']
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]
    labels = input_df['expt']
    assert len(smiles_list) == len(rdkit_mol_objs_list)
    assert len(smiles_list) == len(labels)
    return smiles_list, rdkit_mol_objs_list, labels.values

def _load_cep_dataset(input_path):

    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['smiles']
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]
    labels = input_df['PCE']
    assert len(smiles_list) == len(rdkit_mol_objs_list)
    assert len(smiles_list) == len(labels)
    return smiles_list, rdkit_mol_objs_list, labels.values

def _load_malaria_dataset(input_path):

    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['smiles']
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]
    labels = input_df['activity']
    assert len(smiles_list) == len(rdkit_mol_objs_list)
    assert len(smiles_list) == len(labels)
    return smiles_list, rdkit_mol_objs_list, labels.values



def _load_lipophilicity_dataset(input_path):

    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['smiles']
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]
    labels = input_df['exp']
    assert len(smiles_list) == len(rdkit_mol_objs_list)
    assert len(smiles_list) == len(labels)
    return smiles_list, rdkit_mol_objs_list, labels.values


def _load_pkis_dataset(input_path, tasks, filter = False):
    # task from CLS_EGFR,CLS_KIT,CLS_RET,CLS_LOK,CLS_SLK
    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['smiles']
    labels = input_df[tasks]
    if filter:
        indices = np.load("controlled_indices/pkis_controlled_indices.npy", allow_pickle=True)
        smiles_list = smiles_list.iloc[indices].reset_index(drop=True)
        labels = labels.iloc[indices].reset_index(drop=True)
        print(f"Filtered PKIS dataset to size {len(smiles_list)}")
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]
    # convert 0 to -1
    labels = labels.replace(0,-1)
    # convert nan to 0
    labels = labels.fillna(0)
    assert len(smiles_list) == len(rdkit_mol_objs_list)
    assert len(smiles_list) == len(labels)
    return smiles_list, rdkit_mol_objs_list, labels.values

def _load_adme_mcsm_dataset(input_path):
    """

    :param input_path:
    :return: list of smiles, list of rdkit mol obj, np.array containing the
    labels (regression task)
    """
    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['MOL_smiles']
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]
    tasks = ["LOG_HLM_CLint", "LOG_RLM_CLint"]
    labels = input_df[tasks]
    assert len(smiles_list) == len(rdkit_mol_objs_list)
    assert len(smiles_list) == len(labels)
    return smiles_list, rdkit_mol_objs_list, labels.values

def _load_adme_sol_dataset(input_path):
    """
    :param input_path:
    :return: list of smiles, list of rdkit mol obj, np.array containing the
    labels (regression task)
    """
    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['MOL_smiles']
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]
    tasks = ["LOG_SOLUBILITY"]
    labels = input_df[tasks]
    assert len(smiles_list) == len(rdkit_mol_objs_list)
    assert len(smiles_list) == len(labels)
    return smiles_list, rdkit_mol_objs_list, labels.values

def _load_adme_ppb_dataset(input_path):
    """
    :param input_path:
    :return: list of smiles, list of rdkit mol obj, np.array containing the
    labels (regression task)
    """
    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['MOL_smiles']
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]
    tasks = ["LOG_HPPB", "LOG_RPPB"]
    labels = input_df[tasks]
    assert len(smiles_list) == len(rdkit_mol_objs_list)
    assert len(smiles_list) == len(labels)
    return smiles_list, rdkit_mol_objs_list, labels.values

def _load_adme_perm_dataset(input_path):
    """
    :param input_path:
    :return: list of smiles, list of rdkit mol obj, np.array containing the
    labels (regression task)
    """
    input_df = pd.read_csv(input_path, sep=',')
    smiles_list = input_df['MOL_smiles']
    rdkit_mol_objs_list = [AllChem.MolFromSmiles(s) for s in smiles_list]
    tasks = ["LOG_MDR1-MDCK_ER"]
    labels = input_df[tasks]
    assert len(smiles_list) == len(rdkit_mol_objs_list)
    assert len(smiles_list) == len(labels)
    return smiles_list, rdkit_mol_objs_list, labels.values

def compute_pagerank(mol_tree):
    """
    Compute the PageRank score for each node in the MolTree object.
    :param mol_tree: MolTree object
    :return: dictionary {node_id: pagerank_score}
    Examples:
    >>> mol_tree = MolTree("CCO") 
    >>> pagerank_scores = compute_pagerank(mol_tree)

    >>> for nid, score in pagerank_scores.items():
        print(f"Node {nid}: PageRank Score = {score}")
    """
    G = nx.Graph()

    # Adding nodes
    for node in mol_tree.nodes:
        G.add_node(node.nid)

    # Adding edges
    for node in mol_tree.nodes:
        for neighbor in node.neighbors:
            G.add_edge(node.nid, neighbor.nid)

    # Compute PageRank scores based on G
    pagerank_scores = nx.pagerank(G)

    return pagerank_scores

def process_motif_data_attr(data, smiles, vocab):
    # motif of s
    try:
        tree = MolTree(smiles)
        if tree.ignore_tree:
            return 0
        motif_edge_index_list = []

        # Compute pagerank scores ({nid: score}) of the motif tree
        pagerank_scores = compute_pagerank(tree)

        for motif in tree.nodes:
            for neighbor in motif.neighbors:
                motif_edge_index_list.append([motif.nid - 1, neighbor.nid - 1])
        
        motif_edge_index = torch.tensor(motif_edge_index_list, dtype=torch.long).t().contiguous()
        data.motif_edge_index = motif_edge_index
        sorted_nodes = sorted(tree.nodes, key = lambda node:node.nid)

        motif_node_index_list = [node.clique for node in sorted_nodes] 
        motif_smiles_list = [node.smiles for node in sorted_nodes]

        motif_labels = torch.tensor([vocab.get_index(smiles) for smiles in motif_smiles_list])
        data.motif_labels = motif_labels
                    
        node_indices = []
        motif_indicators = []
        for motif_indicator, node_index in enumerate(motif_node_index_list):
            for index in node_index:
                node_indices.append(index)
                motif_indicators.append(motif_indicator)

        data.motifs = torch.tensor(node_indices)
        data.motif_indicators = torch.tensor(motif_indicators)

        num_motifs = len(motif_node_index_list)
        motif_index = list(range(num_motifs))
        data.motif_index = torch.tensor(motif_index)
        data.pagerank_scores = torch.tensor([pagerank_scores[i+1] for i in motif_index])
        # add the contextual motif PI feature
        # data.pi_feature = process_motif_topo_feature(data, motif_smiles_list, filt="hks")
    except Exception as e:
        print("Errors happened")
        return 0
    return data

# process_motif_topo_feature(data, motif_smiles_list)

def process_motif_data_attr_topo(data, smiles, vocab):
    # motif of s
    try:
        tree = MolTree(smiles)
        if tree.ignore_tree:
            return 0
        motif_edge_index_list = []

        for motif in tree.nodes:
            for neighbor in motif.neighbors:
                motif_edge_index_list.append([motif.nid - 1, neighbor.nid - 1])
        
        motif_edge_index = torch.tensor(motif_edge_index_list, dtype=torch.long).t().contiguous()
        data.motif_edge_index = motif_edge_index
        sorted_nodes = sorted(tree.nodes, key = lambda node:node.nid)

        motif_node_index_list = [node.clique for node in sorted_nodes] 
        motif_smiles_list = [node.smiles for node in sorted_nodes]

        motif_labels = torch.tensor([vocab.get_index(smiles) for smiles in motif_smiles_list])
        data.motif_labels = motif_labels
        # data.motif_smiles = motif_smiles_list
                    
        node_indices = []
        motif_indicators = []
        for motif_indicator, node_index in enumerate(motif_node_index_list):
            for index in node_index:
                node_indices.append(index)
                motif_indicators.append(motif_indicator)

        data.motifs = torch.tensor(node_indices)
        data.motif_indicators = torch.tensor(motif_indicators)

        num_motifs = len(motif_node_index_list)
        motif_index = list(range(num_motifs))
        data.motif_index = torch.tensor(motif_index)
        
        # compute persistence image for each motif
        data.pi_feature = process_motif_topo_feature(data, motif_smiles_list, filt="hks")
        # data.pi_feature_graph = process_graph_topo_feature(data, filt="hks").unsqueeze(0)
    except Exception as e:
        print("Errors happened")
        return 0
    return data


def create_prod_react_motif_index(data, no_react=False, prod_ratio=0.5):
    if no_react:
        num_motifs = int(data.motif_index.max()) + 1
        data.product_motif_indices = torch.tensor(compute_random_index(range(num_motifs), prod_ratio))

    else:
        product_atom_index = torch.where(data.react_indicator==0)[0]
        motifs_finder = torch.zeros_like(data.motifs)

        for i in product_atom_index:
            motifs_finder[torch.where(data.motifs==i)[0]] = i
        
        product_motif_atom_idx = torch.where(data.motifs==motifs_finder)[0]
        data.product_motif_indices = torch.unique(data.motif_indicators[product_motif_atom_idx])
    reactant_motif_mask = ~torch.isin(data.motif_index, data.product_motif_indices)
    data.reactant_motif_indices = data.motif_index[reactant_motif_mask]
    return data

def create_null_react_indicator(data):
    # add 0 as react indicator as no reaction route in downstream datasets
    route_data_list = [data]
    route_data = MultiData.from_data_list(route_data_list)
    route_data.react_indicator = route_data.indicator
    del route_data.indicator
    return route_data


class MultiData(Data):
    def __init__(self, **kwargs):
        super(MultiData, self).__init__(**kwargs)

    @staticmethod
    def from_data_list(data_list):
        r"""Constructs a multigraph object from a python list holding
        :class:`torch_geometric.data.Data` objects.
        The assignment vector :obj:`batch` is created on the fly."""
        keys = [set(data.keys()) for data in data_list]
        keys = list(set.union(*keys))
        # assert 'batch' not in keys
        multi_data = MultiData()

        for key in keys:
            multi_data[key] = []
        multi_data.indicator = []

        cumsum_node = 0

        for i, data in enumerate(data_list):
            num_nodes = data.x.size(0)
            multi_data.indicator.append(torch.full((num_nodes, ), i, dtype=torch.long))

            # summand for updating motif indices
            for key in data.keys():
                item = data[key]
                # added motifs option here
                if key in ['edge_index']:
                    item = item + cumsum_node
                multi_data[key].append(item)

            cumsum_node += num_nodes

        for key in keys:
            multi_data[key] = torch.cat(
                multi_data[key], dim=data_list[0].__cat_dim__(key, multi_data[key][0]))
            
        multi_data.indicator = torch.cat(multi_data.indicator, dim=-1)

        multi_data = multi_data.contiguous()
        return multi_data
    
def compute_random_index(list_of_index, mask_rate):
    sample_size = int(len(list_of_index) * mask_rate + 1)
    masked_indices = random.sample(list_of_index, sample_size)
    return masked_indices
# test MoleculeDataset object
if __name__ == "__main__":
    pass

