import torch
import random
from rdkit.Chem import AllChem


from GraphGPS.graphgps.masking.custom_dataset import MoleculeDataset
import time
from collections import defaultdict
from torch_geometric.utils import scatter

def check_same_molecules(s1, s2):
    mol1 = AllChem.MolFromSmiles(s1)
    mol2 = AllChem.MolFromSmiles(s2)
    return AllChem.MolToInchi(mol1) == AllChem.MolToInchi(mol2)


class NegativeEdge:
    def __init__(self):
        """
        Randomly sample negative edges
        """
        pass

    def __call__(self, data):
        num_nodes = data.num_nodes
        num_edges = data.num_edges

        edge_set = set([str(data.edge_index[0, i].cpu().item()) + "," + str(
            data.edge_index[1, i].cpu().item()) for i in
                        range(data.edge_index.shape[1])])

        redandunt_sample = torch.randint(0, num_nodes, (2, 5 * num_edges))
        sampled_ind = []
        sampled_edge_set = set([])
        for i in range(5 * num_edges):
            node1 = redandunt_sample[0, i].cpu().item()
            node2 = redandunt_sample[1, i].cpu().item()
            edge_str = str(node1) + "," + str(node2)
            if not edge_str in edge_set and not edge_str in sampled_edge_set and not node1 == node2:
                sampled_edge_set.add(edge_str)
                sampled_ind.append(i)
            if len(sampled_ind) == num_edges / 2:
                break

        data.negative_edge_index = redandunt_sample[:, sampled_ind]

        return data



# TODO(Bowen): more unittests
# key of modification
class MaskAtom:
    def __init__(self, num_atom_type, num_edge_type, mask_atom_rate, mask_edge=True):
        """
        Randomly masks an atom, and optionally masks edges connecting to it.
        The mask atom type index is num_possible_atom_type
        The mask edge type index in num_possible_edge_type
        :param num_atom_type: total number of types of atoms
        :param num_edge_type: total number of types of chemical bonds
        :param mask_atom_rate: % of atoms to be masked
        :param mask_edge: If True, also mask the edges that connect to the
        masked atoms
        """
        self.num_atom_type = num_atom_type
        self.num_edge_type = num_edge_type
        self.mask_atom_rate = mask_atom_rate
        self.mask_edge = mask_edge

    def __call__(self, data, masked_atom_indices=None, mask_product=False, k_hot=None):
        """

        :param data: pytorch geometric data object. Assume that the edge
        ordering is the default pytorch geometric ordering, where the two
        directions of a single edge occur in pairs.
        Eg. data.edge_index = tensor([[0, 1, 1, 2, 2, 3],
                                     [1, 0, 2, 1, 3, 2]])
        :param masked_atom_indices: If None, then randomly samples num_atoms
        * mask rate number of atom indices
        Otherwise a list of atom idx that sets the atoms to be masked (for
        debugging only)
        :return: None, Creates new attributes in original data object:
        data.mask_node_idx
        data.mask_node_label
        data.mask_edge_idx
        data.mask_edge_label
        """
        if mask_product:
            product_atom = torch.where(data.react_indicator==0)[0]
            num_atom = product_atom.size(0)
            masked_relative_indices = compute_random_index(range(num_atom), self.mask_atom_rate)
            masked_atom_indices = product_atom[masked_relative_indices]
        elif not mask_product and masked_atom_indices is None:
            num_atom = data.x.size()[0]
            masked_atom_indices = compute_random_index(range(num_atom), self.mask_atom_rate)

        # create mask node label by copying atom feature of mask atom
        data.mask_node_label = data.x[masked_atom_indices]

        if torch.is_tensor(masked_atom_indices):
            data.masked_atom_indices = masked_atom_indices.clone().detach()
        else:
            data.masked_atom_indices = torch.tensor(masked_atom_indices)

        # modify the original node feature of the masked node
        # if k_hot is not None:
        #     data.x[:,0] = data.x[:,0]*(1-k_hot) + self.num_atom_type*k_hot
        #     data.x[:,1] = data.x[:,1]*(1-k_hot) + 0*k_hot
        # else:
        data.x[masked_atom_indices,0] = self.num_atom_type
        data.x[masked_atom_indices,1] = 0 # chirality
        # data.x[masked_atom_indices,2] = 7 # hybridization
        # # data.x[masked_atom_indices,3] = 9 # numH
        # # data.x[masked_atom_indices,4] = 7 # implicit valence
        # # data.x[masked_atom_indices,5] = 11 # degree
        # data.x[masked_atom_indices,3] = 11 # formal charge 6

        if self.mask_edge:
            # create mask edge labels by copying edge features of edges that are bonded to
            # mask atoms
            connected_edge_indices = []
            for bond_idx, (u, v) in enumerate(data.edge_index.cpu().numpy().T):
                for atom_idx in masked_atom_indices:
                    if atom_idx in set((u, v)) and \
                        bond_idx not in connected_edge_indices:
                        connected_edge_indices.append(bond_idx)

            if len(connected_edge_indices) > 0:
                # create mask edge labels by copying bond features of the bonds connected to
                # the mask atoms
                mask_edge_labels_list = []
                for bond_idx in connected_edge_indices[::2]: # because the
                    # edge ordering is such that two directions of a single
                    # edge occur in pairs, so to get the unique undirected
                    # edge indices, we take every 2nd edge index from list
                    mask_edge_labels_list.append(
                        data.edge_attr[bond_idx].view(1, -1))

                data.mask_edge_label = torch.cat(mask_edge_labels_list, dim=0)
                # modify the original bond features of the bonds connected to the mask atoms
                for bond_idx in connected_edge_indices:
                    data.edge_attr[bond_idx] = torch.tensor(
                        [self.num_edge_type, 0])

                data.connected_edge_indices = torch.tensor(
                    connected_edge_indices[::2])
            else:
                data.mask_edge_label = torch.empty((0, 2)).to(torch.int64)
                data.connected_edge_indices = torch.tensor(connected_edge_indices).to(torch.int64)

        return data

    def __repr__(self):
        return '{}(num_atom_type={}, num_edge_type={}, mask_atom_rate={}, mask_edge={})'.format(
            self.__class__.__name__, self.num_atom_type, self.num_edge_type,
            self.mask_atom_rate, self.mask_edge)
       


class MaskMotifAtom(MaskAtom):
    def __init__(self, num_motif_type, motif_rate, combine_random_learned = False, *args, **kwargs):
        """
        Randomly masks out motifs
        :param motifs_ratio: percentage of motifs to be masked
        """
        super().__init__(*args, **kwargs)
        self.motif_rate = motif_rate
        self.num_motif_type = num_motif_type
        self.combine_random_learned = combine_random_learned

    def __call__(self, data, masked_motif_indices=None, sample_node_subgraph = False):
        if masked_motif_indices is None:
            num_motifs = int(data.motif_index.max()) + 1
            masked_motif_indices = compute_random_index(range(num_motifs), self.motif_rate)
        elif masked_motif_indices is not None and self.combine_random_learned == True:
            num_motifs = int(data.motif_index.max()) + 1
            random_motif_indices = compute_random_index(range(num_motifs), self.motif_rate)
            masked_motif_indices = list(set(random_motif_indices+masked_motif_indices))
        data.masked_motif_indices = masked_motif_indices
        # original labels
        motif_to_atoms = data.motif_to_atoms

        data.masked_motif_labels = data.motif_labels[masked_motif_indices]
        # data.motif_labels[masked_motif_indices] = self.num_motif_type

        # non-duplicate union of atom indices
        merged_selected_indices_set = set()

        for masked_motif_idx in masked_motif_indices:
            selected_atom_idx = motif_to_atoms[masked_motif_idx]
            merged_selected_indices_set.update(selected_atom_idx)

        data.masked_motif_atom_tensor = data.motif_atom_tensor[masked_motif_indices]

        # the selected indices may be duplicate
        merged_atom_list = list(merged_selected_indices_set)
        if sample_node_subgraph:
            masked_atom_list = compute_random_index(merged_atom_list, self.mask_atom_rate)
        else:
            masked_atom_list = merged_atom_list
        data = super().__call__(data, masked_atom_indices = masked_atom_list)

        return data

    def __repr__(self):
        return '{}(motifs_ratio={}, mask_edge={})'.format(self.__class__.__name__, self.motifs_ratio, self.mask_edge)


class MaskMotifAtom_PageRank(MaskAtom):
    def __init__(self, num_motif_type, motif_rate, alpha, max_epoch, *args, **kwargs):
        """
        Using pagerank scores to mask out motifs heuristically
        :param num_motif_type: total number of types of motifs (pre-defined by dataset)
        :param motifs_ratio: percentage of motifs to be masked
        :param alpha: the hyperparam adding to chosen motifs
        :param max_epoch: the maximum epoch in training
        """
        super().__init__(*args, **kwargs)
        self.motif_rate = motif_rate
        self.num_motif_type = num_motif_type
        self.max_epoch = max_epoch
        self.alpha = alpha

    def __call__(self, data, epoch, masked_motif_indices=None, sample_node_subgraph = False):
        if masked_motif_indices is None:
            tmp_mask_rate = self.motif_rate * np.sqrt(epoch / self.max_epoch)
            batch = torch.zeros(data.motif_index.max()+1, dtype=torch.int64).to(data.x.device)
            throw_motifs_first = topk(data.pagerank_scores, tmp_mask_rate, batch).to(data.x.device)  # 选取得分最高的关注子图
            tmp_scores = torch.tensor(np.random.uniform(0, 1, data.motif_index.max()+1)).to(data.x.device)  # 生成随机分数
            tmp_scores[throw_motifs_first] += self.alpha  # 将关注子图的分数加上alpha

            masked_motif_indices = topk(tmp_scores, self.motif_rate, batch).to(data.x.device) # mask得分最高的mask_rate


        data.masked_motif_indices = masked_motif_indices
        # original labels
        motif_to_atoms = data.motif_to_atoms

        data.masked_motif_labels = data.motif_labels[masked_motif_indices]
        # data.motif_labels[masked_motif_indices] = self.num_motif_type

        # non-duplicate union of atom indices
        merged_selected_indices_set = set()

        for masked_motif_idx in masked_motif_indices:
            selected_atom_idx = motif_to_atoms[masked_motif_idx.item()]
            merged_selected_indices_set.update(selected_atom_idx)

        data.masked_motif_atom_tensor = data.motif_atom_tensor[masked_motif_indices]

        # the selected indices may be duplicate
        merged_atom_list = list(merged_selected_indices_set)
        if sample_node_subgraph:
            masked_atom_list = compute_random_index(merged_atom_list, self.mask_atom_rate)
        else:
            masked_atom_list = merged_atom_list
        data = super().__call__(data, masked_atom_indices = masked_atom_list)

        return data

    def __repr__(self):
        return '{}(motifs_ratio={}, mask_edge={})'.format(self.__class__.__name__, self.motifs_ratio, self.mask_edge)

# class MaskMotifAtom_prod(MaskAtom):
#     def __init__(self, num_motif_type, motif_rate, *args, **kwargs):
#         """
#         Randomly masks out motifs
#         :param motifs_ratio: percentage of motifs to be masked
#         """
#         super().__init__(*args, **kwargs)
#         self.motif_rate = motif_rate
#         self.num_motif_type = num_motif_type

#     def __call__(self, data, all_masked_indices=None, pred_masked_indices=None, sample_node_subgraph = False):
#         # masked_motif_indices = compute_random_index(range(num_motifs), self.motif_rate)
#         # data.masked_motif_indices = data.reactant_motif_indices[masked_motif_indices]
#         data.masked_motif_indices = pred_masked_indices
#         data.masked_motif_atom_tensor = data.motif_atom_tensor[pred_masked_indices]

#         # original labels
#         motif_to_atoms = data.motif_to_atoms


#         data.masked_motif_labels = data.motif_labels[data.masked_motif_indices]
#         data.motif_labels[all_masked_indices] = self.num_motif_type
        

#         # non-duplicate union of atom indices
#         merged_selected_indices_set = set()

#         for masked_motif_idx in all_masked_indices:
#             selected_atom_idx = motif_to_atoms[masked_motif_idx.item()]
#             merged_selected_indices_set.update(selected_atom_idx)

        

#         # the selected indices may be duplicate
#         merged_atom_list = list(merged_selected_indices_set)
#         if sample_node_subgraph:
#             masked_atom_list = compute_random_index(merged_atom_list, self.mask_atom_rate)
#         else:
#             masked_atom_list = merged_atom_list
#         data = super().__call__(data, masked_atom_indices = masked_atom_list)

#         return data

#     def __repr__(self):
#         return '{}(motifs_ratio={}, mask_edge={})'.format(self.__class__.__name__, self.motifs_ratio, self.mask_edge)

# class MaskMotifAtom_react(MaskAtom):
#     def __init__(self, num_motif_type, motif_rate, *args, **kwargs):
#         """
#         Randomly masks out motifs
#         :param motifs_ratio: percentage of motifs to be masked
#         """
#         super().__init__(*args, **kwargs)
#         self.motif_rate = motif_rate
#         self.num_motif_type = num_motif_type

#     def __call__(self, data, sample_node_subgraph = False):
#         num_motifs = data.reactant_motif_indices.size(0)
#         relative_motif_indices = compute_random_index(range(num_motifs), self.motif_rate)
#         data.masked_motif_indices = data.reactant_motif_indices[relative_motif_indices]
#         # original labels
#         motif_to_atoms = data.motif_to_atoms
#         data.masked_motif_labels = data.motif_labels[data.masked_motif_indices]
#         data.motif_labels[data.masked_motif_indices] = self.num_motif_type

#         # non-duplicate union of atom indices
#         merged_selected_indices_set = set()

#         for masked_motif_idx in data.masked_motif_indices:
#             selected_atom_idx = motif_to_atoms[masked_motif_idx.item()]
#             merged_selected_indices_set.update(selected_atom_idx)

#         data.masked_motif_atom_tensor = data.motif_atom_tensor[data.masked_motif_indices]

#         # the selected indices may be duplicate
#         merged_atom_list = list(merged_selected_indices_set)
#         if sample_node_subgraph:
#             masked_atom_list = compute_random_index(merged_atom_list, self.mask_atom_rate)
#         else:
#             masked_atom_list = merged_atom_list
#         data = super().__call__(data, masked_atom_indices = masked_atom_list)

#         return data

#     def __repr__(self):
#         return '{}(motifs_ratio={}, mask_edge={})'.format(self.__class__.__name__, self.motifs_ratio, self.mask_edge)


class MaskMotifAtom_BART(MaskAtom):
    def __init__(self, num_motif_type, react_motif_rate, prod_motif_rate, *args, **kwargs):
        """
        Randomly masks out motifs
        :param motifs_ratio: percentage of motifs to be masked
        """
        super().__init__(*args, **kwargs)
        self.react_motif_rate = react_motif_rate
        self.prod_motif_rate = prod_motif_rate
        self.num_motif_type = num_motif_type

    def __call__(self, data, sample_node_subgraph = False):
        # first, sample motifs in reactants
        num_reactant_motifs = data.reactant_motif_indices.size(0)
        mask_reactant_relative_indices = compute_random_index(range(num_reactant_motifs), self.react_motif_rate)
        mask_react_motif_indices = data.reactant_motif_indices[mask_reactant_relative_indices].tolist()

        # second, sample motifs in products
        num_product_motifs = data.product_motif_indices.size(0)
        mask_product_relative_indices = compute_random_index(range(num_product_motifs), self.prod_motif_rate)
        mask_prod_motif_indices = data.product_motif_indices[mask_product_relative_indices].tolist()

        masked_motif_indices = mask_react_motif_indices + mask_prod_motif_indices
        # original labels
        motif_to_atoms = data.motif_to_atoms

        data.masked_motif_labels = data.motif_labels[masked_motif_indices]
        data.motif_labels[masked_motif_indices] = self.num_motif_type

        # non-duplicate union of atom indices
        merged_selected_indices_set = set()

        for masked_motif_idx in masked_motif_indices:
            selected_atom_idx = motif_to_atoms[masked_motif_idx]
            merged_selected_indices_set.update(selected_atom_idx)

        data.masked_motif_atom_tensor = data.motif_atom_tensor[masked_motif_indices]

        # the selected indices may be duplicate
        merged_atom_list = list(merged_selected_indices_set)
        if sample_node_subgraph:
            masked_atom_list = compute_random_index(merged_atom_list, self.mask_atom_rate)
        else:
            masked_atom_list = merged_atom_list
        data = super().__call__(data, masked_atom_indices = masked_atom_list)

        return data
    
    def __repr__(self):
        return '{}(motifs_ratio={}, mask_edge={})'.format(self.__class__.__name__, self.motifs_ratio, self.mask_edge)


def compute_motif_attribute(batch):
    device = batch.x.device
    motifs = batch.motifs
    motif_indicators = batch.motif_indicators
    num_motifs = batch.motif_index.size(0)
    num_atoms = batch.x.size(0)
    num_motif_atoms = batch.motifs.size(0) # this is not the total number of atoms because the atoms will duplicate
    max_len = 0
    motif_to_atoms = defaultdict(list)

    for i in range(num_motif_atoms):
        motif_idx = motif_indicators[i].item()
        motif_to_atoms[motif_idx].append(motifs[i].item())
        max_len = max(max_len, len(motif_to_atoms[motif_idx]))

    motif_atom_tensor = torch.full((num_motifs, max_len), num_atoms, dtype=torch.long)
    # order of motif is sorted
    for motif_idx, atoms in motif_to_atoms.items():
            motif_atom_tensor[motif_idx, :len(atoms)] = torch.tensor(atoms, dtype=torch.long)

    return motif_to_atoms, motif_atom_tensor.to(device)

# creation of indicator matrix
def compute_motif_atom_matrix(batch):
    motif_indicators = batch.motif_indicators
    motifs = batch.motifs

    num_rows = motif_indicators.max().item()+1
    num_cols = motifs.max().item()+1
    index = torch.stack((motif_indicators,motifs))

    # dense
    motif_atom_matrix = torch.zeros(num_rows, num_cols, dtype=torch.float32)
    motif_atom_matrix[index.t()[:,0], index.t()[:,1]]=1
    
    return motif_atom_matrix



def compute_random_index(list_of_index, mask_rate):
    if mask_rate == 1.0:
        return list_of_index
    sample_size = int(len(list_of_index) * mask_rate + 1)
    masked_indices = random.sample(list_of_index, sample_size)
    return masked_indices

# from SimSGT
def get_activation(name):
    if name == 'relu':
        return torch.nn.ReLU()
    elif name == 'elu':
        return torch.nn.ELU()
    elif name == 'prelu':
        return torch.nn.PReLU()
    elif name == 'leakyrelu':
        return torch.nn.LeakyReLU()
    else:
        raise NotImplementedError()

# From GraphCL
def loss_cl(x1, x2, T=1):
    batch_size, _ = x1.size()
    x1_abs = x1.norm(dim=1)
    x2_abs = x2.norm(dim=1)

    sim_matrix = torch.einsum('ik,jk->ij', x1, x2) / torch.einsum('i,j->ij', x1_abs, x2_abs)
    sim_matrix = torch.exp(sim_matrix / T)
    pos_sim = sim_matrix[range(batch_size), range(batch_size)]
    loss = pos_sim / (sim_matrix.sum(dim=1) - pos_sim)
    loss = - torch.log(loss).mean()
    return loss

def mse_loss(x, y):
    loss = ((x - y) ** 2).mean()
    return loss
if __name__ == "__main__":
    transform = NegativeEdge()
    dataset = MoleculeDataset("dataset/tox21", dataset="tox21")
    transform(dataset[0])


def sample_k_different_categories(prob_vector, mask_rate, batch):
    num_batches = batch[-1].item() + 1
    num_nodes = scatter(batch.new_ones(batch.size(0)), batch, reduce='sum')
    
    # initialize k-hot
    k_hot_batch = torch.zeros_like(prob_vector, dtype=torch.float)
    # initialize all sampled indices
    masked_node_indices = []
    previous_length = 0
    
    for b_id in range(num_batches):
        k = int(num_nodes[b_id].item() * mask_rate + 1)
        
        # probability of nodes in current batch
        mask = (batch == b_id)
        current_probs = prob_vector[mask]
        if current_probs.sum()==0:
            print("zero probability happened")
            current_probs = torch.ones_like(current_probs)
        current_probs /= current_probs.sum()
        
        # sample indices
        sampled_indices = torch.multinomial(current_probs, k, replacement=False)
        masked_node_indices.append(sampled_indices+previous_length)
        previous_length += current_probs.size(0)
        
        # label
        true_indices = torch.nonzero(mask).flatten()[sampled_indices]
        k_hot_batch[true_indices] = 1
    masked_node_indices = torch.cat(masked_node_indices).tolist()
    
    return masked_node_indices, k_hot_batch.clone()

def topk_each_mol(prob_vector, mask_rate, batch):
    num_batches = batch[-1].item() + 1
    num_nodes = scatter(batch.new_ones(batch.size(0)), batch, reduce='sum')
    
    # initialize k-hot
    k_hot_batch = torch.zeros_like(prob_vector, dtype=torch.float)
    # initialize all sampled indices
    masked_node_indices = []
    previous_length = 0
    
    for b_id in range(num_batches):
        k = int(num_nodes[b_id].item() * mask_rate + 1)
        
        # probability of nodes in current batch
        mask = (batch == b_id)
        current_probs = prob_vector[mask]
        if current_probs.sum()==0:
            print("zero probability happened")
            # current_probs = torch.ones_like(current_probs)
        topk = torch.topk(current_probs, k)
        sampled_indices = topk.indices

        masked_node_indices.append(sampled_indices+previous_length)
        previous_length += current_probs.size(0)
        
        # label
        true_indices = torch.nonzero(mask).flatten()[sampled_indices]
        k_hot_batch[true_indices] = 1
    masked_node_indices = torch.cat(masked_node_indices).tolist()
    
    return masked_node_indices, k_hot_batch.clone()


## mask method for pagerank based masking (StructMAE-P)
import networkx as nx
import numpy as np
import torch.nn.functional as F
from torch_geometric.nn.pool.select.topk import topk

class MaskAtom_PageRank:
    def __init__(self, num_atom_type, num_edge_type, mask_rate, alpha, max_epoch, predefine, mask_edge=True):
        """
        Randomly masks an atom, and optionally masks edges connecting to it.
        The mask atom type index is num_possible_atom_type
        The mask edge type index in num_possible_edge_type
        :param num_atom_type:
        :param num_edge_type:
        :param mask_rate: % of atoms to be masked
        :param mask_edge: If True, also mask the edges that connect to the
        masked atoms
        """
        self.num_atom_type = num_atom_type
        self.num_edge_type = num_edge_type
        self.mask_rate = mask_rate
        self.mask_edge = mask_edge
        
        self.num_chirality_tag = 3
        self.num_bond_direction = 3
        self.alpha = alpha
        self.max_epoch = max_epoch
        self.predefine = predefine


    def __call__(self, data, epoch, masked_atom_indices=None):
        """

        :param data: pytorch geometric data object. Assume that the edge
        ordering is the default pytorch geometric ordering, where the two
        directions of a single edge occur in pairs.
        Eg. data.edge_index = tensor([[0, 1, 1, 2, 2, 3],
                                     [1, 0, 2, 1, 3, 2]])
        :param masked_atom_indices: If None, then randomly samples num_atoms
        * mask rate number of atom indices
        Otherwise a list of atom idx that sets the atoms to be masked (for
        debugging only)
        :return: None, Creates new attributes in original data object:
        data.mask_node_idx
        data.mask_node_label
        data.mask_edge_idx
        data.mask_edge_label
        """

        if masked_atom_indices == None:
            # sample x distinct atoms to be masked, based on mask rate. But
            # will sample at least 1 atom
            num_atoms = data.x.size()[0]
            # sample_size = int(num_atoms * self.mask_rate + 1)
            # masked_atom_indices = random.sample(range(num_atoms), sample_size)

            # 计算pagerank
            g = nx.Graph()
            edge_clone = data.edge_index.clone().detach()
            g.add_edges_from(edge_clone.t().tolist())

            if self.predefine == "pagerank":
                pr = nx.pagerank(g)
                pagerank_values = []
                for i in range(num_atoms):
                    pagerank_values.append(pr[i])
                # 转成Tensor
                scores = torch.tensor(pagerank_values).to(data.x.device)
            else:
                raise ValueError("No such predefine metric!")
            tmp_mask_rate = self.mask_rate * np.sqrt(epoch / self.max_epoch)
            batch = torch.zeros(num_atoms, dtype=torch.int64).to(data.x.device)
            throw_nodes_first = topk(scores, tmp_mask_rate, batch).to(data.x.device)  # 选取得分最高的关注节点
            tmp_scores = torch.tensor(np.random.uniform(0, 1, num_atoms)).to(data.x.device)  # 生成随机分数
            tmp_scores[throw_nodes_first] += self.alpha  # 将关注节点的分数加上alpha
            # masked_atom_indices = topk(tmp_scores, self.mask_rate, batch).to(data.x.device) # mask得分最高的mask_rate
            masked_atom_indices = topk(tmp_scores, 0.25, batch).to(data.x.device) # mask得分最高的mask_rate

        # create mask node label by copying atom feature of mask atom
        mask_node_labels_list = []
        for atom_idx in masked_atom_indices:
            mask_node_labels_list.append(data.x[atom_idx].view(1, -1))
        data.mask_node_label = torch.cat(mask_node_labels_list, dim=0)
        # data.masked_atom_indices = torch.tensor(masked_atom_indices)
        data.masked_atom_indices = masked_atom_indices # it is already a tensor

        # ----------- graphMAE -----------
        atom_type = F.one_hot(data.mask_node_label[:, 0], num_classes=self.num_atom_type).float()
        atom_chirality = F.one_hot(data.mask_node_label[:, 1], num_classes=self.num_chirality_tag).float()
        # data.node_attr_label = torch.cat((atom_type,atom_chirality), dim=1)
        data.node_attr_label = atom_type

        # modify the original node feature of the masked node
        for atom_idx in masked_atom_indices:
            data.x[atom_idx] = torch.tensor([self.num_atom_type, 0])

        if self.mask_edge:
            # create mask edge labels by copying edge features of edges that are bonded to
            # mask atoms
            connected_edge_indices = []
            for bond_idx, (u, v) in enumerate(data.edge_index.cpu().numpy().T):
                for atom_idx in masked_atom_indices:
                    if atom_idx in set((u, v)) and \
                        bond_idx not in connected_edge_indices:
                        connected_edge_indices.append(bond_idx)

            if len(connected_edge_indices) > 0:
                # create mask edge labels by copying bond features of the bonds connected to
                # the mask atoms
                mask_edge_labels_list = []
                for bond_idx in connected_edge_indices[::2]: # because the
                    # edge ordering is such that two directions of a single
                    # edge occur in pairs, so to get the unique undirected
                    # edge indices, we take every 2nd edge index from list
                    mask_edge_labels_list.append(
                        data.edge_attr[bond_idx].view(1, -1))

                data.mask_edge_label = torch.cat(mask_edge_labels_list, dim=0)
                # modify the original bond features of the bonds connected to the mask atoms
                for bond_idx in connected_edge_indices:
                    data.edge_attr[bond_idx] = torch.tensor(
                        [self.num_edge_type, 0])

                data.connected_edge_indices = torch.tensor(
                    connected_edge_indices[::2])
            else:
                data.mask_edge_label = torch.empty((0, 2)).to(torch.int64)
                data.connected_edge_indices = torch.tensor(
                    connected_edge_indices).to(torch.int64)

            edge_type = F.one_hot(data.mask_edge_label[:, 0], num_classes=self.num_edge_type).float()
            bond_direction = F.one_hot(data.mask_edge_label[:, 1], num_classes=self.num_bond_direction).float()
            data.edge_attr_label = torch.cat((edge_type, bond_direction), dim=1)
            # data.edge_attr_label = edge_type

        return data

    def __repr__(self):
        return '{}(num_atom_type={}, num_edge_type={}, mask_rate={}, mask_edge={})'.format(
            self.__class__.__name__, self.num_atom_type, self.num_edge_type,
            self.mask_rate, self.mask_edge)