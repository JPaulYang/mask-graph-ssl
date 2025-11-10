import torch
from torch_geometric.data import Data
from util import compute_motif_attribute


class BatchMasking(Data):
    r"""A plain old python object modeling a batch of graphs as one big
    (dicconnected) graph. With :class:`torch_geometric.data.Data` being the
    base class, all its methods can also be used here.
    In addition, single graphs can be reconstructed via the assignment vector
    :obj:`batch`, which maps each node to its respective graph identifier.
    """

    def __init__(self, batch=None, motif_batch=None, **kwargs):
        super(BatchMasking, self).__init__(**kwargs)
        self.batch = batch
        self.motif_batch = motif_batch

    @staticmethod
    def from_data_list(data_list):
        r"""Constructs a batch object from a python list holding
        :class:`torch_geometric.data.Data` objects.
        The assignment vector :obj:`batch` is created on the fly."""
        keys = [set(data.keys()) for data in data_list]
        keys = list(set.union(*keys))
        # assert 'batch' not in keys

        batch = BatchMasking()

        for key in keys:
            batch[key] = []
        batch.batch = []

        cumsum_node = 0
        cumsum_edge = 0

        # cumsum motif node
        cumsum_motif = 0

        # cumsum reactant motifs and product motifs

        for i, data in enumerate(data_list):
            num_nodes = data.x.size(0)
            batch.batch.append(torch.full((num_nodes, ), i, dtype=torch.long))

            # summand for updating motif indices
            num_motifs = int(data.motif_index.max()) + 1
            for key in data.keys():
                item = data[key]
                # added motifs option here
                if key in ['edge_index', 'masked_atom_indices', 'motifs']:
                    item = item + cumsum_node
                elif key  == 'connected_edge_indices':
                    item = item + cumsum_edge
                # test code
                elif key in ['motif_index', 'motif_indicators', 'motif_edge_index', 'product_motif_indices', 'reactant_motif_indices']:
                    item = item + cumsum_motif
                batch[key].append(item)

            cumsum_node += num_nodes
            cumsum_edge += data.edge_index.shape[1]
            # cumsum motif node update
            cumsum_motif += num_motifs


        for key in keys:
            if key in ["motif_smiles"]:
                continue
            batch[key] = torch.cat(
                batch[key], dim=data_list[0].__cat_dim__(key, batch[key][0]))
        batch.batch = torch.cat(batch.batch, dim=-1)

        # create motif_batch for topk method
        new_batch = []
        for i in range(batch.motifs.size(0)):
            new_batch.append(batch.batch[batch.motifs[i].item()].item())
        
        motif_batch = {}
        for i in range(batch.motifs.size(0)):
            motif_batch[batch.motif_indicators[i].item()] = new_batch[i]
        
        batch.motif_batch = torch.tensor([motif_batch[m] for m in sorted(motif_batch)])
        
        batch.motif_to_atoms, batch.motif_atom_tensor = compute_motif_attribute(batch)
        # batch.x_origin = batch.x.clone()
        
        # bart_style = True
        # if bart_style:
        #     product_atom_index = torch.where(batch.react_indicator==0)[0]
        #     motifs_finder = torch.zeros_like(batch.motifs)

        #     for i in product_atom_index:
        #         motifs_finder[torch.where(batch.motifs==i)[0]] = i
            
        #     product_motif_atom_idx = torch.where(batch.motifs==motifs_finder)[0]
        #     batch.product_motif_indices = torch.unique(batch.motif_indicators[product_motif_atom_idx])
        #     reactant_motif_mask = ~torch.isin(batch.motif_index, batch.product_motif_indices)
        #     batch.reactant_motif_indices = batch.motif_index[reactant_motif_mask]

        batch = batch.contiguous()

        return batch

    @property
    def num_graphs(self):
        """Returns the number of graphs in the batch."""
        return self.batch[-1].item() + 1

class BatchMasking_ori(Data):
    r"""A plain old python object modeling a batch of graphs as one big
    (dicconnected) graph. With :class:`torch_geometric.data.Data` being the
    base class, all its methods can also be used here.
    In addition, single graphs can be reconstructed via the assignment vector
    :obj:`batch`, which maps each node to its respective graph identifier.
    """

    def __init__(self, batch=None, **kwargs):
        super(BatchMasking_ori, self).__init__(**kwargs)
        self.batch = batch

    @staticmethod
    def from_data_list(data_list):
        r"""Constructs a batch object from a python list holding
        :class:`torch_geometric.data.Data` objects.
        The assignment vector :obj:`batch` is created on the fly."""
        keys = [set(data.keys()) for data in data_list]
        keys = list(set.union(*keys))
        assert 'batch' not in keys

        batch = BatchMasking_ori()

        for key in keys:
            batch[key] = []
        batch.batch = []

        cumsum_node = 0
        cumsum_edge = 0
        cumsum_solv_indicator = 0

        for i, data in enumerate(data_list):
            num_nodes = data.num_nodes
            batch.batch.append(torch.full((num_nodes, ), i, dtype=torch.long))

            if 'solv_indicator' in data:
                num_molecules = int(data['solv_indicator'].max().item()) + 1
            else:
                num_molecules = 0

            for key in data.keys():
                item = data[key]
                if key in ['edge_index', 'masked_atom_indices']:
                    item = item + cumsum_node
                elif key  == 'connected_edge_indices':
                    item = item + cumsum_edge
                elif key == 'solv_indicator':
                    item = item + cumsum_solv_indicator 
                batch[key].append(item)

            cumsum_node += num_nodes
            cumsum_edge += data.edge_index.shape[1]
            cumsum_solv_indicator += num_molecules 

        for key in keys: 
            batch[key] = torch.cat(
                batch[key], dim=data_list[0].__cat_dim__(key, batch[key][0]))
        batch.batch = torch.cat(batch.batch, dim=-1)
        return batch.contiguous()

    def cumsum(self, key, item):
        r"""If :obj:`True`, the attribute :obj:`key` with content :obj:`item`
        should be added up cumulatively before concatenated together.
        .. note::
            This method is for internal use only, and should only be overridden
            if the batch concatenation process is corrupted for a specific data
            attribute.
        """
        return key in ['edge_index', 'face', 'masked_atom_indices', 'connected_edge_indices']

    @property
    def num_graphs(self):
        """Returns the number of graphs in the batch."""
        return self.batch[-1].item() + 1