# from torch_geometric.graphgym.config import cfg
from graphgps.masking.custom_dataset import MoleculeDataset
import torch.utils.data

from batch import BatchMasking, BatchMasking_ori

def load_dataset(cfg):
    r"""

    Load dataset objects.

    Returns: PyG dataset object

    """

    dataset = MoleculeDataset(root=cfg.dataset.dir+'/'+cfg.dataset.name, dataset=cfg.dataset.name)
    return dataset

def load_dataset_2(cfg, dataset_name):
    r"""

    Load dataset objects.

    Returns: PyG dataset object

    """

    dataset = MoleculeDataset(root=cfg.dataset.dir+'/'+dataset_name, dataset=dataset_name)
    return dataset

def create_loader(cfg):
    """
    Create data loader object

    Returns: List of PyTorch data loaders

    """
    dataset = load_dataset(cfg)
    loader = DataLoaderMasking(dataset, batch_size=cfg.train.batch_size, shuffle=True, num_workers = cfg.train.num_workers)

    return loader

def create_loader_cv(cfg, dataset, train_indices, val_indices):
    """
    Create training and validation data loader given indices from cross-validation
    Args:
        cfg: config
        dataset: dataset object
        train_indices: indices for training set
        val_indices: indices for validation set

    Returns: two PyTorch data loaders

    """
    from torch.utils.data.sampler import SubsetRandomSampler

    train_sampler = SubsetRandomSampler(train_indices)
    val_sampler = SubsetRandomSampler(val_indices)
    
    train_loader = DataLoaderMasking(dataset, batch_size=cfg.train.batch_size, 
                               sampler = train_sampler,
                               shuffle=False, num_workers = cfg.train.num_workers,
                               drop_last=True)
    val_loader = DataLoaderMasking(dataset, batch_size=cfg.train.batch_size,
                               sampler = val_sampler,
                               shuffle=False, num_workers = cfg.train.num_workers,
                               drop_last=True)
    

    return train_loader, val_loader


import pandas as pd

def create_loader_moama(cfg):
    from graphgps.moama_env.datautils import DataLoaderMaskingPred_moama
    """
    Create data loader object

    Returns: List of PyTorch data loaders

    """
    dataset = load_dataset(cfg)
    smiles_list = pd.read_csv('dataset/' + cfg.dataset.name + '/processed/smiles.csv', header=None)[0].tolist()
    loader = DataLoaderMaskingPred_moama(dataset, smiles_list, batch_size=cfg.train.batch_size,
                                         shuffle=True, num_workers = cfg.train.num_workers, 
                                         motif_mask_rate=cfg.gnn.motif_rate, 
                                         intermotif_mask_rate=cfg.gnn.mask_atom_rate, 
                                         masking_strategy='node', mask_edge=0)

    return loader

def create_loader_pagerank(cfg):
    """
    Create data loader object

    Returns: List of PyTorch data loaders

    """
    dataset = load_dataset(cfg)
    loader = DataLoaderMaskingPred_PageRank(dataset, alpha=1.0, 
                                            max_epoch=cfg.optim.max_epoch, batch_size=cfg.train.batch_size, 
                                            shuffle=True, num_workers = cfg.train.num_workers, 
                                            mask_rate=cfg.gnn.mask_atom_rate, mask_edge=0, 
                                            predefine="pagerank")

    return loader

def create_loader_2(cfg, dataset_name):
    """
    Create data loader object

    Returns: List of PyTorch data loaders

    """
    dataset = load_dataset_2(cfg, dataset_name)
    loader = DataLoaderMasking(dataset, batch_size=cfg.train.batch_size, shuffle=True, num_workers = cfg.train.num_workers)

    return loader

class DataLoaderMasking(torch.utils.data.DataLoader):
    r"""Data loader which merges data objects from a
    :class:`torch_geometric.data.dataset` to a mini-batch.
    Args:
        dataset (Dataset): The dataset from which to load the data.
        batch_size (int, optional): How may samples per batch to load.
            (default: :obj:`1`)
        shuffle (bool, optional): If set to :obj:`True`, the data will be
            reshuffled at every epoch (default: :obj:`True`)
    """

    def __init__(self, dataset, batch_size=1, shuffle=True, **kwargs):
        super(DataLoaderMasking, self).__init__(
            dataset,
            batch_size,
            shuffle,
            collate_fn=self.collate_fn_wrapper,
            **kwargs)
    
    def collate_fn_wrapper(self, data_list):
        # if we want to use motif enhanced batch masking, use the BatchMasking class
        # else use the original BatchMasking_ori class (TODO: optimize this)
        return BatchMasking.from_data_list(data_list)
        # return BatchMasking_ori.from_data_list(data_list)
    
from util import MaskAtom_PageRank
class DataLoaderMaskingPred_PageRank(torch.utils.data.DataLoader):
    r"""Data loader which merges data objects from a
    :class:`torch_geometric.data.dataset` to a mini-batch.
    Args:
        dataset (Dataset): The dataset from which to load the data.
        batch_size (int, optional): How may samples per batch to load.
            (default: :obj:`1`)
        shuffle (bool, optional): If set to :obj:`True`, the data will be
            reshuffled at every epoch (default: :obj:`True`)
    """

    def __init__(self, dataset, alpha, max_epoch, batch_size=1, shuffle=True, mask_rate=0.0, mask_edge=0.0, predefine="pagerank",**kwargs):
        self.current_epoch = 0  # 记录epoch数量
        self._transform = MaskAtom_PageRank(num_atom_type = 119, num_edge_type = 5, mask_rate = mask_rate, mask_edge=mask_edge, alpha=alpha, max_epoch=max_epoch, predefine=predefine)
        super(DataLoaderMaskingPred_PageRank, self).__init__(
            dataset,
            batch_size,
            shuffle,
            collate_fn=self.collate_fn,
            **kwargs)
    
    def collate_fn(self, batches):
        batchs = [self._transform(x, self.current_epoch) for x in batches]
        return BatchMasking.from_data_list(batchs)

    def train_one_epoch(self):
        # Call this method at the end of each epoch to update the epoch count
        self.current_epoch += 1