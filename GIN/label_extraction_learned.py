import argparse
from loader import MoleculeDataset
from torch_geometric.loader import DataLoader
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
from pretrain_MAM import VectorQuantizer
import networkx as nx
from model import GNN, MLP

import os
from torch_geometric.nn.pool.select.topk import topk

### This script is used to extract labels from the dataset and save them to disk.
### It samples (with learned score and with replacement) the node labels from data.x and relates it to data.y for joint distribution.

def get_learned_probs(args, data, mlp_scorer, gnn_scorer):
    num_atoms = data.x.size(0)
    device = data.x.device

    # Get the scores from the MLP and GNN scorers
    with torch.no_grad():
        score_mlp_rep = mlp_scorer(data.x)
        score_gnn_rep = gnn_scorer(data.x, data.edge_index, data.edge_attr)
        scores = score_gnn_rep + args.sc_alpha_mlp * score_mlp_rep

    if args.sc_pooling == 'mean':
        scores = scores.mean(dim = 1)
    elif args.sc_pooling == "sum":
        scores = scores.sum(dim = 1)
    elif args.sc_pooling == 'max':
        scores = scores.max(dim = 1)
    else:
        raise ValueError("Wrong sc_pooling")
    scores = torch.sigmoid(scores).to(device)

    batch = torch.zeros(num_atoms, dtype=torch.int64).to(device)
    high_score_nodes = topk(scores, args.mask_rate, batch).to(device)
    sampling_scores = torch.rand(num_atoms, device=device)
    sampling_scores[high_score_nodes] += args.alpha

    probs = sampling_scores / torch.sum(sampling_scores)
    return probs

def label_extract(args, device, mlp_scorer, gnn_scorer, task_id=0, loader1 = None):
    if args.batch_size != 1:
        raise ValueError("Batch size should be 1 for label extraction.")
    
    # put the model in eval mode
    mlp_scorer.eval()
    gnn_scorer.eval()


    ## for statistics purpose
    all_x = []
    all_y = []
    epoch_iter = tqdm(loader1, desc="Iteration", total=len(loader1))
    for step, batch in enumerate(epoch_iter):
        batch = batch.to(device)
        num_nodes = batch.x.size(0)
        y = batch.y[task_id].item() # property label
            
        atom_ids_type = batch.x[:,0] # original atom labels

        # Get the pagerank probabilities for sampling
        probs = get_learned_probs(args, batch, mlp_scorer, gnn_scorer)

        # sample the atom labels (num_nodes) times with pagerank probability and with replacement
        sampled_indices = torch.multinomial(probs, num_nodes, replacement=True)
        sampled_atom_ids_type = atom_ids_type[sampled_indices]

        all_x.extend(sampled_atom_ids_type.cpu().numpy())
        all_y.extend([y]*num_nodes)

    return all_x,  all_y

def main():
    # Training settings
    parser = argparse.ArgumentParser(description='PyTorch implementation of pre-training of graph neural networks')
    parser.add_argument('--epochs', type=int, default=100,
                        help='number of epochs to train (default: 100)')
    parser.add_argument('--device', type=int, default=5,
                        help='which gpu to use if any (default: 0)')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='input batch size for training (default: 256)')
    parser.add_argument('--num_layer', type=int, default=5,
                        help='number of GNN message passing layers (default: 5).')
    parser.add_argument('--emb_dim', type=int, default=300,
                        help='embedding dimensions (default: 300)')
    parser.add_argument('--num_tokens', type=int, default=512,
                        help='number of atom tokens (default: 512)') 
    parser.add_argument('--dataset', type=str, default = 'bbbp', help='root directory of dataset')
    parser.add_argument('--JK', type=str, default="last",
                        help='how the node features are combined across layers. last, sum, max or concat')
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio (default: 0.15)')
    parser.add_argument('--dropout_ratio', type=float, default=0.0,
                        help='dropout ratio (default: 0)')
    parser.add_argument('--gnn_type', type=str, default="gin")
    parser.add_argument('--seed', type=int, default=0, help = "Seed for splitting dataset.")
    parser.add_argument('--num_workers', type=int, default = 0, help='number of workers for dataset loading')

    # Arguments for node scorer
    parser.add_argument("--sc_num_layers_mlp", type=int, default=2)
    parser.add_argument("--sc_alpha_mlp", type = float, default=1.0)
    parser.add_argument("--sc_type", type = str, default="gin")
    parser.add_argument("--alpha", type = float, default=0.5)
    parser.add_argument("--sc_pooling", type = str, default = "mean")
    args = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    save_dir = "./4_label_collection_learn/" + args.dataset + "/"
    os.makedirs(save_dir, exist_ok=True)

    dataset = MoleculeDataset("./dataset/" + args.dataset, dataset=args.dataset)
    loader1 = DataLoader(dataset, batch_size=args.batch_size, shuffle = False, num_workers = args.num_workers)

    mlp_scorer = MLP(args.sc_num_layers_mlp, args.emb_dim, JK=args.JK, drop_ratio=args.dropout_ratio)
    mlp_scorer.from_pretrained("scorers/mlp_scorer_epoch_30.pth")
    mlp_scorer.to(device)
    gnn_scorer = GNN(1, args.emb_dim, JK=args.JK, drop_ratio=args.dropout_ratio, gnn_type = args.gnn_type)
    gnn_scorer.from_pretrained("scorers/gnn_scorer_epoch_30.pth")
    gnn_scorer.to(device)


    
    for epoch in range(5):
        all_x, all_y = label_extract(args, device, mlp_scorer, gnn_scorer, task_id=0, loader1=loader1)
    
        np.save(os.path.join(save_dir, f"atom_{epoch}.npy"), np.array(all_x))
        np.save(os.path.join(save_dir, f"property_{epoch}.npy"), np.array(all_y))

    print(f"labels saved to {save_dir}")
    print("test finished")




if __name__ == "__main__":
    main()
