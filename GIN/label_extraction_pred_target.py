import argparse
from loader import MoleculeDataset
from torch_geometric.loader import DataLoader
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
from model import DiscreteGNN
from pretrain_MAM import VectorQuantizer

import os

### This script is used to extract labels from the dataset and save them to disk.
### It seperate the labels into positive and negative labels based on the value of data.y


def label_extract(task_id, codebook, tokenizer, device, loader1 = None):
    codebook.eval()
    tokenizer.eval()

    positive_type_labels = []
    positive_vq_labels = []
    positive_argmax_labels = []
    positive_motif_labels = []

    negative_type_labels = []
    negative_vq_labels = []
    negative_argmax_labels = []
    negative_motif_labels = []
    epoch_iter = tqdm(loader1, desc="Iteration", total=len(loader1))

    for step, batch in enumerate(epoch_iter):
        batch = batch.to(device)


        
        with torch.no_grad():
            h_nodes = tokenizer(batch.x, batch.edge_index, batch.edge_attr)
            
            # 3 types of atom labels
            atom_ids_vq = codebook.get_code_indices(h_nodes) # VQ codebook atom labels
            atom_ids_argmax = tokenizer.get_codebook_indices(batch.x, batch.edge_index, batch.edge_attr) # Argmax atom labels
            atom_ids_type = batch.x[:,0] # original atom labels
            if batch.y[task_id].item() == 1:
                positive_motif_labels.extend(batch.motif_labels.tolist())
                positive_type_labels.extend(atom_ids_type.tolist())
                positive_vq_labels.extend(atom_ids_vq.tolist())
                positive_argmax_labels.extend(atom_ids_argmax.tolist())

            else:
                negative_motif_labels.extend(batch.motif_labels.tolist())
                negative_type_labels.extend(atom_ids_type.tolist())
                negative_vq_labels.extend(atom_ids_vq.tolist())
                negative_argmax_labels.extend(atom_ids_argmax.tolist())
            

    return positive_motif_labels, positive_type_labels, positive_vq_labels, positive_argmax_labels, \
              negative_motif_labels, negative_type_labels, negative_vq_labels, negative_argmax_labels

def main():
    # Training settings
    parser = argparse.ArgumentParser(description='PyTorch implementation of pre-training of graph neural networks')
    parser.add_argument('--device', type=int, default=7,
                        help='which gpu to use if any (default: 0)')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='input batch size for training (default: 256)')
    parser.add_argument('--num_layer', type=int, default=5,
                        help='number of GNN message passing layers (default: 5).')
    parser.add_argument('--emb_dim', type=int, default=300,
                        help='embedding dimensions (default: 300)')
    parser.add_argument('--num_tokens', type=int, default=512,
                        help='number of atom tokens (default: 512)') 
    parser.add_argument('--dataset', type=str, default = 'pkis', help='root directory of dataset')
    parser.add_argument('--gnn_type', type=str, default="gin")
    parser.add_argument('--seed', type=int, default=0, help = "Seed for splitting dataset.")
    parser.add_argument('--num_workers', type=int, default = 0, help='number of workers for dataset loading')
    args = parser.parse_args()
    if args.dataset == "tox21":
        num_tasks = 12
    elif args.dataset == "hiv":
        num_tasks = 1
    elif args.dataset == "muv":
        num_tasks = 17
    elif args.dataset == "bace":
        num_tasks = 1
    elif args.dataset == "bbbp":
        num_tasks = 1
    elif args.dataset == "toxcast":
        num_tasks = 617
    elif args.dataset == "sider":
        num_tasks = 27
    elif args.dataset == "pkis":
        num_tasks = 5
    else:
        raise ValueError("Invalid dataset name.")
    with open(f"./dataset/{args.dataset}/vocab/motif_vocab.txt", "r") as f:
        motif_vocab_size = sum(1 for _ in f)


    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    save_dir = "./3_label_collection/" + args.dataset + "/"
    os.makedirs(save_dir, exist_ok=True)

    dataset = MoleculeDataset("./dataset/" + args.dataset, dataset=args.dataset)
    loader1 = DataLoader(dataset, batch_size=args.batch_size, shuffle = False, num_workers = args.num_workers)
    codebook = VectorQuantizer(args.emb_dim, args.num_tokens, commitment_cost = 0.25)
    codebook.from_pretrained(f"./checkpoints/vqquantizer.pth")
    codebook.to(device)
    tokenizer = DiscreteGNN(args.num_layer, args.emb_dim, args.num_tokens, gnn_type = args.gnn_type)
    tokenizer.from_pretrained(f"./checkpoints/vqencoder.pth")
    tokenizer.to(device)


    
    for task_id in range(0, num_tasks):
        positive_motif_labels, positive_type_labels, positive_vq_labels, positive_argmax_labels, \
              negative_motif_labels, negative_type_labels, negative_vq_labels, negative_argmax_labels = label_extract(task_id, codebook, tokenizer, device, loader1)
    
        np.save(os.path.join(save_dir, f"positive_motif_{task_id}.npy"), np.array(positive_motif_labels))
        np.save(os.path.join(save_dir, f"positive_type_{task_id}.npy"), np.array(positive_type_labels))
        np.save(os.path.join(save_dir, f"positive_vq_{task_id}.npy"), np.array(positive_vq_labels))
        np.save(os.path.join(save_dir, f"positive_argmax_{task_id}.npy"), np.array(positive_argmax_labels))
        np.save(os.path.join(save_dir, f"negative_motif_{task_id}.npy"), np.array(negative_motif_labels))
        np.save(os.path.join(save_dir, f"negative_type_{task_id}.npy"), np.array(negative_type_labels))
        np.save(os.path.join(save_dir, f"negative_vq_{task_id}.npy"), np.array(negative_vq_labels))
        np.save(os.path.join(save_dir, f"negative_argmax_{task_id}.npy"), np.array(negative_argmax_labels))

    print(f"labels saved to {save_dir}")
    print("test finished")




if __name__ == "__main__":
    main()
