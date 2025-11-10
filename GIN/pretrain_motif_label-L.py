from random import shuffle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
from loader import MoleculeDataset
from dataloader import DataLoaderMasking
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
import numpy as np
from model import GNN, MLP

import pandas as pd
from util import MaskMotifAtom
import wandb
import os
from torch_geometric.nn.pool.select.topk import topk

from datetime import datetime

current_date = datetime.now()
formatted_date = current_date.strftime("%m%d")


triplet_loss = nn.TripletMarginLoss(margin=0.0, p=2)
criterion = nn.CrossEntropyLoss()


def compute_accuracy(pred, target):
    return float(torch.sum(torch.max(pred.detach(), dim = 1)[1] == target).cpu().item())/len(pred)

def mask_generate(batch, gnn_generator, mlp_generator, args, device, epoch):
        score_gnn_rep = gnn_generator(batch.x, batch.edge_index, batch.edge_attr)
        score_mlp_rep = mlp_generator(batch.x)
        filler_vector = torch.zeros(1,300).to(device)
        score_gnn_rep_fill = torch.cat([score_gnn_rep, filler_vector], dim=0)
        score_mlp_rep_fill = torch.cat([score_mlp_rep, filler_vector], dim=0)

        gnn_motif_atom_rep = score_gnn_rep_fill[batch.motif_atom_tensor]
        mlp_motif_atom_rep = score_mlp_rep_fill[batch.motif_atom_tensor]
        gnn_motif_rep = torch.sum(gnn_motif_atom_rep, dim = 1)
        mlp_motif_rep = torch.sum(mlp_motif_atom_rep, dim = 1)

        scores = gnn_motif_rep + args.sc_alpha_mlp * mlp_motif_rep
        # scores = score_gnn_rep
        # 节点特征是多维的，要转化成分数，需要进行pooling操作
        if args.sc_pooling == 'mean':
            scores = scores.mean(dim = 1)
        elif args.sc_pooling == "sum":
            scores = scores.sum(dim = 1)
        elif args.sc_pooling == 'max':
            scores = scores.max(dim = 1)
        else:
            raise ValueError("Wrong sc_pooling")
        # 归一化
        scores = torch.sigmoid(scores).to(device)

        num_motifs = batch.motif_index.max() + 1
        tmp_mask_rate = args.motif_rate * np.sqrt(epoch / args.epochs)
        throw_motifs_first = topk(scores, tmp_mask_rate, batch.motif_batch).to(device)  # 选取得分最高的关注节点
        tmp_scores = torch.rand(num_motifs, device=device)
        tmp_scores[throw_motifs_first] += args.alpha  # 将关注节点的分数加上alpha
        # masked_atom_indices = topk(tmp_scores, args.mask_rate, batch.batch).to(device) # 整个batch中应该被mask的节点
        masked_motif_indices = topk(tmp_scores, 0.25, batch.motif_batch).to(device) # 整个batch中应该被mask的节点
        return masked_motif_indices.tolist(), scores


def train(args, epoch, model_list, loader, optimizer_list, device):
    mask_transform = MaskMotifAtom(num_motif_type = args.num_motif,motif_rate = args.motif_rate, 
                                        num_atom_type=119, num_edge_type=5, 
                                        sample_node_rate=args.sample_node_rate, mask_edge=0)
    
    model, linear_pred_motifs, gnn_generator, mlp_generator = model_list
    [m.train() for m in model_list]

    loss_accum = 0
    acc_motif_accum = 0

    epoch_iter = tqdm(loader, desc="Iteration")
    for step, batch in enumerate(epoch_iter):
        batch = batch.to(device)
        batch_clone = batch.clone()

        masked_motif_indices, scores = mask_generate(batch_clone, gnn_generator, mlp_generator, args, device, epoch)
        batch = mask_transform(batch, masked_motif_indices, sample_node_subgraph = True)
        node_rep = model(batch.x, batch.edge_index, batch.edge_attr)

        # filler vector for filling the motif-atom tensor
        filler_vector = torch.zeros(1,300).to(device)
        node_rep_fill = torch.cat([node_rep, filler_vector], dim=0)

        mask_motif_atom_rep = node_rep_fill[batch.masked_motif_atom_tensor]
        mask_motif_rep = torch.sum(mask_motif_atom_rep, dim = 1)
        mask_scores = scores.view(scores.shape[0], -1)[masked_motif_indices]

        # get a vector of one, which has the gradient of mask_scores
        mask_scores_one = torch.ones_like(mask_scores).to(device) - mask_scores.detach() + mask_scores
        # key step of gradient passing towards the generators
        mask_motif_rep *= mask_scores_one

        ## loss for motif
        pred_motif = linear_pred_motifs(mask_motif_rep)
  
        loss = criterion(pred_motif.double(), batch.masked_motif_labels)
        acc_motif = compute_accuracy(pred_motif, batch.masked_motif_labels)
        acc_motif_accum += acc_motif


        [optimizer.zero_grad() for optimizer in optimizer_list]
        loss.backward()
        [optimizer.step() for optimizer in optimizer_list]

        loss_accum += float(loss.cpu().item())
        epoch_iter.set_description(f"Epoch: {epoch} tloss: {loss:.4f} tacc: {acc_motif:.4f}")

    return loss_accum/step, acc_motif_accum/step

def main():
    # Training settings
    parser = argparse.ArgumentParser(description='PyTorch implementation of pre-training of graph neural networks')
    parser.add_argument('--device', type=int, default=7,
                        help='which gpu to use if any (default: 0)')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='input batch size for training (default: 256)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='number of epochs to train (default: 100)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='learning rate (default: 0.001)')
    parser.add_argument('--decay', type=float, default=0,
                        help='weight decay (default: 0)')
    parser.add_argument('--num_layer', type=int, default=5,
                        help='number of GNN message passing layers (default: 5).')
    parser.add_argument('--emb_dim', type=int, default=300,
                        help='embedding dimensions (default: 300)')
    parser.add_argument('--dropout_ratio', type=float, default=0,
                        help='dropout ratio (default: 0)')
    parser.add_argument('--sample_node_rate', type=float, default=0.5,
                        help='Masked node ratio in a motif (default: 0.5)')
    parser.add_argument('--mask_edge', type=int, default=0,
                        help='whether to mask edges or not together with atoms')
    parser.add_argument('--JK', type=str, default="last",
                        help='how the node features are combined across layers. last, sum, max or concat')
    parser.add_argument('--dataset', type=str, default = 'zinc_standard_agent_motif', help='root directory of dataset for pretraining')
    parser.add_argument('--input_model_file', type=str, default = '', help='filename to output the model')
    parser.add_argument('--output_model_file', type=str, default = 'test', help='filename to output the model')
    parser.add_argument('--gnn_type', type=str, default="gin")
    parser.add_argument('--seed', type=int, default=0, help = "Seed for splitting dataset.")
    parser.add_argument('--num_workers', type=int, default = 8, help='number of workers for dataset loading')
    parser.add_argument('--save_interval', type=int, default = 10, help='how many epochs to wait before saving model')

    # for motif masking
    parser.add_argument('--num_motif', type=int, default=35082, help='number of motifs')
    parser.add_argument('--motif_rate', type=float, default=0.3, help='mask atom rate')
    # add scoreGenerator
    parser.add_argument("--sc_num_layers_mlp", type=int, default=2)
    parser.add_argument("--sc_alpha_mlp", type = float, default=1.0)
    parser.add_argument("--sc_type", type = str, default="gin")
    parser.add_argument("--alpha", type = float, default=0.5)
    parser.add_argument("--sc_pooling", type = str, default = "mean")

    args = parser.parse_args()

    wandb.init(
        # set the wandb project where this run will be logged
        project="MolSSL-project",
        entity="jnyang-sbu",
        name=f"Motif_pred_gin_Learn_{args.output_model_file}+{args.dataset}",
        # track hyperparameters and run metadata
        config={
        "learning_rate": args.lr,
        "architecture": args.gnn_type,
        "dataset": args.dataset,
        "epochs": args.epochs,
        }
    )

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    
    dataset = MoleculeDataset("./dataset/" + args.dataset, dataset=args.dataset) 
    loader = DataLoaderMasking(dataset, batch_size=args.batch_size, shuffle=True, num_workers = args.num_workers)
    model = GNN(args.num_layer, args.emb_dim, JK = args.JK, drop_ratio = args.dropout_ratio, gnn_type = args.gnn_type).to(device)
    # scoreGenerator：1层GNN
    gnnGenerator = GNN(1, args.emb_dim, JK=args.JK, drop_ratio=args.dropout_ratio, gnn_type = args.gnn_type).to(device)
    # scoreGenerator：多层MLP
    mlpGenerator = MLP(args.sc_num_layers_mlp, args.emb_dim, JK=args.JK, drop_ratio=args.dropout_ratio).to(device)

    if not args.input_model_file == "":
        model.gnn.from_pretrained(args.input_model_file)

    linear_pred_motifs = torch.nn.Linear(args.emb_dim, args.num_motif).to(device)
    
    model_list = [model, linear_pred_motifs, gnnGenerator, mlpGenerator]

    #set up optimizers
    optimizer_model = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.decay)
    optimizer_linear_pred_motifs = optim.Adam(linear_pred_motifs.parameters(), lr=args.lr, weight_decay=args.decay)
    optimizer_gnnGenerator = optim.Adam(gnnGenerator.parameters(), lr=args.lr, weight_decay=args.decay)
    optimizer_mlpGenerator = optim.Adam(mlpGenerator.parameters(), lr=args.lr, weight_decay=args.decay)

    optimizer_list = [optimizer_model, optimizer_linear_pred_motifs, optimizer_gnnGenerator, optimizer_mlpGenerator]


    checkpoint_dir = "./pretrain_model"
    output_model_file = f"{formatted_date}_Motif_pred_gin_Learn_{args.output_model_file}"
    model_file_dir = os.path.join(checkpoint_dir, output_model_file)
    if not os.path.exists(model_file_dir):
        os.makedirs(model_file_dir)

    for epoch in range(1, args.epochs+1):
        print("====epoch " + str(epoch))
        train_loss_motif, train_acc_motif = train(args, epoch, model_list, loader, optimizer_list, device)
        print(f"Training loss: {train_loss_motif}, motif label accuracy: {train_acc_motif}")

        wandb.log({"total_loss": train_loss_motif, "motif_acc": train_acc_motif})
        if epoch % args.save_interval == 0:
            torch.save(model.state_dict(), f"{model_file_dir}/{output_model_file}_epoch_{epoch}.pth")


    torch.save(model.state_dict(), f"{model_file_dir}/{output_model_file}_final.pth")

if __name__ == "__main__":
    main()
