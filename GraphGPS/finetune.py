import argparse

from graphgps.masking.custom_dataset import MoleculeDataset
from torch_geometric.loader import DataLoader
from torch.utils.data import Subset
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from tqdm import tqdm
import numpy as np

from graphgps.masking.model import GNN, GNN_graphpred
from sklearn.metrics import roc_auc_score

from graphgps.masking.splitters import scaffold_split, random_split, random_scaffold_split

from torch_geometric.graphgym.cmd_args import parse_args
from graphgps.config.custom_config import load_cfg, set_cfg
from torch_geometric.graphgym.config import cfg
from pathlib import Path


import pandas as pd
import os
import shutil
import wandb

from datetime import datetime

current_date = datetime.now()
formatted_date = current_date.strftime("%m%d")

criterion = nn.BCEWithLogitsLoss(reduction = "none")

from graphgps.masking.util import MaskAtom
def train(args, model, device, loader, optimizer):
    model.train()

    for step, batch in enumerate(tqdm(loader, desc="Iteration")):
        batch = batch.to(device)
        pred = model(batch)
        y = batch.y.view(pred.shape).to(torch.float64)

        #Whether y is non-null or not.
        is_valid = y**2 > 0
        #Loss matrix
        loss_mat = criterion(pred.double(), (y+1)/2)
        #loss matrix after removing null target
        loss_mat = torch.where(is_valid, loss_mat, torch.zeros(loss_mat.shape).to(loss_mat.device).to(loss_mat.dtype))
            
        optimizer.zero_grad()
        loss = torch.sum(loss_mat)/torch.sum(is_valid)
        loss.backward()

        optimizer.step()


def eval(args, model, device, loader):
    model.eval()
    y_true = []
    y_scores = []

    for step, batch in enumerate(tqdm(loader, desc="Iteration")):
        batch = batch.to(device)

        with torch.no_grad():
            # pred = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            pred = model(batch)

        y_true.append(batch.y.view(pred.shape))
        y_scores.append(pred)

    y_true = torch.cat(y_true, dim = 0).cpu().numpy()
    y_scores = torch.cat(y_scores, dim = 0).cpu().numpy()

    roc_list = []
    for i in range(y_true.shape[1]):
        #AUC is only defined when there is at least one positive data.
        if np.sum(y_true[:,i] == 1) > 0 and np.sum(y_true[:,i] == -1) > 0:
            is_valid = y_true[:,i]**2 > 0
            roc_list.append(roc_auc_score((y_true[is_valid,i] + 1)/2, y_scores[is_valid,i]))

    if len(roc_list) < y_true.shape[1]:
        print("Some target is missing!")
        print("Missing ratio: %f" %(1 - float(len(roc_list))/y_true.shape[1]))

    return sum(roc_list)/len(roc_list) #y_true.shape[1]

import copy
@torch.no_grad()
def eval_chem(args, model, loader):
    model.eval()
    y_true = []
    y_scores = []

    for batch in loader:
        batch = copy.copy(batch)
        batch = batch.to(args.device)
        pred = model(batch)
        y_true.append(batch.y.view(pred.shape))
        y_scores.append(pred)

    y_true = torch.cat(y_true, dim=0).cpu().numpy()
    y_scores = torch.cat(y_scores, dim=0).cpu().numpy()
    roc_list = []
    for i in range(y_true.shape[1]):
        # AUC is only defined when there is at least one positive data.
        if np.sum(y_true[:, i] == 1) > 0 and np.sum(y_true[:, i] == -1) > 0:
            is_valid = y_true[:, i]**2 > 0
            roc_list.append(roc_auc_score(
                (y_true[is_valid, i] + 1)/2, y_scores[is_valid, i]))

    if len(roc_list) < y_true.shape[1]:
        print("Some target is missing!")
        print("Missing ratio: %f" % (1 - float(len(roc_list))/y_true.shape[1]))
    mean_roc = sum(roc_list) / len(roc_list)
    return mean_roc

def main():
    # Training settings
    parser = argparse.ArgumentParser(description='PyTorch implementation of pre-training of graph neural networks')
    parser.add_argument('--device', type=int, default=5,
                        help='which gpu to use if any (default: 0)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='input batch size for training (default: 32)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='number of epochs to train (default: 100)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='learning rate (default: 0.001)')
    parser.add_argument('--lr_scale', type=float, default=1,
                        help='relative learning rate for the feature extraction layer (default: 1)')
    parser.add_argument('--decay', type=float, default=0,
                        help='weight decay (default: 0)')
    parser.add_argument('--num_layer', type=int, default=5,
                        help='number of GNN message passing layers (default: 5).')
    parser.add_argument('--emb_dim', type=int, default=300,
                        help='embedding dimensions (default: 300)')
    parser.add_argument('--dropout_ratio', type=float, default=0.5,
                        help='dropout ratio (default: 0.5)')
    parser.add_argument('--graph_pooling', type=str, default="mean",
                        help='graph level pooling (sum, mean, max, set2set, attention)')
    parser.add_argument('--JK', type=str, default="last",
                        help='how the node features across layers are combined. last, sum, max or concat')
    parser.add_argument('--gnn_type', type=str, default="gine")
    parser.add_argument('--dataset', type=str, default = 'bace', help='root directory of dataset. For now, only classification.')
    parser.add_argument('--input_model_file', type=str, default = '', help='filename to read the model (if there is any)')
    parser.add_argument('--filename', type=str, default = '', help='output filename')
    parser.add_argument('--seed', type=int, default=42, help = "Seed for splitting the dataset.")
    parser.add_argument('--runseed', type=int, default=3, help = "Seed for minibatch selection, random initialization.")
    parser.add_argument('--split', type = str, default="scaffold", help = "random or scaffold or random_scaffold")
    parser.add_argument('--eval_train', type=int, default = 1, help='evaluating training or not')
    parser.add_argument('--num_workers', type=int, default = 0, help='number of workers for dataset loading')

    # diys
    # use to run on my pc
    parser.add_argument('--test', type=int, default = 0, help='whether we run on the local machine on cpu')
    # probing
    parser.add_argument('--probe', type=int, default = 1, help='whether we freeze some model parameters')
    # redo recording auc
    parser.add_argument('--redo_record', type=int, default=0, help='whether should we delete the old auc.csv')
    # name of csv file    
    parser.add_argument('--model_class', type=str, choices=['GPS-token', 'GPS', 'token', 'gnn'], default='GPS', help="the class of pretrained model")

    parser.add_argument('--cfg', dest='cfg_file', type=str, default='./configs/CustomConfig/FT.yaml', help="configuration file")

    parser.add_argument('--repeat', type=int, default=1,
                        help='The number of repeated jobs.')
    parser.add_argument('--mark_done', action='store_true',
                        help='Mark yaml as done after a job has finished.')
    parser.add_argument('opts', default=None, nargs=argparse.REMAINDER,
                        help='See graphgym/config.py for remaining options.')
    
    # sample a subset of training set 
    parser.add_argument('--fewshot_rate',type=float, default=1.0, help="Sample a subset of training set")
    args = parser.parse_args()

    set_cfg(cfg)
    load_cfg(cfg, args)

    torch.manual_seed(args.runseed)
    np.random.seed(args.runseed)
    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() and not args.test else torch.device("cpu") 
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.runseed)

    #Bunch of classification tasks
    if args.dataset == "tox21":
        num_tasks = 12
    elif args.dataset == "hiv":
        num_tasks = 1
    elif args.dataset == "pcba":
        num_tasks = 128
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
    elif args.dataset == "clintox":
        num_tasks = 2
    elif args.dataset == "pkis":
        num_tasks = 5
    else:
        raise ValueError("Invalid dataset name.")

    #set up dataset
    dataset = MoleculeDataset("dataset/" + args.dataset, dataset=args.dataset)

    print(dataset)
    wandb.init(
    # set the wandb project where this run will be logged
    project="MolSSL-project-ft",
    entity="jnyang-sbu",
    name=f"{formatted_date}_GPS_{args.input_model_file}_{args.dataset}_{args.dropout_ratio}_{args.batch_size}_{args.runseed}",
    group=f"{args.input_model_file}",
    # track hyperparameters and run metadata
    config={
    "device": args.device,
    "random_seed": args.runseed,
    "learning_rate": args.lr,
    "architecture": args.model_class,
    "dataset": args.dataset,
    "epochs": args.epochs,
    "batch_size": args.batch_size,
    "num_task": num_tasks,
    "split": args.split,
    "pretrained_model": args.input_model_file,
    },)
    
    if args.split == "scaffold":
        smiles_list = pd.read_csv('dataset/' + args.dataset + '/processed/smiles.csv', header=None)[0].tolist()
        train_dataset, valid_dataset, test_dataset = scaffold_split(dataset, smiles_list, null_value=0, frac_train=0.8,frac_valid=0.1, frac_test=0.1)
        print("scaffold")
    elif args.split == "random":
        train_dataset, valid_dataset, test_dataset = random_split(dataset, null_value=0, frac_train=0.8,frac_valid=0.1, frac_test=0.1, seed = args.seed)
        print("random")
    elif args.split == "random_scaffold":
        smiles_list = pd.read_csv('dataset/' + args.dataset + '/processed/smiles.csv', header=None)[0].tolist()
        train_dataset, valid_dataset, test_dataset = random_scaffold_split(dataset, smiles_list, null_value=0, frac_train=0.8,frac_valid=0.1, frac_test=0.1, seed = args.seed)
        print("random scaffold")
    else:
        raise ValueError("Invalid split option.")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers = args.num_workers)
    val_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, num_workers = args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers = args.num_workers)

    #set up model
    print("==============embedding dimension: ", args.emb_dim)
    model = GNN_graphpred(args.num_layer, args.emb_dim, num_tasks, 
                          JK = args.JK, drop_ratio = args.dropout_ratio, 
                          graph_pooling = args.graph_pooling, gnn_type = args.gnn_type,
                          model_class=args.model_class)
    if not args.input_model_file == "":
        model.from_pretrained('pretrained_model/'+args.input_model_file+".pt")
    
    # Freeze parameters in gnn layers if needed
    # should we include model.pool.parameters()?
    if args.probe and args.model_class=='token':
    
        for param in model.tokenizer.parameters():
            param.requires_grad = False
        for param in model.encoder.parameters():
            param.requires_grad = False
    elif args.probe and args.model_class == 'GPS':
        for param in model.gps_model.parameters():
            param.requires_grad = False
    elif args.probe and args.model_class=='gnn':
        
            for param in model.gnn.parameters():
                param.requires_grad = False
    
    model.to(device)

    #set up optimizer
    #different learning rate for different part of GNN
    model_param_group = []
    if args.model_class == 'token':
        model_param_group.append({"params": model.tokenizer.parameters()})
        model_param_group.append({"params": model.encoder.parameters()})
    elif args.model_class == 'GPS':
        model_param_group.append({"params": model.gps_model.parameters()})
    elif args.model_class=='gnn':
        model_param_group.append({"params": model.gnn.parameters()})
    if args.graph_pooling == "attention":
        model_param_group.append({"params": model.pool.parameters(), "lr":args.lr*args.lr_scale})
    model_param_group.append({"params": model.graph_pred_linear.parameters(), "lr":args.lr*args.lr_scale})
    optimizer = optim.Adam(model_param_group, lr=args.lr, weight_decay=args.decay)
    print(optimizer)

    train_auc_list = []
    val_auc_list = []
    test_auc_list = []


    best_val_auc = 0
    best_test_auc = 0
    tolerance = 0
    for epoch in range(1, args.epochs+1):
        print("====epoch " + str(epoch))
        
        train(args, model, device, train_loader, optimizer)
        # if epoch < 10: 
        #     continue
        print("====Evaluation")

        if args.eval_train:
            train_auc = eval(args, model, device, train_loader)
        else:
            print("omit the training accuracy computation")
            train_auc = 0
        val_auc = eval(args, model, device, val_loader)
        test_auc = eval(args, model, device, test_loader)

        print("train: %f val: %f test: %f" %(train_auc, val_auc, test_auc))


        wandb.log({"train_auc": train_auc, "val_auc": val_auc, "test_auc": test_auc})
        # burn-in period for BBBP due to high variance
        if args.dataset == 'bbbp' and epoch <= 10:
            continue
        val_auc_list.append(val_auc)
        test_auc_list.append(test_auc)
        train_auc_list.append(train_auc)

    print('Best epoch:', val_auc_list.index(max(val_auc_list)))
    print('Best auc: ', test_auc_list[val_auc_list.index(max(val_auc_list))])

    if args.input_model_file == "":
        exp_path = os.getcwd() + '/results_class/{}_{}_{}_{}_results/{}/'.format(formatted_date, "no_pretrain",
                                                                                     args.batch_size, args.dropout_ratio, 
                                                                                     args.dataset)
    else:
        exp_path = os.getcwd() + '/results_class/{}_{}_{}_{}_results/{}/'.format(formatted_date, args.input_model_file,
                                                                                     args.batch_size, args.dropout_ratio, 
                                                                                     args.dataset)
    if not os.path.exists(exp_path):
        os.makedirs(exp_path)


    df = pd.DataFrame({'train':train_auc_list,'valid':val_auc_list,'test':test_auc_list})
    df.to_csv(exp_path + 'seed{}.csv'.format(args.runseed))

    logs = 'Dataset:{}, Seed:{}, Best Epoch:{}, Best Acc:{:.5f}'.format(args.dataset, args.runseed, val_auc_list.index(max(val_auc_list)), test_auc_list[val_auc_list.index(max(val_auc_list))])
    with open(exp_path + '{}_log.csv'.format(args.dataset),'a+') as f:
        f.write('\n')
        f.write(logs)



if __name__ == "__main__":
    main()
