import torch
from torchvision.models import resnet18

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse

from loader import MoleculeDataset
from dataloader import DataLoaderMaskingPred
from torch_geometric.loader import DataLoader

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from tqdm import tqdm
import numpy as np

from model import GNN, GNN_graphpred, DiscreteGNN
from sklearn.metrics import roc_auc_score, roc_curve

from splitters import scaffold_split, random_split, random_scaffold_split
import pandas as pd
import os
import shutil
from tensorboardX import SummaryWriter
import wandb
from pretrain_MAM import VectorQuantizer 

from datetime import datetime

current_date = datetime.now()
formatted_date = current_date.strftime("%m%d")


criterion = nn.BCEWithLogitsLoss(reduction = "none")

# function to find the best threshold for binary classification
def find_best_threshold(pred, true_label):
    pred = pred.cpu().numpy()
    true_label = true_label.cpu().numpy()
    # find the best threshold for each task
    best_threshold = np.zeros(pred.shape[1])
    # for each task, find the best threshold
    for i in range(pred.shape[1]):
        fpr, tpr, thresholds = roc_curve(true_label[:,i], pred[:,i])
        J = tpr - fpr
        ix = np.argmax(J)
        best_threshold[i] = thresholds[ix]
    best_threshold -= 1e-6
    return torch.from_numpy(best_threshold)

def train(args, epoch, model, device, loader, optimizer):
    model.train()
    if args.seed == 1:
        epoch_iter = tqdm(loader, desc=f"[Seed {args.seed}] Epoch {epoch}")
    else:
        epoch_iter = loader
    for step, batch in enumerate(epoch_iter):
        batch = batch.to(device)
        pred, node_representation = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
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
        # epoch_iter.set_description(f"Epoch: {epoch} tloss: {loss:.4f}")


def eval(args, model, device, loader, test = False, find_threshold = False, threshold = None):
    model.eval()
    if args.seed == 1:
        data_iter = tqdm(loader, desc=f"[Seed {args.seed}] Eval")
    else:
        data_iter = loader
    y_true = []
    y_scores = []
    true_ids = {}

    # Create lists to store the true labels and the predicted labels for the whole validation set
    if find_threshold:
        all_logits = []
        all_labels = []

    if test and find_threshold:
        raise ValueError("Should not set test and find_threshold as True simultaneously.")

    for step, batch in enumerate(data_iter):
        batch = batch.to(device)

        with torch.no_grad():
            pred, _ = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)

        true_label = batch.y.view(pred.shape)

        y_true.append(true_label)
        y_scores.append(pred)
        if find_threshold:
            all_logits.append(pred.detach().cpu())
            all_labels.append(true_label.detach().cpu())


        if test:
            ids = batch.id.cpu()
            if step == 0:
                for task_idx in range(pred.shape[1]):
                    true_ids[task_idx+1] = set()
            pred_label = torch.sign(pred-threshold.to(pred.device)) # threshold should be determined by previous validation set
            correct_mask = (true_label == pred_label).cpu()
            # for each task, find the correctly classified molecules
            for task_idx in range(pred.shape[1]):
                correct_ids = ids[correct_mask[:,task_idx]]
                true_ids[task_idx+1].update(set(correct_ids.tolist()))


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

    if find_threshold:
        all_logits = torch.cat(all_logits, dim = 0)
        all_labels = torch.cat(all_labels, dim = 0)

        best_threshold = find_best_threshold(all_logits, all_labels)
        return sum(roc_list)/len(roc_list), best_threshold
    elif test:
        return sum(roc_list)/len(roc_list), true_ids #y_true.shape[1]
    else:
        return sum(roc_list)/len(roc_list)



def main(args=None):
    # Training settings


    torch.manual_seed(args.runseed)
    np.random.seed(args.runseed)
    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")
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
    elif args.dataset == "pkis-lok-slk":
        num_tasks = 2
    elif args.dataset in ["pkis-kit", "pkis-ret", "pkis-egfr"]:
        num_tasks = 1
    elif args.dataset == "zinc_standard_agent_motif":
        num_tasks = 1
    else:
        raise ValueError("Invalid dataset name.")

    #set up dataset
    dataset = MoleculeDataset("./dataset/" + args.dataset, dataset=args.dataset)
    print(dataset)

    ## wandb initialization    
    wandb.init(
    # set the wandb project where this run will be logged
    project="MolSSL-project-ft",
    entity="jnyang-sbu",
    name=f"{formatted_date}_{args.input_model_file}_{args.dataset}_{args.dropout_ratio}_{args.batch_size}_{args.runseed}",
    group=f"{args.input_model_file}",
    # track hyperparameters and run metadata
    config={
    "device": args.device,
    "random_seed": args.runseed,
    "learning_rate": args.lr,
    "architecture": args.gnn_type,
    "dataset": args.dataset,
    "epochs": args.epochs,
    "batch_size": args.batch_size,
    "num_task": num_tasks,
    "split": args.split,
    "pretrained_model": args.input_model_file,
    },
    reinit=True,
    )

    if args.split == "scaffold":
        smiles_list = pd.read_csv('./dataset/' + args.dataset + '/processed/smiles.csv', header=None)[0].tolist()
        train_dataset, valid_dataset, test_dataset = scaffold_split(dataset, smiles_list, null_value=0, frac_train=0.8,frac_valid=0.1, frac_test=0.1)
        print("scaffold")
    elif args.split == "random":
        train_dataset, valid_dataset, test_dataset = random_split(dataset, null_value=0, frac_train=0.8,frac_valid=0.1, frac_test=0.1, seed = args.seed)
        print("random")
    elif args.split == "random_scaffold":
        smiles_list = pd.read_csv('./dataset/' + args.dataset + '/processed/smiles.csv', header=None)[0].tolist()
        train_dataset, valid_dataset, test_dataset = random_scaffold_split(dataset, smiles_list, null_value=0, frac_train=0.8,frac_valid=0.1, frac_test=0.1, seed = args.seed)
        print("random scaffold")
    else:
        raise ValueError("Invalid split option.")

    print('++++++++++', train_dataset[0])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers = args.num_workers)
    val_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, num_workers = args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers = args.num_workers)
    # save the total number of molecules in train, valid, test set
    num_dataset = {'train': len(train_dataset), 'valid': len(valid_dataset), 'test': len(test_dataset)}
    if not os.path.exists(f"downstream_results/{args.dataset}/"):
        os.makedirs(f"downstream_results/{args.dataset}/")
    torch.save(num_dataset, f"downstream_results/{args.dataset}/num_data.pth")
    #set up model
    model = GNN_graphpred(args.num_layer, args.emb_dim, num_tasks, JK = args.JK, drop_ratio = args.dropout_ratio, graph_pooling = args.graph_pooling, gnn_type = args.gnn_type)
    if not args.input_model_file == "":
        print('Not from scratch')
        model.from_pretrained('collect_model/{}.pth'.format(args.input_model_file))

    print("Using device:", device)

    # freeze gnn models if probe is true
    if args.probe:
        for param in model.gnn.parameters():
            param.requires_grad = False
    
    model.to(device)

    #set up optimizer
    #different learning rate for different part of GNN
    model_param_group = []
    model_param_group.append({"params": model.gnn.parameters()})
    if args.graph_pooling == "attention":
        model_param_group.append({"params": model.pool.parameters(), "lr":args.lr*args.lr_scale})
    model_param_group.append({"params": model.graph_pred_linear.parameters(), "lr":args.lr*args.lr_scale})
    optimizer = optim.Adam(model_param_group, lr=args.lr, weight_decay=args.decay)
    print(optimizer)

    train_acc_list = []
    val_acc_list = []
    test_acc_list = []

    for epoch in range(1, args.epochs+1):
        print("====epoch " + str(epoch))
        
        train(args, epoch, model, device, train_loader, optimizer)

        print("====Evaluation")
        if args.eval_train:
            train_acc = eval(args, model, device, train_loader)
        else:
            print("omit the training accuracy computation")
            train_acc = 0

        ## used for normal evaluation
        val_acc = eval(args, model, device, val_loader)
        test_acc = eval(args, model, device, test_loader)

        print("train: %f val: %f test: %f" %(train_acc, val_acc, test_acc))
        wandb.log({"train_auc": train_acc, "val_auc": val_acc, "test_auc": test_acc})
        val_acc_list.append(val_acc)
        test_acc_list.append(test_acc)
        train_acc_list.append(train_acc)
    

    probe_name = ""
    if args.probe:
        probe_name = "_probe"
    # save the finetuned model for explainer comparison
    if args.input_model_file == "":
        file_name = "no_pretrain"
    else:
        file_name = args.input_model_file
    if args.save_ft_model:
        if not os.path.exists("./fted_model_w_seed/"):
            os.makedirs("./fted_model_w_seed/")
        torch.save(model.gnn.state_dict(), f"./fted_model_w_seed/{file_name}_{args.dataset}{probe_name}_{args.seed}_ft.pth")
        torch.save(model.graph_pred_linear.state_dict(), f"./fted_model_w_seed/{file_name}_{args.dataset}{probe_name}_{args.seed}_pred_head_ft.pth")



    print('Best epoch:', val_acc_list.index(max(val_acc_list)))
    print('Best auc: ', test_acc_list[val_acc_list.index(max(val_acc_list))])



    exp_path = os.getcwd() + '/1_formal_results_class/{}_{}_{}_{}{}_results/{}/'.format(formatted_date, file_name,
                                                                                     args.batch_size, args.dropout_ratio, probe_name, 
                                                                                     args.dataset)
    if not os.path.exists(exp_path):
        os.makedirs(exp_path)


    df = pd.DataFrame({'train':train_acc_list,'valid':val_acc_list,'test':test_acc_list})
    df.to_csv(exp_path + 'seed{}.csv'.format(args.runseed))

    logs = 'Dataset:{}, Seed:{}, Best Epoch:{}, Best Acc:{:.5f}'.format(args.dataset, args.runseed, val_acc_list.index(max(val_acc_list)), test_acc_list[val_acc_list.index(max(val_acc_list))])
    with open(exp_path + '{}_log.csv'.format(args.dataset),'a+') as f:
        f.write('\n')
        f.write(logs)



def get_args():
    parser = argparse.ArgumentParser(description='PyTorch implementation of pre-training of graph neural networks')
    parser.add_argument('--device', type=int, default=7,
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
    parser.add_argument('--gnn_type', type=str, default="gin")
    parser.add_argument('--dataset', type=str, default = 'hiv', help='root directory of dataset. For now, only classification.')
    parser.add_argument('--input_model_file', type=str, default = '', help='filename to read the model (if there is any)')
    parser.add_argument('--filename', type=str, default = '', help='output filename')
    parser.add_argument('--split', type = str, default="scaffold", help = "random or scaffold or random_scaffold")
    parser.add_argument('--eval_train', type=int, default = 1, help='evaluating training or not')
    parser.add_argument('--num_workers', type=int, default = 0, help='number of workers for dataset loading')
    parser.add_argument('--probe', type=int, default = 0, help='whether to use probe or not')
    parser.add_argument('--save_ft_model', type=int, default = 0, help='whether to save the finetuned model or not')
    parser.add_argument("--num_seeds", type=int, default=5, help="number of seeds to use")
    args = parser.parse_args()
    return args

def run_with_args(seed, base_args):
    import copy
    args = copy.deepcopy(base_args)
    args.seed = seed
    args.runseed = seed
    main(args)


import multiprocessing as mp
mp.set_start_method("spawn", force=True)

if __name__ == "__main__":
    import copy
    args = get_args()

    # list of seeds to use for multiprocessing
    seeds = [i+1 for i in range(args.num_seeds)]

    if args.num_seeds > 1:
        # multiprocessing mode
        processes = []
        for i, seed in enumerate(seeds):
            new_args = copy.deepcopy(args)
            new_args.seed = seed
            new_args.runseed = seed
            p = mp.Process(target=main, args=(new_args,))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()
    else:
        # single seed mode
        args.seed = 1
        args.runseed = 1
        main(args)