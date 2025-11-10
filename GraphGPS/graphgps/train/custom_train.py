import logging
import time

import numpy as np
import torch
from torch_geometric.graphgym.checkpoint import load_ckpt, save_ckpt, clean_ckpt
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.loss import compute_loss
from torch_geometric.graphgym.register import register_train
from torch_geometric.graphgym.utils.epoch import is_eval_epoch, is_ckpt_epoch

from graphgps.loss.subtoken_prediction_loss import subtoken_cross_entropy
from graphgps.utils import cfg_to_dict, flatten_dict, make_wandb_name
from tqdm import tqdm
from graphgps.masking.util import MaskMotifAtom, MaskAtom, MaskMotifAtom_PageRank, mse_loss, compute_random_index
import os
import time

import wandb



# temporary here
criterion = torch.nn.CrossEntropyLoss()
reg_criterion = torch.nn.MSELoss()
def compute_accuracy(pred, target):
    return float(torch.sum(torch.max(pred.detach(), dim = 1)[1] == target).cpu().item())/len(pred)


def train_epoch(logger, loader, model, optimizer, scheduler, batch_accumulation):
    model.train()
    optimizer.zero_grad()
    time_start = time.time()
    for iter, batch in enumerate(loader):
        batch.split = 'train'
        batch.to(torch.device(cfg.accelerator))
        pred, true = model(batch)
        if cfg.dataset.name == 'ogbg-code2':
            loss, pred_score = subtoken_cross_entropy(pred, true)
            _true = true
            _pred = pred_score
        else:
            loss, pred_score = compute_loss(pred, true)
            _true = true.detach().to('cpu', non_blocking=True)
            _pred = pred_score.detach().to('cpu', non_blocking=True)
        loss.backward()
        # Parameters update after accumulating gradients for given num. batches.
        if ((iter + 1) % batch_accumulation == 0) or (iter + 1 == len(loader)):
            if cfg.optim.clip_grad_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               cfg.optim.clip_grad_norm_value)
            optimizer.step()
            optimizer.zero_grad()
        logger.update_stats(true=_true,
                            pred=_pred,
                            loss=loss.detach().cpu().item(),
                            lr=scheduler.get_last_lr()[0],
                            time_used=time.time() - time_start,
                            params=cfg.params,
                            dataset_name=cfg.dataset.name)
        time_start = time.time()


def train_attrmask_epoch(loader, model_list, optimizer_list):
    gps_model, linear_pred_nodes = model_list

    mask_transform = MaskAtom(num_atom_type=cfg.gnn.num_class_head, num_edge_type=5, mask_atom_rate=cfg.gnn.mask_atom_rate, mask_edge=cfg.gnn.mask_edge)

    [model.train() for model in model_list]

    loss_accum = 0
    acc_node_accum = 0
    
    for step, batch in enumerate(tqdm(loader, desc="Iteration")):
        device = torch.device(cfg.accelerator)
        
        batch = batch.to(device)
        batch = mask_transform(batch)

        batch = gps_model(batch)
        node_rep = batch.x
        mask_node_rep = node_rep[batch.masked_atom_indices]

        pred_node = linear_pred_nodes(mask_node_rep)

        loss = criterion(pred_node, batch.mask_node_label[:,0])

        acc_node = compute_accuracy(pred_node, batch.mask_node_label[:,0])
        acc_node_accum += acc_node

        [optimizer.zero_grad() for optimizer in optimizer_list]
        loss.backward()
        [optimizer.step() for optimizer in optimizer_list]

        loss_accum += float(loss.cpu().item())

    return loss_accum/step, acc_node_accum/step


def train_solvgnn_epoch(loader, model_list, optimizer_list):
    gps_model, linear_pred_gamma = model_list

    [model.train() for model in model_list]

    loss_accum = 0

    for step, batch in enumerate(tqdm(loader, desc="Iteration")):
        device = torch.device(cfg.accelerator)
        
        batch = batch.to(device)
        if step == 0:
            batch_size = batch.batch.max().item()+1
        batch = gps_model(batch)
        node_rep = batch.x
        loss = 0  
        for i in range(max(batch.solv_indicator)+1):
            mole_node_rep = torch.sum(node_rep[batch.solv_indicator==i], dim=0)
            pred_gamma = linear_pred_gamma(mole_node_rep)
            loss += reg_criterion(pred_gamma, batch.gamma[i])

        [optimizer.zero_grad() for optimizer in optimizer_list]
        loss.backward()
        [optimizer.step() for optimizer in optimizer_list]

        loss_accum += float(loss.cpu().item())

    return loss_accum/((step+1) * batch_size)

def val_solvgnn_epoch(loader, model_list):
    gps_model, linear_pred_gamma = model_list

    [model.eval() for model in model_list]

    loss_accum = 0
    
    with torch.no_grad():
        for step, batch in enumerate(tqdm(loader, desc="Iteration")):
            device = torch.device(cfg.accelerator)
            
            batch = batch.to(device)
            if step == 0:
                batch_size = batch.batch.max().item()+1
            batch = gps_model(batch)
            node_rep = batch.x
            loss = 0  
            for i in range(max(batch.solv_indicator)+1):
                mole_node_rep = torch.sum(node_rep[batch.solv_indicator==i], dim=0)
                pred_gamma = linear_pred_gamma(mole_node_rep)
                loss += reg_criterion(pred_gamma, batch.gamma[i])

            loss_accum += float(loss.cpu().item())

    return loss_accum/((step+1) * batch_size)

from torch_geometric.nn import global_mean_pool
def train_homo_lumo_epoch(loader, model_list, optimizer_list):
    gps_model, linear_pred = model_list

    [model.train() for model in model_list]

    loss_accum = 0

    for step, batch in enumerate(tqdm(loader, desc="Iteration")):
        device = torch.device(cfg.accelerator)
        
        batch = batch.to(device)
        batch = gps_model(batch)
        node_emb = batch.x
        graph_emb = global_mean_pool(node_emb, batch.batch)
        pred = linear_pred(graph_emb)
        y = batch.y.view(pred.shape).to(torch.float64)


        loss = reg_criterion(pred.double(), y)

        [optimizer.zero_grad() for optimizer in optimizer_list]
        loss.backward()
        [optimizer.step() for optimizer in optimizer_list]

        loss_accum += float(loss.cpu().item())

    return loss_accum/(step+1)

def train_moama_epoch(loader, model_list, optimizer_list):
    gps_model, linear_pred_nodes = model_list

    [model.train() for model in model_list]

    loss_accum = 0
    acc_node_accum = 0

    iterator = tqdm(loader, desc="Iteration")
    
    for step, batch in enumerate(iterator):
        device = torch.device(cfg.accelerator)

        batch = batch.to(device)
        # orginal_x = batch.x.clone()
        batch = gps_model(batch)
        node_rep = batch.x
        mask_node_rep = node_rep[batch.masked_atom_indices_atom]

        pred_node = linear_pred_nodes(mask_node_rep)

        loss = criterion(pred_node.double(), batch.node_attr_label)
        # loss = criterion(pred_node.double(), batch.mask_node_label[:,0])

        acc_node = compute_accuracy(pred_node, batch.mask_node_label[:, 0])
        acc_node_accum += acc_node

        iterator.set_description(f"Epoch: {step} tloss: {loss:.4f} tacc: {acc_node:.4f}")

        [optimizer.zero_grad() for optimizer in optimizer_list]
        loss.backward()
        [optimizer.step() for optimizer in optimizer_list]

        loss_accum += float(loss.cpu().item())

    return loss_accum/(step+1), acc_node_accum/(step+1)


def train_mam_epoch(epoch, model_list, tokenizer, dataset, optimizer_list):
    from graphgps.mam_env.dataloader import DataLoaderMaskingPred

    gps_model, linear_pred_atoms1 = model_list

    [model.train() for model in model_list]
    tokenizer.eval()

    loss_accum = 0
    acc_node_accum = 0
    import copy

    dataset1 = dataset.shuffle()
    loader1 = DataLoaderMaskingPred(dataset1, batch_size=cfg.train.batch_size, shuffle = False, num_workers = cfg.train.num_workers, 
                                    mask_rate=0.15, mask_edge=0)

    epoch_iter = tqdm(loader1, desc="Iteration", total=len(loader1))
    for step, batch in enumerate(epoch_iter):
        device = torch.device(cfg.accelerator)

        batch1 = batch.to(device)
        

        with torch.no_grad():
            batch_origin_x = copy.deepcopy(batch1.x)
            batch_origin_x[batch1.masked_atom_indices] = batch1.mask_node_label
            batch_origin_edge = copy.deepcopy(batch1.edge_attr)

            atom_ids = tokenizer.get_codebook_indices(batch_origin_x, batch1.edge_index, batch_origin_edge)
            labels1 = atom_ids[batch1.masked_atom_indices]
        
        batch1 = gps_model(batch1)
        node_rep1 = batch1.x


        pred_node1 = linear_pred_atoms1(node_rep1[batch1.masked_atom_indices])
        loss_mask = criterion(pred_node1.double(), labels1)

        acc_node1 = compute_accuracy(pred_node1, labels1)
        acc_node = acc_node1
        acc_node_accum += acc_node

        loss = loss_mask

        [optimizer.zero_grad() for optimizer in optimizer_list]
        loss.backward()
        [optimizer.step() for optimizer in optimizer_list]

        loss_accum += float(loss.cpu().item())
        epoch_iter.set_description(f"Epoch: {epoch} tloss: {loss:.4f} tacc: {acc_node:.4f}")

    return loss_accum/(step+1), acc_node_accum/(step+1)

def train_mam_vq_epoch(epoch, model_list, tokenizer, codebook, dataset, optimizer_list):
    from graphgps.mam_env.dataloader import DataLoaderMaskingPred

    gps_model, linear_pred_atoms1 = model_list

    [model.train() for model in model_list]
    codebook.eval()

    loss_accum = 0
    acc_node_accum = 0
    import copy

    dataset1 = dataset.shuffle()
    loader1 = DataLoaderMaskingPred(dataset1, batch_size=cfg.train.batch_size, shuffle = False, num_workers = cfg.train.num_workers, 
                                    mask_rate=0.15, mask_edge=0)

    epoch_iter = tqdm(loader1, desc="Iteration", total=len(loader1))
    for step, batch in enumerate(epoch_iter):
        device = torch.device(cfg.accelerator)
        batch1 = batch.to(device)        

        with torch.no_grad():
            batch_origin_x = copy.deepcopy(batch1.x)
            batch_origin_x[batch1.masked_atom_indices] = batch1.mask_node_label
            batch_origin_edge = copy.deepcopy(batch1.edge_attr)

            h_nodes = tokenizer(batch_origin_x, batch1.edge_index, batch_origin_edge)
            atom_ids = codebook.get_code_indices(h_nodes)
            labels1 = atom_ids[batch1.masked_atom_indices]
        
        batch1 = gps_model(batch1)
        node_rep1 = batch1.x


        pred_node1 = linear_pred_atoms1(node_rep1[batch1.masked_atom_indices])
        loss_mask = criterion(pred_node1.double(), labels1)

        acc_node1 = compute_accuracy(pred_node1, labels1)
        acc_node = acc_node1
        acc_node_accum += acc_node

        loss = loss_mask

        [optimizer.zero_grad() for optimizer in optimizer_list]
        loss.backward()
        [optimizer.step() for optimizer in optimizer_list]

        loss_accum += float(loss.cpu().item())
        epoch_iter.set_description(f"Epoch: {epoch} tloss: {loss:.4f} tacc: {acc_node:.4f}")

    return loss_accum/(step+1), acc_node_accum/(step+1)

def train_motif_pred_epoch(loader, model_list, optimizer_list):
    gps_model, linear_pred_motifs = model_list

    mask_transform = MaskMotifAtom(num_motif_type = cfg.gnn.num_class_head,motif_rate = cfg.gnn.motif_rate, 
                                        num_atom_type=119, num_edge_type=5, 
                                        mask_atom_rate=cfg.gnn.mask_atom_rate, mask_edge=cfg.gnn.mask_edge)

    [model.train() for model in model_list]

    loss_accum = 0
    acc_motif_accum = 0
    
    iterator = tqdm(loader, desc="Iteration")

    for step, batch in enumerate(iterator):
        device = torch.device(cfg.accelerator)
        
        batch = batch.to(device)
        batch = mask_transform(batch, sample_node_subgraph = True)

        batch = gps_model(batch)
        node_rep = batch.x

        filler_vector = torch.zeros(1,cfg.gnn.dim_inner).to(device)
        node_rep_fill = torch.cat([node_rep, filler_vector], dim=0)

        mask_motif_atom_rep = node_rep_fill[batch.masked_motif_atom_tensor]
        mask_motif_rep = torch.sum(mask_motif_atom_rep, dim = 1)

        pred_motif = linear_pred_motifs(mask_motif_rep)

        loss = criterion(pred_motif.double(), batch.masked_motif_labels)
        
        acc_motif = compute_accuracy(pred_motif, batch.masked_motif_labels)
        acc_motif_accum += acc_motif

        iterator.set_description(f"Epoch: {step} tloss: {loss:.4f} tacc: {acc_motif:.4f}")

        [optimizer.zero_grad() for optimizer in optimizer_list]
        loss.backward()
        [optimizer.step() for optimizer in optimizer_list]

        loss_accum += float(loss.cpu().item())


        
    return loss_accum/step, acc_motif_accum/step

def train_motif_pred_atom_epoch(loader, model_list, optimizer_list):
    gps_model, linear_pred_atoms = model_list

    mask_transform = MaskMotifAtom(num_motif_type = cfg.gnn.num_class_head,motif_rate = cfg.gnn.motif_rate, 
                                        num_atom_type=119, num_edge_type=5, 
                                        mask_atom_rate=cfg.gnn.mask_atom_rate, mask_edge=cfg.gnn.mask_edge)

    [model.train() for model in model_list]

    loss_accum = 0
    acc_atom_accum = 0

    iterator = tqdm(loader, desc="Iteration")
    
    for step, batch in enumerate(iterator):
        device = torch.device(cfg.accelerator)
        
        batch = batch.to(device)
        batch = mask_transform(batch, sample_node_subgraph = True)

        batch = gps_model(batch)
        node_rep = batch.x

        pred_node = linear_pred_atoms(node_rep[batch.masked_atom_indices])

        loss = criterion(pred_node.double(), batch.mask_node_label[:,0])
        
        # accuracy for atom
        acc_atom = compute_accuracy(pred_node, batch.mask_node_label[:,0])
        acc_atom_accum += acc_atom

        iterator.set_description(f"Epoch: {step} tloss: {loss:.4f} tacc: {acc_atom:.4f}")

        [optimizer.zero_grad() for optimizer in optimizer_list]
        loss.backward()
        [optimizer.step() for optimizer in optimizer_list]

        loss_accum += float(loss.cpu().item())

        
    return loss_accum/(step+1), acc_atom_accum/(step+1)

def train_motif_pred_pagerank_epoch(loader, model_list, optimizer_list, epoch):
    gps_model, linear_pred_motifs = model_list

    mask_transform = MaskMotifAtom_PageRank(num_motif_type = cfg.gnn.num_class_head,motif_rate = cfg.gnn.motif_rate, 
                                        alpha = 0.25, max_epoch = cfg.optim.max_epoch,
                                        num_atom_type=119, num_edge_type=5, 
                                        mask_atom_rate=cfg.gnn.mask_atom_rate, mask_edge=cfg.gnn.mask_edge)

    [model.train() for model in model_list]

    loss_accum = 0
    acc_motif_accum = 0
    
    for step, batch in enumerate(tqdm(loader, desc="Iteration")):
        device = torch.device(cfg.accelerator)
        
        batch = batch.to(device)
        batch = mask_transform(batch, epoch, sample_node_subgraph = True)

        batch = gps_model(batch)
        node_rep = batch.x

        filler_vector = torch.zeros(1,cfg.gnn.dim_inner).to(device)
        node_rep_fill = torch.cat([node_rep, filler_vector], dim=0)

        mask_motif_atom_rep = node_rep_fill[batch.masked_motif_atom_tensor]
        mask_motif_rep = torch.sum(mask_motif_atom_rep, dim = 1)

        pred_motif = linear_pred_motifs(mask_motif_rep)

        loss = criterion(pred_motif.double(), batch.masked_motif_labels)
        
        acc_motif = compute_accuracy(pred_motif, batch.masked_motif_labels)
        acc_motif_accum += acc_motif

        [optimizer.zero_grad() for optimizer in optimizer_list]
        loss.backward()
        [optimizer.step() for optimizer in optimizer_list]

        loss_accum += float(loss.cpu().item())


        
    return loss_accum/step, acc_motif_accum/step

# StructMAE-L
from torch_geometric.nn.pool.select.topk import topk
from functools import partial
import torch.nn.functional as F

def mask_generate(cfg, batch, gnn_generator, mlp_generator, device, epoch, 
                  sc_alpha_mlp=1.0, sc_pooling='mean', alpha=0.5):
        score_gnn_rep = gnn_generator(batch.x, batch.edge_index, batch.edge_attr)
        score_mlp_rep = mlp_generator(batch.x)
        scores = score_gnn_rep + sc_alpha_mlp * score_mlp_rep
        # scores = score_gnn_rep
        # 节点特征是多维的，要转化成分数，需要进行pooling操作
        if sc_pooling == 'mean':
            scores = scores.mean(dim = 1)
        elif sc_pooling == "sum":
            scores = scores.sum(dim = 1)
        elif sc_pooling == 'max':
            scores = scores.max(dim = 1)
        else:
            raise ValueError("Wrong sc_pooling")
        # 归一化
        scores = torch.sigmoid(scores).to(device)

        num_nodes = batch.x.size()[0]
        tmp_mask_rate = cfg.gnn.mask_atom_rate * np.sqrt(epoch / cfg.optim.max_epoch)
        throw_nodes_first = topk(scores, tmp_mask_rate, batch.batch).to(device) 
        tmp_scores = torch.rand(num_nodes, device=device)
        tmp_scores[throw_nodes_first] += alpha
        masked_atom_indices = topk(tmp_scores, cfg.gnn.mask_atom_rate, batch.batch).to(device) 
        return masked_atom_indices, num_nodes, scores


def train_structmaeL_epoch(cfg, loader, model_list, optimizer_list, epoch):
    gps_model, linear_pred_atom, gnn_generator, mlp_generator = model_list
    device = torch.device(cfg.accelerator)

    [model.train() for model in model_list]

    loss_accum = 0
    acc_node_accum = 0

    # to replace the masked node
    num_atom_type = 119

    epoch_iter = tqdm(loader, desc="Iteration")


    for step, oribatch in enumerate(epoch_iter):
        oribatch = oribatch.to(device)
        batch = oribatch.clone()
        masked_atom_indices, num_nodes, scores = mask_generate(cfg, oribatch, gnn_generator, mlp_generator, device, epoch)
        all_indices = torch.arange(num_nodes).to(device)
        keep_nodes = all_indices[~torch.isin(all_indices, masked_atom_indices)].to(device)
        if(len(masked_atom_indices) == 0):
            print("No node to mask!")
            continue

        mask_node_label = batch.x[masked_atom_indices].clone().to(device)

        batch.x[masked_atom_indices,:] = torch.tensor([num_atom_type, 0]).to(device)

        batch = gps_model(batch)
        node_rep = batch.x
        node_rep_clone = node_rep.clone() # avoid in-place operation
        # original way of passing gradients via scores
        # node_rep_clone[keep_nodes] *= scores.view(scores.shape[0], -1)[keep_nodes]
        mask_node_rep = node_rep_clone[masked_atom_indices]
        mask_scores = scores.view(scores.shape[0], -1)[masked_atom_indices]
        # get a vector of one, which has the gradient of mask_scores
        mask_scores_one = torch.ones_like(mask_scores).to(device) - mask_scores.detach() + mask_scores

        # key step of gradient passing towards the generators
        mask_node_rep *= mask_scores_one

        pred_node = linear_pred_atom(mask_node_rep)
        loss = criterion(pred_node, mask_node_label[:,0])

        acc_node = compute_accuracy(pred_node, mask_node_label[:,0])
        acc_node_accum += acc_node
        
        [optimizer.zero_grad() for optimizer in optimizer_list]
        loss.backward()
        [optimizer.step() for optimizer in optimizer_list]

        loss_accum += float(loss.cpu().item())
        epoch_iter.set_description(f"train_loss: {loss.item():.4f}, train_acc: {acc_node:.4f}")

    return loss_accum/step, acc_node_accum/step


def train_structmaeP_epoch(loader, model_list, optimizer_list):
    gps_model, linear_pred_atom = model_list
    [model.train() for model in model_list]
    
    loss_accum = 0
    acc_node_accum = 0

    epoch_iter = tqdm(loader, desc="Iteration")
    for step, batch in enumerate(epoch_iter):
        device = torch.device(cfg.accelerator)

        batch = batch.to(device)
        batch = gps_model(batch)

        node_rep = batch.x

        ## loss for nodes
        mask_node_rep = node_rep[batch.masked_atom_indices]

        pred_node = linear_pred_atom(mask_node_rep)

        loss = criterion(pred_node, batch.mask_node_label[:,0])

        acc_node = compute_accuracy(pred_node, batch.mask_node_label[:,0])
        acc_node_accum += acc_node

        [optimizer.zero_grad() for optimizer in optimizer_list]
        loss.backward()
        [optimizer.step() for optimizer in optimizer_list]

        loss_accum += float(loss.cpu().item())
        epoch_iter.set_description(f"train_loss: {loss.item():.4f} train_acc: {acc_node:.4f}")

    return loss_accum/step , acc_node_accum/step

@torch.no_grad()
def eval_epoch(logger, loader, model, split='val'):
    model.eval()
    time_start = time.time()
    for batch in loader:
        batch.split = split
        batch.to(torch.device(cfg.accelerator))
        if cfg.gnn.head == 'inductive_edge':
            pred, true, extra_stats = model(batch)
        else:
            pred, true = model(batch)
            extra_stats = {}
        if cfg.dataset.name == 'ogbg-code2':
            loss, pred_score = subtoken_cross_entropy(pred, true)
            _true = true
            _pred = pred_score
        else:
            loss, pred_score = compute_loss(pred, true)
            _true = true.detach().to('cpu', non_blocking=True)
            _pred = pred_score.detach().to('cpu', non_blocking=True)
        logger.update_stats(true=_true,
                            pred=_pred,
                            loss=loss.detach().cpu().item(),
                            lr=0, time_used=time.time() - time_start,
                            params=cfg.params,
                            dataset_name=cfg.dataset.name,
                            **extra_stats)
        time_start = time.time()


@register_train('custom')
def custom_train(loggers, loaders, model, optimizer, scheduler):
    """
    Customized training pipeline.

    Args:
        loggers: List of loggers
        loaders: List of loaders
        model: GNN model
        optimizer: PyTorch optimizer
        scheduler: PyTorch learning rate scheduler

    """
    start_epoch = 0
    if cfg.train.auto_resume:
        start_epoch = load_ckpt(model, optimizer, scheduler,
                                cfg.train.epoch_resume)
    if start_epoch == cfg.optim.max_epoch:
        logging.info('Checkpoint found, Task already done')
    else:
        logging.info('Start from epoch %s', start_epoch)

    if cfg.wandb.use:
        try:
            import wandb
        except:
            raise ImportError('WandB is not installed.')
        if cfg.wandb.name == '':
            wandb_name = make_wandb_name(cfg)
        else:
            wandb_name = cfg.wandb.name
        run = wandb.init(entity=cfg.wandb.entity, project=cfg.wandb.project,
                         name=wandb_name)
        run.config.update(cfg_to_dict(cfg))

    num_splits = len(loggers)
    split_names = ['val', 'test']
    full_epoch_times = []
    perf = [[] for _ in range(num_splits)]
    for cur_epoch in range(start_epoch, cfg.optim.max_epoch):
        start_time = time.perf_counter()
        train_epoch(loggers[0], loaders[0], model, optimizer, scheduler,
                    cfg.optim.batch_accumulation)
        perf[0].append(loggers[0].write_epoch(cur_epoch))

        if is_eval_epoch(cur_epoch):
            for i in range(1, num_splits):
                eval_epoch(loggers[i], loaders[i], model,
                           split=split_names[i - 1])
                perf[i].append(loggers[i].write_epoch(cur_epoch))
        else:
            for i in range(1, num_splits):
                perf[i].append(perf[i][-1])

        val_perf = perf[1]
        if cfg.optim.scheduler == 'reduce_on_plateau':
            scheduler.step(val_perf[-1]['loss'])
        else:
            scheduler.step()
        full_epoch_times.append(time.perf_counter() - start_time)
        # Checkpoint with regular frequency (if enabled).
        if cfg.train.enable_ckpt and not cfg.train.ckpt_best \
                and is_ckpt_epoch(cur_epoch):
            save_ckpt(model, optimizer, scheduler, cur_epoch)

        if cfg.wandb.use:
            run.log(flatten_dict(perf), step=cur_epoch)

        # Log current best stats on eval epoch.
        if is_eval_epoch(cur_epoch):
            best_epoch = np.array([vp['loss'] for vp in val_perf]).argmin()
            best_train = best_val = best_test = ""
            if cfg.metric_best != 'auto':
                # Select again based on val perf of `cfg.metric_best`.
                m = cfg.metric_best
                best_epoch = getattr(np.array([vp[m] for vp in val_perf]),
                                     cfg.metric_agg)()
                if m in perf[0][best_epoch]:
                    best_train = f"train_{m}: {perf[0][best_epoch][m]:.4f}"
                else:
                    # Note: For some datasets it is too expensive to compute
                    # the main metric on the training set.
                    best_train = f"train_{m}: {0:.4f}"
                best_val = f"val_{m}: {perf[1][best_epoch][m]:.4f}"
                best_test = f"test_{m}: {perf[2][best_epoch][m]:.4f}"

                if cfg.wandb.use:
                    bstats = {"best/epoch": best_epoch}
                    for i, s in enumerate(['train', 'val', 'test']):
                        bstats[f"best/{s}_loss"] = perf[i][best_epoch]['loss']
                        if m in perf[i][best_epoch]:
                            bstats[f"best/{s}_{m}"] = perf[i][best_epoch][m]
                            run.summary[f"best_{s}_perf"] = \
                                perf[i][best_epoch][m]
                        for x in ['hits@1', 'hits@3', 'hits@10', 'mrr']:
                            if x in perf[i][best_epoch]:
                                bstats[f"best/{s}_{x}"] = perf[i][best_epoch][x]
                    run.log(bstats, step=cur_epoch)
                    run.summary["full_epoch_time_avg"] = np.mean(full_epoch_times)
                    run.summary["full_epoch_time_sum"] = np.sum(full_epoch_times)
            # Checkpoint the best epoch params (if enabled).
            if cfg.train.enable_ckpt and cfg.train.ckpt_best and \
                    best_epoch == cur_epoch:
                save_ckpt(model, optimizer, scheduler, cur_epoch)
                if cfg.train.ckpt_clean:  # Delete old ckpt each time.
                    clean_ckpt()
            logging.info(
                f"> Epoch {cur_epoch}: took {full_epoch_times[-1]:.1f}s "
                f"(avg {np.mean(full_epoch_times):.1f}s) | "
                f"Best so far: epoch {best_epoch}\t"
                f"train_loss: {perf[0][best_epoch]['loss']:.4f} {best_train}\t"
                f"val_loss: {perf[1][best_epoch]['loss']:.4f} {best_val}\t"
                f"test_loss: {perf[2][best_epoch]['loss']:.4f} {best_test}"
            )
            if hasattr(model, 'trf_layers'):
                # Log SAN's gamma parameter values if they are trainable.
                for li, gtl in enumerate(model.trf_layers):
                    if torch.is_tensor(gtl.attention.gamma) and \
                            gtl.attention.gamma.requires_grad:
                        logging.info(f"    {gtl.__class__.__name__} {li}: "
                                     f"gamma={gtl.attention.gamma.item()}")
    logging.info(f"Avg time per epoch: {np.mean(full_epoch_times):.2f}s")
    logging.info(f"Total train loop time: {np.sum(full_epoch_times) / 3600:.2f}h")
    for logger in loggers:
        logger.close()
    if cfg.train.ckpt_clean:
        clean_ckpt()
    # close wandb
    if cfg.wandb.use:
        run.finish()
        run = None

    logging.info('Task done, results saved in %s', cfg.run_dir)

@register_train('motif_pred')
def train_motif_pred(loader, model_list, optimizer_list):
    """
    Customized training pipeline.

    Args:
        loader: loader for customized zinc dataset
        model_list: GNN model
        optimizer_list: PyTorch optimizer
    """
    start_epoch = 0

    model_name_list = ['gps_model', 'pred_head']
    # for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
    #     load_ckpt_simple(model, optimizer, start_epoch, model_name)

    for epoch in range(start_epoch, cfg.optim.max_epoch):
        print(f"===============epoch {epoch}")
        train_loss, motif_acc= train_motif_pred_epoch(loader, model_list, optimizer_list)
        
        if cfg.train.enable_ckpt and (epoch % cfg.train.ckpt_period == 0):
            for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
                save_ckpt_simple(model, optimizer, epoch, model_name)
        print(f"Training loss: {train_loss} motif label accuracy: {motif_acc}")
        wandb.log({"total_loss": train_loss, "motif_acc": motif_acc})

    if cfg.train.save_final_model:
        for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
            save_ckpt_simple(model, optimizer, 'final', model_name)

@register_train('motif_atom_pred')
def train_motif_atom_pred(loader, model_list, optimizer_list):
    """
    Customized training pipeline.

    Args:
        loader: loader for customized zinc dataset
        model_list: GNN model
        optimizer_list: PyTorch optimizer
    """
    start_epoch = 0

    model_name_list = ['gps_model', 'pred_head']
    # for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
    #     load_ckpt_simple(model, optimizer, start_epoch, model_name)

    for epoch in range(start_epoch, cfg.optim.max_epoch):
        print(f"===============epoch {epoch}")
        train_loss, atom_acc= train_motif_pred_atom_epoch(loader, model_list, optimizer_list)
        
        if cfg.train.enable_ckpt and (epoch % cfg.train.ckpt_period == 0):
            for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
                save_ckpt_simple(model, optimizer, epoch, model_name)
        print(f"Training loss: {train_loss} atom label accuracy: {atom_acc}")
        wandb.log({"total_loss": train_loss, "atom_acc": atom_acc})

    if cfg.train.save_final_model:
        for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
            save_ckpt_simple(model, optimizer, 'final', model_name)

@register_train('motif_pred_pagerank')
def train_motif_pred(loader, model_list, optimizer_list):
    """
    Customized training pipeline.

    Args:
        loader: loader for customized zinc dataset
        model_list: GNN model
        optimizer_list: PyTorch optimizer
    """
    start_epoch = 0

    model_name_list = ['gps_model', 'pred_head']
    # for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
    #     load_ckpt_simple(model, optimizer, start_epoch, model_name)

    for epoch in range(start_epoch, cfg.optim.max_epoch):
        print(f"===============epoch {epoch}")
        train_loss, motif_acc= train_motif_pred_pagerank_epoch(loader, model_list, optimizer_list, epoch)
        
        if cfg.train.enable_ckpt and (epoch % cfg.train.ckpt_period == 0):
            for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
                save_ckpt_simple(model, optimizer, epoch, model_name)
        print(f"Training loss: {train_loss} motif label accuracy: {motif_acc}")
        wandb.log({"total_loss": train_loss, "motif_acc": motif_acc})

    if cfg.train.save_final_model:
        for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
            save_ckpt_simple(model, optimizer, 'final', model_name)

@register_train('attrmask')
def train_attrmask(loader, model_list, optimizer_list):
    """
    Customized training pipeline.

    Args:
        loader: loader for customized zinc dataset
        model_list: GNN model
        optimizer_list: PyTorch optimizer
    """
    start_epoch = 0
    model_name_list = ['gps_model', 'pred_head']
    # for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
    #     load_ckpt_simple(model, optimizer, start_epoch, model_name)

    for epoch in range(start_epoch, cfg.optim.max_epoch):
        print(f"===============epoch {epoch}")
        train_loss, node_acc = train_attrmask_epoch(loader, model_list, optimizer_list)

        if cfg.train.enable_ckpt and (epoch % cfg.train.ckpt_period == 0):
            for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
                save_ckpt_simple(model, optimizer, epoch, model_name)
        print(f"Training loss: {train_loss} node prediction accuracy: {node_acc}")
        wandb.log({"total_loss": train_loss, "node_acc": node_acc})

    if cfg.train.save_final_model:
        for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
            save_ckpt_simple(model, optimizer, 'final', model_name)

@register_train('moama')
def train_moama(loader, model_list, optimizer_list):
    """
    Customized training pipeline.

    Args:
        loader: loader for customized zinc dataset
        model_list: GNN model
        optimizer_list: PyTorch optimizer
    """
    start_epoch = 0
    model_name_list = ['gps_model', 'pred_head']
    # for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
    #     load_ckpt_simple(model, optimizer, start_epoch, model_name)

    for epoch in range(start_epoch, cfg.optim.max_epoch):
        print(f"===============epoch {epoch}")
        train_loss, node_acc = train_moama_epoch(loader, model_list, optimizer_list)

        if cfg.train.enable_ckpt and (epoch % cfg.train.ckpt_period == 0):
            for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
                save_ckpt_simple(model, optimizer, epoch, model_name)
        print(f"Training loss: {train_loss} node prediction accuracy: {node_acc}")
        wandb.log({"total_loss": train_loss, "node_acc": node_acc})

    if cfg.train.save_final_model:
        for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
            save_ckpt_simple(model, optimizer, 'final', model_name)

@register_train('mam')
def train_mam(model_list, dataset, optimizer_list):
    from graphgps.mam_env.model import DiscreteGNN
    device = torch.device(cfg.accelerator)
    tokenizer = DiscreteGNN(cfg.gnn.num_layer, cfg.gnn.dim_inner, 512, gnn_type = "gin").to(device)
    tokenizer.from_pretrained(f"./checkpoints/vqencoder.pth")

    start_epoch = 0
    model_name_list = ['gps_model', 'pred_head1', 'pred_head2']
    # for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
    #     load_ckpt_simple(model, optimizer, start_epoch, model_name)
    for epoch in range(start_epoch, cfg.optim.max_epoch):
        print(f"===============epoch {epoch}")
        train_loss, node_acc = train_mam_epoch(epoch, model_list, tokenizer, dataset, optimizer_list)

        if cfg.train.enable_ckpt and (epoch % cfg.train.ckpt_period == 0):
            for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
                save_ckpt_simple(model, optimizer, epoch, model_name)
        print(f"Training loss: {train_loss} node prediction accuracy: {node_acc}")
        wandb.log({"total_loss": train_loss, "node_acc": node_acc})


@register_train('mam-vq')
def train_mam_vq(model_list, dataset, optimizer_list):
    from graphgps.mam_env.model import DiscreteGNN, VectorQuantizer
    device = torch.device(cfg.accelerator)
    tokenizer = DiscreteGNN(cfg.gnn.num_layer, cfg.gnn.dim_inner, 512, gnn_type = "gin").to(device)
    tokenizer.from_pretrained(f"./checkpoints/vqencoder.pth")
    tokenizer.to(device)
    codebook = VectorQuantizer(cfg.gnn.dim_inner, 512, commitment_cost = 0.25)
    codebook.from_pretrained(f"./checkpoints/vqquantizer.pth")
    codebook.to(device)
    start_epoch = 0
    model_name_list = ['gps_model', 'pred_head']
    # for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
    #     load_ckpt_simple(model, optimizer, start_epoch, model_name)
    for epoch in range(start_epoch, cfg.optim.max_epoch):
        print(f"===============epoch {epoch}")
        train_loss, node_acc = train_mam_vq_epoch(epoch, model_list, tokenizer, codebook, dataset, optimizer_list)

        if cfg.train.enable_ckpt and (epoch % cfg.train.ckpt_period == 0):
            for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
                save_ckpt_simple(model, optimizer, epoch, model_name)
        print(f"Training loss: {train_loss} node prediction accuracy: {node_acc}")
        wandb.log({"total_loss": train_loss, "node_acc": node_acc})

@register_train('StructMAE-L')
def train_structmaeL(loader, model_list, optimizer_list):
    """
    Customized training pipeline.

    Args:
        loader: loader for customized zinc dataset
        model_list: GNN model
        optimizer_list: PyTorch optimizer
    """
    start_epoch = 0
    # gps_model, linear_pred_atom, gnn_generator, mlp_generator
    model_name_list = ['gps_model', 'pred_head', 'gnn_generator', 'mlp_generator']
    # for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
    #     load_ckpt_simple(model, optimizer, start_epoch, model_name)

    for epoch in range(start_epoch, cfg.optim.max_epoch):
        print(f"===============epoch {epoch}")
        train_loss, node_acc = train_structmaeL_epoch(cfg, loader, model_list, optimizer_list, epoch)

        if cfg.train.enable_ckpt and (epoch % cfg.train.ckpt_period == 0):
            for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
                save_ckpt_simple(model, optimizer, epoch, model_name)
        print(f"Training loss: {train_loss} node prediction accuracy: {node_acc}")
        wandb.log({"total_loss": train_loss, "node_acc": node_acc})

    if cfg.train.save_final_model:
        for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
            save_ckpt_simple(model, optimizer, 'final', model_name)


@register_train('StructMAE-P')
def train_structmaeP(loader, model_list, optimizer_list):
    """
    Customized training pipeline.

    Args:
        loader: loader for customized zinc dataset
        model_list: GNN model
        optimizer_list: PyTorch optimizer
    """
    start_epoch = 0
    model_name_list = ['gps_model', 'pred_head']
    # for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
    #     load_ckpt_simple(model, optimizer, start_epoch, model_name)

    for epoch in range(start_epoch, cfg.optim.max_epoch):
        print(f"===============epoch {epoch}")
        train_loss, node_acc = train_structmaeP_epoch(loader, model_list, optimizer_list)

        if cfg.train.enable_ckpt and (epoch % cfg.train.ckpt_period == 0):
            for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
                save_ckpt_simple(model, optimizer, epoch, model_name)
        print(f"Training loss: {train_loss} node prediction accuracy: {node_acc}")
        wandb.log({"total_loss": train_loss, "node_acc": node_acc})

    if cfg.train.save_final_model:
        for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
            save_ckpt_simple(model, optimizer, 'final', model_name)


@register_train('solvgnn')
def train_solvgnn(train_loader, val_loader, model_list, optimizer_list, cv_index):
    """
    Cross-validation training pipeline for SolvGNN.

    Args:
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        model_list: GNN model
        optimizer_list: PyTorch optimizer
    """
    start_epoch = 0
    model_name_list = ['gps_model', 'pred_head']
    # for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
    #     load_ckpt_simple(model, optimizer, start_epoch, model_name)

    best_val_loss = 1000000

    for epoch in range(start_epoch, cfg.optim.max_epoch):
        print(f"===============epoch {epoch}")
        train_loss = train_solvgnn_epoch(train_loader, model_list, optimizer_list)

        val_loss = val_solvgnn_epoch(val_loader, model_list)

        is_best = val_loss < best_val_loss
        best_val_loss = min(val_loss, best_val_loss)
        if cfg.train.enable_ckpt and is_best:
            for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
                save_ckpt_simple(model, optimizer, epoch, f"{model_name}_cv{cv_index}")
        print(f"Training loss: {train_loss}, Validation loss: {val_loss}")
        wandb.log({"total_loss": train_loss, "val_loss": val_loss})


@register_train('pretrain_fgps')
def pretrain_fgps(train_loader, model_list, optimizer_list):
    """
    Pre-training pipeline for F-GPS.

    Args:
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        model_list: GNN model
        optimizer_list: PyTorch optimizer
    """
    start_epoch = 0
    model_name_list = ['gps_model', 'pred_head']
    # for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
    #     load_ckpt_simple(model, optimizer, start_epoch, model_name)


    for epoch in range(start_epoch, cfg.optim.max_epoch):
        print(f"===============epoch {epoch}")
        train_loss = train_homo_lumo_epoch(train_loader, model_list, optimizer_list)
        print(f"Training loss: {train_loss}")
        wandb.log({"total_loss": train_loss})

    if cfg.train.enable_ckpt:
        for model, optimizer, model_name in zip(model_list, optimizer_list, model_name_list):
            save_ckpt_simple(model, optimizer, epoch, f"{model_name}")

def save_ckpt_simple(model, optimizer, epoch, model_name):
    """
    Save model checkpoint.

    Args:
        model: The model to save.
        optimizer: The optimizer with current state.
        epoch: Current epoch or identifier for the checkpoint.
    """
    state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }

    output_model_name = f'{cfg.train.output_model_file}_motif_{cfg.gnn.motif_rate}_mask_{cfg.gnn.mask_atom_rate}_LR_{cfg.optim.base_lr}_emb_{cfg.gnn.dim_inner}_layers_{cfg.gt.layers}'

    model_collection_dir = 'model_collection'
    if not os.path.exists(model_collection_dir):
        os.makedirs(model_collection_dir)

    output_model_path = os.path.join(model_collection_dir, output_model_name)
    if not os.path.exists(output_model_path):
        os.makedirs(output_model_path)

    ## add epoch back if run other experiments
    torch.save(state, os.path.join(output_model_path, f'{output_model_name}_{model_name}_epoch_{epoch}.pt'))


def load_ckpt_simple(model, optimizer, epoch, model_name):
    """
    Load model and optimizer states from a checkpoint.

    Args:
        model: The model to load the state into.
        optimizer: The optimizer to load the state into.
        epoch: The epoch from which to load the checkpoint.
        model_name: The name of the model.

    Returns:
        The epoch number from which training should be resumed.
    """
    output_model_name = cfg.train.output_model_file
    checkpoint_path = f'model_collection/{output_model_name}/{output_model_name}_{model_name}_epoch_{epoch}.pt'
    
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Checkpoint loaded from epoch {checkpoint['epoch']}")
        return checkpoint['epoch']
    else:
        print("No checkpoint found.")
        return 0


@register_train('inference-only')
def inference_only(loggers, loaders, model, optimizer=None, scheduler=None):
    """
    Customized pipeline to run inference only.

    Args:
        loggers: List of loggers
        loaders: List of loaders
        model: GNN model
        optimizer: Unused, exists just for API compatibility
        scheduler: Unused, exists just for API compatibility
    """
    num_splits = len(loggers)
    split_names = ['train', 'val', 'test']
    perf = [[] for _ in range(num_splits)]
    cur_epoch = 0
    start_time = time.perf_counter()

    for i in range(0, num_splits):
        eval_epoch(loggers[i], loaders[i], model,
                   split=split_names[i])
        perf[i].append(loggers[i].write_epoch(cur_epoch))

    best_epoch = 0
    best_train = best_val = best_test = ""
    if cfg.metric_best != 'auto':
        # Select again based on val perf of `cfg.metric_best`.
        m = cfg.metric_best
        if m in perf[0][best_epoch]:
            best_train = f"train_{m}: {perf[0][best_epoch][m]:.4f}"
        else:
            # Note: For some datasets it is too expensive to compute
            # the main metric on the training set.
            best_train = f"train_{m}: {0:.4f}"
        best_val = f"val_{m}: {perf[1][best_epoch][m]:.4f}"
        best_test = f"test_{m}: {perf[2][best_epoch][m]:.4f}"

    logging.info(
        f"> Inference | "
        f"train_loss: {perf[0][best_epoch]['loss']:.4f} {best_train}\t"
        f"val_loss: {perf[1][best_epoch]['loss']:.4f} {best_val}\t"
        f"test_loss: {perf[2][best_epoch]['loss']:.4f} {best_test}"
    )
    logging.info(f'Done! took: {time.perf_counter() - start_time:.2f}s')
    for logger in loggers:
        logger.close()


@register_train('PCQM4Mv2-inference')
def ogblsc_inference(loggers, loaders, model, optimizer=None, scheduler=None):
    """
    Customized pipeline to run inference on OGB-LSC PCQM4Mv2.

    Args:
        loggers: Unused, exists just for API compatibility
        loaders: List of loaders
        model: GNN model
        optimizer: Unused, exists just for API compatibility
        scheduler: Unused, exists just for API compatibility
    """
    from ogb.lsc import PCQM4Mv2Evaluator
    evaluator = PCQM4Mv2Evaluator()

    num_splits = 3
    split_names = ['valid', 'test-dev', 'test-challenge']
    assert len(loaders) == num_splits, "Expecting 3 particular splits."

    # Check PCQM4Mv2 prediction targets.
    logging.info(f"0 ({split_names[0]}): {len(loaders[0].dataset)}")
    assert(all([not torch.isnan(d.y)[0] for d in loaders[0].dataset]))
    logging.info(f"1 ({split_names[1]}): {len(loaders[1].dataset)}")
    assert(all([torch.isnan(d.y)[0] for d in loaders[1].dataset]))
    logging.info(f"2 ({split_names[2]}): {len(loaders[2].dataset)}")
    assert(all([torch.isnan(d.y)[0] for d in loaders[2].dataset]))

    model.eval()
    for i in range(num_splits):
        all_true = []
        all_pred = []
        for batch in loaders[i]:
            batch.to(torch.device(cfg.accelerator))
            pred, true = model(batch)
            all_true.append(true.detach().to('cpu', non_blocking=True))
            all_pred.append(pred.detach().to('cpu', non_blocking=True))
        all_true, all_pred = torch.cat(all_true), torch.cat(all_pred)

        if i == 0:
            input_dict = {'y_pred': all_pred.squeeze(),
                          'y_true': all_true.squeeze()}
            result_dict = evaluator.eval(input_dict)
            logging.info(f"{split_names[i]}: MAE = {result_dict['mae']}")  # Get MAE.
        else:
            input_dict = {'y_pred': all_pred.squeeze()}
            evaluator.save_test_submission(input_dict=input_dict,
                                           dir_path=cfg.run_dir,
                                           mode=split_names[i])


@ register_train('log-attn-weights')
def log_attn_weights(loggers, loaders, model, optimizer=None, scheduler=None):
    """
    Customized pipeline to inference on the test set and log the attention
    weights in Transformer modules.

    Args:
        loggers: Unused, exists just for API compatibility
        loaders: List of loaders
        model (torch.nn.Module): GNN model
        optimizer: Unused, exists just for API compatibility
        scheduler: Unused, exists just for API compatibility
    """
    import os.path as osp
    from torch_geometric.loader.dataloader import DataLoader
    from graphgps.utils import unbatch, unbatch_edge_index

    start_time = time.perf_counter()

    # The last loader is a test set.
    l = loaders[-1]
    # To get a random sample, create a new loader that shuffles the test set.
    loader = DataLoader(l.dataset, batch_size=l.batch_size,
                        shuffle=True, num_workers=0)

    output = []
    # batch = next(iter(loader))  # Run one random batch.
    for b_index, batch in enumerate(loader):
        bsize = batch.batch.max().item() + 1  # Batch size.
        if len(output) >= 128:
            break
        print(f">> Batch {b_index}:")

        X_orig = unbatch(batch.x.cpu(), batch.batch.cpu())
        batch.to(torch.device(cfg.accelerator))
        model.eval()
        model(batch)

        # Unbatch to individual graphs.
        X = unbatch(batch.x.cpu(), batch.batch.cpu())
        edge_indices = unbatch_edge_index(batch.edge_index.cpu(),
                                          batch.batch.cpu())
        graphs = []
        for i in range(bsize):
            graphs.append({'num_nodes': len(X[i]),
                           'x_orig': X_orig[i],
                           'x_final': X[i],
                           'edge_index': edge_indices[i],
                           'attn_weights': []  # List with attn weights in layers from 0 to L-1.
                           })

        # Iterate through GPS layers and pull out stored attn weights.
        for l_i, (name, module) in enumerate(model.model.layers.named_children()):
            if hasattr(module, 'attn_weights'):
                print(l_i, name, module.attn_weights.shape)
                for g_i in range(bsize):
                    # Clip to the number of nodes in this graph.
                    # num_nodes = graphs[g_i]['num_nodes']
                    # aw = module.attn_weights[g_i, :num_nodes, :num_nodes]
                    aw = module.attn_weights[g_i]
                    graphs[g_i]['attn_weights'].append(aw.cpu())
        output += graphs

    logging.info(
        f"[*] Collected a total of {len(output)} graphs and their "
        f"attention weights for {len(output[0]['attn_weights'])} layers.")

    # Save the graphs and their attention stats.
    save_file = osp.join(cfg.run_dir, 'graph_attn_stats.pt')
    logging.info(f"Saving to file: {save_file}")
    torch.save(output, save_file)

    logging.info(f'Done! took: {time.perf_counter() - start_time:.2f}s')
