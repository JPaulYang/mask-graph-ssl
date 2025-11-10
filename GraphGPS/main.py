import datetime
import os
import torch
import logging


import graphgps  # noqa, register custom modules
from graphgps.agg_runs import agg_runs
from graphgps.optimizer.extra_optimizers import ExtendedSchedulerConfig

from torch_geometric.graphgym.cmd_args import parse_args
from torch_geometric.graphgym.config import (cfg, makedirs_rm_exist)
from torch_geometric.graphgym.optim import OptimizerConfig
from torch_geometric.graphgym.register import train_dict

from graphgps.config.custom_config import load_cfg, set_cfg


torch.backends.cuda.matmul.allow_tf32 = True  # Default False in PyTorch 1.12+
torch.backends.cudnn.allow_tf32 = True  # Default True

## customized parts
from graphgps.masking.loader import create_loader, create_loader_moama, \
                                    create_loader_pagerank
from graphgps.masking.model_builder_zinc import create_model_list_zinc
from graphgps.optimizer.optim_zinc import create_optimizer_zinc
import wandb

def new_optimizer_config(cfg):
    return OptimizerConfig(optimizer=cfg.optim.optimizer,
                           base_lr=cfg.optim.base_lr,
                           weight_decay=cfg.optim.weight_decay,
                           momentum=cfg.optim.momentum)


def new_scheduler_config(cfg):
    return ExtendedSchedulerConfig(
        scheduler=cfg.optim.scheduler,
        steps=cfg.optim.steps, lr_decay=cfg.optim.lr_decay,
        max_epoch=cfg.optim.max_epoch, reduce_factor=cfg.optim.reduce_factor,
        schedule_patience=cfg.optim.schedule_patience, min_lr=cfg.optim.min_lr,
        num_warmup_epochs=cfg.optim.num_warmup_epochs,
        train_mode=cfg.train.mode, eval_period=cfg.train.eval_period)


def custom_set_out_dir(cfg, cfg_fname, name_tag):
    """Set custom main output directory path to cfg.
    Include the config filename and name_tag in the new :obj:`cfg.out_dir`.

    Args:
        cfg (CfgNode): Configuration node
        cfg_fname (string): Filename for the yaml format configuration file
        name_tag (string): Additional name tag to identify this execution of the
            configuration file, specified in :obj:`cfg.name_tag`
    """
    run_name = os.path.splitext(os.path.basename(cfg_fname))[0]
    run_name += f"-{name_tag}" if name_tag else ""
    cfg.out_dir = os.path.join(cfg.out_dir, run_name)


def custom_set_run_dir(cfg, run_id):
    """Custom output directory naming for each experiment run.

    Args:
        cfg (CfgNode): Configuration node
        run_id (int): Main for-loop iter id (the random seed or dataset split)
    """
    cfg.run_dir = os.path.join(cfg.out_dir, str(run_id))
    # Make output directory
    if cfg.train.auto_resume:
        os.makedirs(cfg.run_dir, exist_ok=True)
    else:
        makedirs_rm_exist(cfg.run_dir)


def run_loop_settings():
    """Create main loop execution settings based on the current cfg.

    Configures the main execution loop to run in one of two modes:
    1. 'multi-seed' - Reproduces default behaviour of GraphGym when
        args.repeats controls how many times the experiment run is repeated.
        Each iteration is executed with a random seed set to an increment from
        the previous one, starting at initial cfg.seed.
    2. 'multi-split' - Executes the experiment run over multiple dataset splits,
        these can be multiple CV splits or multiple standard splits. The random
        seed is reset to the initial cfg.seed value for each run iteration.

    Returns:
        List of run IDs for each loop iteration
        List of rng seeds to loop over
        List of dataset split indices to loop over
    """
    if len(cfg.run_multiple_splits) == 0:
        # 'multi-seed' run mode
        num_iterations = args.repeat
        seeds = [cfg.seed + x for x in range(num_iterations)]
        split_indices = [cfg.dataset.split_index] * num_iterations
        run_ids = seeds
    else:
        # 'multi-split' run mode
        if args.repeat != 1:
            raise NotImplementedError("Running multiple repeats of multiple "
                                      "splits in one run is not supported.")
        num_iterations = len(cfg.run_multiple_splits)
        seeds = [cfg.seed] * num_iterations
        split_indices = cfg.run_multiple_splits
        run_ids = split_indices
    return run_ids, seeds, split_indices


if __name__ == '__main__':
    # Load cmd line args
    args = parse_args()
    # Load config file
    set_cfg(cfg)
    load_cfg(cfg, args)
    torch.cuda.set_device(cfg.train.gpu_id)

    wandb.init(
        # set the wandb project where this run will be logged
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        name = f'{cfg.train.output_model_file}_motif_{cfg.gnn.motif_rate}_mask_{cfg.gnn.mask_atom_rate}_LR_{cfg.optim.base_lr}_emb_{cfg.gnn.dim_inner}_layers_{cfg.gt.layers}',
        # track hyperparameters and run metadata
        config={
        "learning_rate": cfg.optim.base_lr,
        "architecture": cfg.model.type,
        "dataset": cfg.dataset.name,
        "epochs": cfg.optim.max_epoch,
        }
    )


    # moama manually set to be True if want to use moama
    if cfg.train.mode == 'moama':
        loader = create_loader_moama(cfg)
    elif cfg.train.mode in ['mam', 'mam-vq']:
        model_list = create_model_list_zinc(cfg)
        optimizer_list = create_optimizer_zinc(model_list, cfg)
        from graphgps.masking.custom_dataset import MoleculeDataset
        dataset = MoleculeDataset("./dataset/" + cfg.dataset.name, dataset=cfg.dataset.name) 
        train_dict[cfg.train.mode](model_list, dataset, optimizer_list)
        exit()
    elif cfg.train.mode == 'StructMAE-P':
        loader = create_loader_pagerank(cfg)
    else:
        loader = create_loader(cfg)
    model_list = create_model_list_zinc(cfg)
    optimizer_list = create_optimizer_zinc(model_list, cfg)
    train_dict[cfg.train.mode](loader, model_list, optimizer_list)
