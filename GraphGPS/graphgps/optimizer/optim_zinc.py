import torch.optim as optim

def create_optimizer_zinc(model_list, cfg):
    optimizer_list = []
    if 'learn' in cfg.model.builder:
        optimizer_list.append(optim.Adam(model_list[0].parameters(), lr=0.1*cfg.optim.base_lr, weight_decay=cfg.optim.weight_decay))
        for model in model_list[1:]:
            optimizer_list.append(optim.Adam(model.parameters(), lr=cfg.optim.base_lr, weight_decay=cfg.optim.weight_decay))
    else:
        for model in model_list:
            optimizer_list.append(optim.Adam(model.parameters(), lr=cfg.optim.base_lr, weight_decay=cfg.optim.weight_decay))
    
    return optimizer_list