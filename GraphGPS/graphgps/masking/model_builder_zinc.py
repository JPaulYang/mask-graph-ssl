from model import GNN, GNNDecoder_v2, MaskTopK, MLP
import torch
from graphgps.network.gps_model import GPSModel, FeatureEncoder, GPSTokenizer, GPSEncoder, GPSDecoder
# from torch_geometric.graphgym.config import cfg

def create_model_list_zinc(cfg):
    device = cfg.accelerator

    if cfg.model.builder == "emb_pred":
        feature_encoder = FeatureEncoder(dim_in = cfg.gnn.dim_inner).to(device)
        tokenizer = GPSTokenizer(dim_in = cfg.gnn.dim_inner).to(device)
        encoder = GPSEncoder(dim_in = cfg.gnn.dim_inner).to(device)
        decoder = GPSDecoder(dim_in = cfg.gnn.dim_inner).to(device)
        model_list = [feature_encoder, tokenizer, encoder, decoder]

    elif cfg.model.builder == "pred":
        gps_model = GPSModel(dim_in = cfg.gnn.dim_inner).to(device)
        linear_pred_head = torch.nn.Linear(cfg.gnn.dim_inner, cfg.gnn.num_class_head).to(device)
        # linear_pred_head = torch.nn.Linear(cfg.gnn.dim_inner, 1).to(device)
        model_list = [gps_model, linear_pred_head]

    elif cfg.model.builder == "StructMAE-L":
        gps_model = GPSModel(dim_in = cfg.gnn.dim_inner).to(device)
        linear_pred_head = torch.nn.Linear(cfg.gnn.dim_inner, cfg.gnn.num_class_head).to(device)
        gnn_generator = GNN(1, cfg.gnn.dim_inner, JK="last", drop_ratio=0, gnn_type = "gin").to(device)
        mlp_generator = MLP(2, cfg.gnn.dim_inner, JK="last", drop_ratio=0).to(device)
        model_list = [gps_model, linear_pred_head, gnn_generator, mlp_generator]

    elif cfg.model.builder == "pred2":
        gps_model = GPSModel(dim_in = cfg.gnn.dim_inner).to(device)
        linear_pred_head1 = torch.nn.Linear(cfg.gnn.dim_inner, cfg.gnn.num_class_head).to(device)
        linear_pred_head2 = torch.nn.Linear(cfg.gnn.dim_inner, cfg.gnn.num_class_head).to(device)
        model_list = [gps_model, linear_pred_head1, linear_pred_head2]

    elif cfg.model.builder == "learn_mask_pred":
        mask_learner = MaskTopK(emb_dim=cfg.gnn.dim_inner, mask_rate=cfg.gnn.motif_rate).to(device)
        gps_model = GPSModel(dim_in = cfg.gnn.dim_inner).to(device)
        linear_pred_head = torch.nn.Linear(cfg.gnn.dim_inner, cfg.gnn.num_class_head).to(device)
        model_list = [mask_learner, gps_model, linear_pred_head]
    
    elif cfg.model.builder == "cl":
        gps_model = GPSModel(dim_in = cfg.gnn.dim_inner).to(device)
        model_list = [gps_model]

    elif cfg.model.builder == "topo_reconstruct":
        gps_model = GPSModel(dim_in = cfg.gnn.dim_inner).to(device)
        linear_pred_head = torch.nn.Linear(cfg.gnn.dim_inner, cfg.gnn.num_class_head).to(device)
        gps_decoder = GPSDecoder(dim_in = cfg.gnn.dim_inner).to(device)
        ffn_topo = torch.nn.Sequential(torch.nn.Linear(cfg.gnn.dim_inner, 2*cfg.gnn.dim_inner), 
                        torch.nn.ReLU(), torch.nn.Linear(2*cfg.gnn.dim_inner, 50)).to(device)
        model_list = [gps_model, linear_pred_head, gps_decoder, ffn_topo]
    elif cfg.model.builder == "learn_topo_reconstruct":
        mask_learner = MaskTopK(emb_dim=cfg.gnn.dim_inner, mask_rate=cfg.gnn.motif_rate).to(device)
        gps_model = GPSModel(dim_in = cfg.gnn.dim_inner).to(device)
        linear_pred_head = torch.nn.Linear(cfg.gnn.dim_inner, cfg.gnn.num_class_head).to(device)
        gps_decoder = GPSDecoder(dim_in = cfg.gnn.dim_inner).to(device)
        ffn_topo = torch.nn.Sequential(torch.nn.Linear(cfg.gnn.dim_inner, 2*cfg.gnn.dim_inner), 
                        torch.nn.ReLU(), torch.nn.Linear(2*cfg.gnn.dim_inner, 50)).to(device)
        model_list = [mask_learner, gps_model, linear_pred_head, gps_decoder, ffn_topo]
    elif cfg.model.builder == "topo_context":
        mask_learner = MaskTopK(emb_dim=cfg.gnn.dim_inner, mask_rate=cfg.gnn.motif_rate).to(device)
        gps_model = GPSModel(dim_in = cfg.gnn.dim_inner).to(device)
        linear_pred_head = torch.nn.Linear(cfg.gnn.dim_inner, cfg.gnn.num_class_head).to(device)
        linear_pred_context_motifs = torch.nn.Linear(cfg.gnn.dim_inner+50, cfg.gnn.num_class_head).to(device)
        model_list = [mask_learner, gps_model, linear_pred_head, linear_pred_context_motifs]
    return model_list
