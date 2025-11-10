import torch
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree, softmax, to_dense_batch
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool, GlobalAttention, Set2Set
import torch.nn.functional as F
from torch_scatter import scatter_add
from torch_geometric.nn.inits import glorot, zeros

# topk(update: change place in new pyg environment)
from torch_geometric.nn.pool.select.topk import topk
# import a GINConv layer that does not process edge_attr
from torch_geometric.nn import GINConv, GINEConv
from util import get_activation, sample_k_different_categories, topk_each_mol

from graphgps.network.gps_model import GPSModel, FeatureEncoder, GPSTokenizer, GPSEncoder

num_atom_type = 120 #including the extra mask tokens
num_chirality_tag = 3

num_bond_type = 6 #including new bond type, removed self-loop bond
num_bond_direction = 3 


    



class GINEConv_origin(MessagePassing):
    """
    Extension of GIN aggregation to incorporate edge information by concatenation.

    Args:
        emb_dim (int): dimensionality of embeddings for nodes and edges.
        embed_input (bool): whether to embed input or not. 
        

    See https://arxiv.org/abs/1810.00826
    """
    def __init__(self, emb_dim, aggr = "add"):
        super(GINEConv_origin, self).__init__()
        #multi-layer perceptron
        self.mlp = torch.nn.Sequential(torch.nn.Linear(emb_dim, 2*emb_dim), torch.nn.ReLU(), torch.nn.Linear(2*emb_dim, emb_dim))
        self.edge_embedding1 = torch.nn.Embedding(num_bond_type, emb_dim)
        self.edge_embedding2 = torch.nn.Embedding(num_bond_direction, emb_dim)
        # modified part
        self.emb_dim = emb_dim

        torch.nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
        torch.nn.init.xavier_uniform_(self.edge_embedding2.weight.data)
        self.aggr = aggr

    def forward(self, x, edge_index, edge_attr):
        #add self loops in the edge space
        edge_index = add_self_loops(edge_index, num_nodes = x.size(0))

        #add features corresponding to self-loop edges.
        self_loop_attr = torch.zeros(x.size(0), 2)
        self_loop_attr[:,0] = 4 #bond type for self-loop edge
        self_loop_attr = self_loop_attr.to(edge_attr.device).to(edge_attr.dtype)
        edge_attr = torch.cat((edge_attr, self_loop_attr), dim = 0)

        edge_embeddings = self.edge_embedding1(edge_attr[:,0]) + self.edge_embedding2(edge_attr[:,1])

        #return self.propagate(self.aggr, edge_index, x=x, edge_attr=edge_embeddings)
        return self.propagate(edge_index[0], x=x, edge_attr=edge_embeddings)

    def message(self, x_j, edge_attr):
        return x_j + edge_attr

    def update(self, aggr_out):
        return self.mlp(aggr_out)


class GCNConv(MessagePassing):

    def __init__(self, emb_dim, aggr = "add"):
        super(GCNConv, self).__init__()

        self.emb_dim = emb_dim
        self.linear = torch.nn.Linear(emb_dim, emb_dim)
        self.edge_embedding1 = torch.nn.Embedding(num_bond_type, emb_dim)
        self.edge_embedding2 = torch.nn.Embedding(num_bond_direction, emb_dim)

        torch.nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
        torch.nn.init.xavier_uniform_(self.edge_embedding2.weight.data)

        self.aggr = aggr

    def norm(self, edge_index, num_nodes, dtype):
        ### assuming that self-loops have been already added in edge_index
        edge_weight = torch.ones((edge_index.size(1), ), dtype=dtype,
                                     device=edge_index.device)
        row, col = edge_index
        deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

        return deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]


    def forward(self, x, edge_index, edge_attr):
        #add self loops in the edge space
        edge_index = add_self_loops(edge_index, num_nodes = x.size(0))

        #add features corresponding to self-loop edges.
        self_loop_attr = torch.zeros(x.size(0), 2)
        self_loop_attr[:,0] = 4 #bond type for self-loop edge
        self_loop_attr = self_loop_attr.to(edge_attr.device).to(edge_attr.dtype)
        edge_attr = torch.cat((edge_attr, self_loop_attr), dim = 0)

        edge_embeddings = self.edge_embedding1(edge_attr[:,0]) + self.edge_embedding2(edge_attr[:,1])

        norm = self.norm(edge_index, x.size(0), x.dtype)

        x = self.linear(x)

        #return self.propagate(self.aggr, edge_index, x=x, edge_attr=edge_embeddings, norm = norm)
        return self.propagate(edge_index[0], x=x, edge_attr=edge_embeddings, norm = norm)

    def message(self, x_j, edge_attr, norm):
        return norm.view(-1, 1) * (x_j + edge_attr)


class GATConv(MessagePassing):
    def __init__(self, emb_dim, heads=2, negative_slope=0.2, aggr = "add"):
        super(GATConv, self).__init__()

        self.aggr = aggr

        self.emb_dim = emb_dim
        self.heads = heads
        self.negative_slope = negative_slope

        self.weight_linear = torch.nn.Linear(emb_dim, heads * emb_dim)
        self.att = torch.nn.Parameter(torch.Tensor(1, heads, 2 * emb_dim))

        self.bias = torch.nn.Parameter(torch.Tensor(emb_dim))

        self.edge_embedding1 = torch.nn.Embedding(num_bond_type, heads * emb_dim)
        self.edge_embedding2 = torch.nn.Embedding(num_bond_direction, heads * emb_dim)

        torch.nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
        torch.nn.init.xavier_uniform_(self.edge_embedding2.weight.data)

        self.reset_parameters()

    def reset_parameters(self):
        glorot(self.att)
        zeros(self.bias)

    def forward(self, x, edge_index, edge_attr):

        #add self loops in the edge space
        edge_index = add_self_loops(edge_index, num_nodes = x.size(0))

        #add features corresponding to self-loop edges.
        self_loop_attr = torch.zeros(x.size(0), 2)
        self_loop_attr[:,0] = 4 #bond type for self-loop edge
        self_loop_attr = self_loop_attr.to(edge_attr.device).to(edge_attr.dtype)
        edge_attr = torch.cat((edge_attr, self_loop_attr), dim = 0)

        edge_embeddings = self.edge_embedding1(edge_attr[:,0]) + self.edge_embedding2(edge_attr[:,1])

        x = self.weight_linear(x).view(-1, self.heads, self.emb_dim)
        #return self.propagate(self.aggr, edge_index, x=x, edge_attr=edge_embeddings)
        return self.propagate(edge_index[0], x=x, edge_attr=edge_embeddings)

    def message(self, edge_index, x_i, x_j, edge_attr):
        edge_attr = edge_attr.view(-1, self.heads, self.emb_dim)
        x_j += edge_attr

        alpha = (torch.cat([x_i, x_j], dim=-1) * self.att).sum(dim=-1)

        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = softmax(alpha, edge_index[0])

        return x_j * alpha.view(-1, self.heads, 1)

    def update(self, aggr_out):
        aggr_out = aggr_out.mean(dim=1)
        aggr_out = aggr_out + self.bias

        return aggr_out


class GraphSAGEConv(MessagePassing):
    def __init__(self, emb_dim, aggr = "mean"):
        super(GraphSAGEConv, self).__init__()

        self.emb_dim = emb_dim
        self.linear = torch.nn.Linear(emb_dim, emb_dim)
        self.edge_embedding1 = torch.nn.Embedding(num_bond_type, emb_dim)
        self.edge_embedding2 = torch.nn.Embedding(num_bond_direction, emb_dim)

        torch.nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
        torch.nn.init.xavier_uniform_(self.edge_embedding2.weight.data)

        self.aggr = aggr

    def forward(self, x, edge_index, edge_attr):
        #add self loops in the edge space
        edge_index = add_self_loops(edge_index, num_nodes = x.size(0))

        #add features corresponding to self-loop edges.
        self_loop_attr = torch.zeros(x.size(0), 2)
        self_loop_attr[:,0] = 4 #bond type for self-loop edge
        self_loop_attr = self_loop_attr.to(edge_attr.device).to(edge_attr.dtype)
        edge_attr = torch.cat((edge_attr, self_loop_attr), dim = 0)

        edge_embeddings = self.edge_embedding1(edge_attr[:,0]) + self.edge_embedding2(edge_attr[:,1])

        x = self.linear(x)

        #return self.propagate(self.aggr, edge_index, x=x, edge_attr=edge_embeddings)
        return self.propagate(edge_index[0], x=x, edge_attr=edge_embeddings)

    def message(self, x_j, edge_attr):
        return x_j + edge_attr

    def update(self, aggr_out):
        return F.normalize(aggr_out, p = 2, dim = -1)

# create mask learning class (Based on SAGPool)

class MaskTopK(torch.nn.Module):
    """
    Args:
    """
    # need to change the dependency of this GINEConv to the one in pyg.nn
    def __init__(self, emb_dim, mask_rate=0.15, Conv=GINEConv, num_layer = 5): #,non_liearity=torch.tanh):
        super(MaskTopK,self).__init__()
        self.emb_dim = emb_dim
        self.mask_rate = mask_rate
        self.Conv = Conv
        #self.non_linearity = non_liearity
        self.score_layer =  torch.nn.Linear(emb_dim, 1)

        self.gnn = GNN(num_layer, emb_dim, JK = "last", drop_ratio = 0, gnn_type = "gine", input_layer=True)
        
    
    def forward(self, x, edge_index, edge_attr=None, batch=None, motif_atom_tensor=None):
        if batch is None:
            batch = edge_index.new_zeros(x.size(0))
    
        node_rep_transform = self.gnn(x, edge_index, edge_attr)

        
        if motif_atom_tensor is not None:
            filler_vector = torch.zeros(1, self.emb_dim).to(x.device)
            node_rep_transform_fill = torch.cat([node_rep_transform, filler_vector], dim=0)
            motif_atom_rep = node_rep_transform_fill[motif_atom_tensor]
            motif_rep = torch.mean(motif_atom_rep, dim = 1) # sum pooling to mean pooling
            score = self.score_layer(motif_rep)
        else:
            score = self.score_layer(node_rep_transform) # size [num_nodes, emb_dim] -> [num_nodes, 1] -> [num_nodes]

        # if self.discrete_select:
        # masked_node_indices = topk(score, self.mask_rate, batch)
        # return masked_node_indices
        # else:

        # Gumbel's softmax (for differentiable sampling) 
        score_abs = torch.log10(torch.abs(score)).squeeze()
        prob_vector = F.gumbel_softmax(score_abs, tau=1, hard=False) # Try to remove this
        masked_node_indices, k_hot = sample_k_different_categories(prob_vector, self.mask_rate, batch)
        # masked_node_indices, k_hot = topk_each_mol(score_abs, self.mask_rate, batch)
        k_hot_diff = k_hot - score_abs.detach() + score_abs
        return masked_node_indices, prob_vector, k_hot_diff
        # k_hot_diff = k_hot - prob_vector.detach() + prob_vector
        # return masked_node_indices, prob_vector, k_hot_diff

class MaskTopK_v2(torch.nn.Module):
    """
    Args:
    """
    # need to change the dependency of this GINEConv to the one in pyg.nn
    def __init__(self, emb_dim, mask_rate=0.15, Conv=GINEConv, discrete_select=True): #,non_liearity=torch.tanh):
        super(MaskTopK_v2,self).__init__()
        self.emb_dim = emb_dim
        self.mask_rate = mask_rate
        self.Conv = Conv
        #self.non_linearity = non_liearity
        mlp = torch.nn.Sequential(torch.nn.Linear(emb_dim, 2*emb_dim), 
                            torch.nn.ReLU(), 
                            torch.nn.Linear(2*emb_dim, emb_dim))
        # create the score layers to 'grade' each node
        self.conv = Conv(mlp, aggr = "add")
        self.score_layer =  torch.nn.Linear(emb_dim, 1)
        self.discrete_select = discrete_select

        if self.Conv is GINEConv:
            self.edge_embedding1 = torch.nn.Embedding(num_atom_type, emb_dim)
            self.edge_embedding2 = torch.nn.Embedding(num_chirality_tag, emb_dim)
            torch.nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
            torch.nn.init.xavier_uniform_(self.edge_embedding2.weight.data)

        
    
    def forward(self, node_rep, edge_index, edge_attr=None, batch=None):
        if batch is None:
            batch = edge_index.new_zeros(node_rep.size(0))
        if isinstance(self.conv, GINEConv):
            edge_attr = self.edge_embedding1(edge_attr[:,0]) + self.edge_embedding2(edge_attr[:,1])
            node_rep_transform = self.conv(node_rep, edge_index, edge_attr) # output size [num_nodes, emb_dim]
        elif isinstance(self.conv, GINConv):
            node_rep_transform = self.conv(node_rep, edge_index)
        score = self.score_layer(node_rep_transform).squeeze() # size [num_nodes, emb_dim] -> [num_nodes, 1] -> [num_nodes]

        # sample_k_different_categories(prob_vector, k)
        # if self.discrete_select:
        masked_node_indices = topk(score, self.mask_rate, batch)
        return masked_node_indices
        # else:
        #     # Gumbel's softmax (for differentiable sampling)
        #     prob_vector = F.gumbel_softmax(score, tau=1, hard=False)
        #     masked_node_indices, k_hot = sample_k_different_categories(prob_vector, self.mask_rate, batch)
        #     k_hot_diff = k_hot - prob_vector.detach() + prob_vector
        #     return masked_node_indices, k_hot_diff

class GNN(torch.nn.Module):
    """
    

    Args:
        num_layer (int): the number of GNN layers
        emb_dim (int): dimensionality of embeddings
        JK (str): last, concat, max or sum.
        max_pool_layer (int): the layer from which we use max pool rather than add pool for neighbor aggregation
        drop_ratio (float): dropout rate
        gnn_type: gin, gine, gcn, graphsage, gat

    Output:
        node representations

    """
    def __init__(self, num_layer, emb_dim, JK = "last", drop_ratio = 0, gnn_type = "gine", input_layer=True):
        super(GNN, self).__init__()
        self.num_layer = num_layer
        self.drop_ratio = drop_ratio
        self.JK = JK

        # if self.num_layer < 2:
        #     raise ValueError("Number of GNN layers must be greater than 1.")

        self.x_embedding1 = torch.nn.Embedding(num_atom_type, emb_dim)
        self.x_embedding2 = torch.nn.Embedding(num_chirality_tag, emb_dim)

        torch.nn.init.xavier_uniform_(self.x_embedding1.weight.data)
        torch.nn.init.xavier_uniform_(self.x_embedding2.weight.data)

        self.edge_embedding1 = torch.nn.Embedding(num_bond_type, emb_dim)
        self.edge_embedding2 = torch.nn.Embedding(num_bond_direction, emb_dim)

        torch.nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
        torch.nn.init.xavier_uniform_(self.edge_embedding2.weight.data)

        ###List of MLPs
        self.gnns = torch.nn.ModuleList()
        for layer in range(num_layer):
            if gnn_type == "gine":
                mlp = torch.nn.Sequential(torch.nn.Linear(emb_dim, 2*emb_dim), 
                            torch.nn.ReLU(), torch.nn.Linear(2*emb_dim, emb_dim))
                self.gnns.append(GINEConv(nn=mlp, aggr="add"))
            elif gnn_type == "gin":
                mlp = torch.nn.Sequential(torch.nn.Linear(emb_dim, 2*emb_dim), 
                            torch.nn.ReLU(), torch.nn.Linear(2*emb_dim, emb_dim))
                self.gnns.append(GINConv(nn=mlp, aggr="add"))
            elif gnn_type == "gcn":
                self.gnns.append(GCNConv(emb_dim))
            elif gnn_type == "gat":
                self.gnns.append(GATConv(emb_dim))
            elif gnn_type == "graphsage":
                self.gnns.append(GraphSAGEConv(emb_dim))

        ###List of batchnorms
        self.batch_norms = torch.nn.ModuleList()
        for layer in range(num_layer):
            self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))
        
        self.input_layer = input_layer

    #def forward(self, x, edge_index, edge_attr):
    def forward(self, *argv):
        if len(argv) == 3:
            x, edge_index, edge_attr = argv[0], argv[1], argv[2]
        elif len(argv) == 1:
            data = argv[0]
            x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        else:
            raise ValueError("unmatched number of arguments.")
        
        if self.input_layer:
            x = self.x_embedding1(x[:,0]) + self.x_embedding2(x[:,1])
        edge_attr = self.edge_embedding1(edge_attr[:,0]) + self.edge_embedding2(edge_attr[:,1])

        h_list = [x]
        for layer in range(self.num_layer):
            # GINConv in pyg does not use edge attributes
            if isinstance(self.gnns[layer], GINEConv):
                h = self.gnns[layer](h_list[layer], edge_index, edge_attr)
            elif isinstance(self.gnns[layer], GINConv):
                h = self.gnns[layer](h_list[layer], edge_index)
            if h.size(0)!=1:
                h = self.batch_norms[layer](h)
            #h = F.dropout(F.relu(h), self.drop_ratio, training = self.training)
            if layer == self.num_layer - 1:
                #remove relu for the last layer
                h = F.dropout(h, self.drop_ratio, training = self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training = self.training)
            h_list.append(h)

        ### Different implementations of Jk-concat
        if self.JK == "concat":
            node_representation = torch.cat(h_list, dim = 1)
        elif self.JK == "last":
            node_representation = h_list[-1]
        elif self.JK == "max":
            h_list = [h.unsqueeze_(0) for h in h_list]
            node_representation = torch.max(torch.cat(h_list, dim = 0), dim = 0)[0]
        elif self.JK == "sum":
            h_list = [h.unsqueeze_(0) for h in h_list]
            node_representation = torch.sum(torch.cat(h_list, dim = 0), dim = 0)[0]

        return node_representation

# the MLP class used for structmae-L mask generation
class MLP(torch.nn.Module):
    """


    Args:
        num_layer (int): the number of GNN layers
        emb_dim (int): dimensionality of embeddings
        JK (str): last, concat, max or sum.
        max_pool_layer (int): the layer from which we use max pool rather than add pool for neighbor aggregation
        drop_ratio (float): dropout rate
        gnn_type: gin, gcn, graphsage, gat

    Output:
        node representations

    """

    def __init__(self, num_layer, emb_dim, JK="last", drop_ratio=0):
        super(MLP, self).__init__()
        self.num_layer = num_layer
        self.drop_ratio = drop_ratio
        self.JK = JK

        self.x_embedding1 = torch.nn.Embedding(num_atom_type, emb_dim)
        self.x_embedding2 = torch.nn.Embedding(num_chirality_tag, emb_dim)

        torch.nn.init.xavier_uniform_(self.x_embedding1.weight.data)
        torch.nn.init.xavier_uniform_(self.x_embedding2.weight.data)

        ###List of MLPs
        # self.gnns = torch.nn.ModuleList()
        self.linears = torch.nn.ModuleList()
        for layer in range(num_layer):
            self.linears.append(torch.nn.Linear(emb_dim, emb_dim))
            # if gnn_type == "gin":
            #     self.gnns.append(GINConv(emb_dim, emb_dim, aggr="add"))
            # elif gnn_type == "gcn":
            #     self.gnns.append(GCNConv(emb_dim))
            # elif gnn_type == "gat":
            #     self.gnns.append(GATConv(emb_dim))
            # elif gnn_type == "graphsage":
            #     self.gnns.append(GraphSAGEConv(emb_dim))

        ###List of batchnorms
        self.batch_norms = torch.nn.ModuleList()
        for layer in range(num_layer):
            self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))

    # def forward(self, x, edge_index, edge_attr):
    def forward(self, x):
        x = self.x_embedding1(x[:, 0]) + self.x_embedding2(x[:, 1])

        h_list = [x]
        for layer in range(self.num_layer):
            h = self.linears[layer](h_list[layer])
            h = self.batch_norms[layer](h)
            # h = F.dropout(F.relu(h), self.drop_ratio, training = self.training)
            if layer == self.num_layer - 1:
                # remove relu for the last layer
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training=self.training)
            h_list.append(h)

        ### Different implementations of Jk-concat
        if self.JK == "concat":
            node_representation = torch.cat(h_list, dim=1)
        elif self.JK == "last":
            node_representation = h_list[-1]
        elif self.JK == "max":
            h_list = [h.unsqueeze_(0) for h in h_list]
            node_representation = torch.max(torch.cat(h_list, dim=0), dim=0)[0]
        elif self.JK == "sum":
            h_list = [h.unsqueeze_(0) for h in h_list]
            node_representation = torch.sum(torch.cat(h_list, dim=0), dim=0)[0]

        return node_representation
    
# From simSGT paper
class GNNDecoder_v2(torch.nn.Module):
    def __init__(self, in_dim, emb_dim, out_dim, gnn_layer=1, drop_ratio = 0, gnn_type = "gine", 
                 gnn_activation='relu', gnn_jk='last', drop_mask_tokens=False, 
                 use_input_norm=False, zero_mask=False):
        super().__init__()
        self.gnn_jk = gnn_jk
        self.num_layer = gnn_layer
        self.drop_mask_tokens = drop_mask_tokens
        self.gnns = torch.nn.ModuleList()
        self.activations = torch.nn.ModuleList()
        for layer in range(gnn_layer-1):
            if gnn_type == "gine":
                mlp = torch.nn.Sequential(torch.nn.Linear(emb_dim, 2*emb_dim), 
                            torch.nn.ReLU(), torch.nn.Linear(2*emb_dim, emb_dim))
                self.gnns.append(GINEConv(nn=mlp, aggr="add"))
            elif gnn_type == "gin":
                mlp = torch.nn.Sequential(torch.nn.Linear(emb_dim, 2*emb_dim), 
                            torch.nn.ReLU(), torch.nn.Linear(2*emb_dim, emb_dim))
                self.gnns.append(GINConv(nn=mlp, aggr="add"))
            elif gnn_type == "gcn":
                self.gnns.append(GCNConv(emb_dim, emb_dim, aggr = "add"))
            elif gnn_type == "linear":
                self.gnns.append(torch.nn.Linear(emb_dim, emb_dim))
            else:
                raise NotImplementedError(f"{gnn_type}")
            self.activations.append(get_activation(gnn_activation))
        
        if gnn_jk == 'concat':
            self.combine = torch.nn.Linear(emb_dim * gnn_layer, out_dim)
            next_dim = emb_dim
        elif gnn_jk == 'last':
            next_dim = out_dim
        else:
            raise NotImplementedError()

        if gnn_type == "gine":
            mlp = torch.nn.Sequential(torch.nn.Linear(emb_dim, 2*emb_dim), 
                        torch.nn.ReLU(), torch.nn.Linear(2*emb_dim, next_dim))
            self.gnns.append(GINEConv(nn=mlp, aggr="add"))
        elif gnn_type == "gin":
            mlp = torch.nn.Sequential(torch.nn.Linear(emb_dim, 2*emb_dim), 
                        torch.nn.ReLU(), torch.nn.Linear(2*emb_dim, next_dim))
            self.gnns.append(GINConv(nn=mlp, aggr="add"))
        elif gnn_type == "gcn":
            self.gnns.append(GCNConv(emb_dim, next_dim, aggr = "add"))
        elif gnn_type == "linear":
            self.gnns.append(torch.nn.Linear(emb_dim, next_dim))
        else:
            raise NotImplementedError(f"{gnn_type}")
        self.activations.append(get_activation(gnn_activation))
        
        self.activation = torch.nn.PReLU()
        self.dropout = torch.nn.Dropout(drop_ratio)
        self.enc_to_dec = torch.nn.Linear(in_dim, emb_dim, bias=False)

        ###List of batchnorms
        self.batch_norms = torch.nn.ModuleList()
        for layer in range(gnn_layer-1):
            self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))
        self.batch_norms.append(torch.nn.BatchNorm1d(next_dim))
        if zero_mask:
            self.mask_embed = torch.nn.Parameter(torch.zeros((1, emb_dim,)), requires_grad=False)
        else:
            self.mask_embed = torch.nn.Parameter(torch.zeros((1, emb_dim,)))
            torch.nn.init.normal_(self.mask_embed, std=.02)

        self.use_input_norm = use_input_norm
        if self.use_input_norm:
            self.input_norm = torch.nn.BatchNorm1d(emb_dim)
        
        # to transform edge_attr to embedding
        self.edge_embedding1 = torch.nn.Embedding(num_bond_type, emb_dim)
        self.edge_embedding2 = torch.nn.Embedding(num_bond_direction, emb_dim)

        torch.nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
        torch.nn.init.xavier_uniform_(self.edge_embedding2.weight.data)

    def forward(self, x, edge_index, edge_attr):# masked_tokens, batch, pe_tokens=None):
        x = self.activation(x)
        x = self.enc_to_dec(x)

        edge_attr = self.edge_embedding1(edge_attr[:,0]) + self.edge_embedding2(edge_attr[:,1])

        # ignore remask at this point
        # if self.drop_mask_tokens:
        #     ## recover the masked tokens
        #     box = self.mask_embed.repeat(batch.shape[0], 1)
        #     box[~masked_tokens] = x
        #     x = box
        # else:
        #     ## re-masking
        #     x = torch.where(masked_tokens.reshape(-1, 1), self.mask_embed, x)

        if self.use_input_norm:
            x = self.input_norm(x)

        xs = []
        for layer in range(self.num_layer):
            x = self.gnns[layer](x, edge_index, edge_attr)
            if x.size(0)!=1:
                x = self.batch_norms[layer](x)
            if layer != self.num_layer - 1 or self.gnn_jk == 'concat':
                x = self.activations[layer](x)
            x = self.dropout(x)
            xs.append(x)
        
        if self.gnn_jk == 'last':
            x = xs[-1]
        elif self.gnn_jk == 'concat':
            x = self.combine(torch.cat(xs, dim=-1))
        else:
            raise NotImplementedError()
        return x


class GNN_graphpred(torch.nn.Module):
    """
    Extension of GIN to incorporate edge information by concatenation.

    Args:
        num_layer (int): the number of GNN layers
        emb_dim (int): dimensionality of embeddings
        num_tasks (int): number of tasks in multi-task learning scenario
        drop_ratio (float): dropout rate
        JK (str): last, concat, max or sum.
        graph_pooling (str): sum, mean, max, attention, set2set
        gnn_type: gin, gcn, graphsage, gat
        
    See https://arxiv.org/abs/1810.00826
    JK-net: https://arxiv.org/abs/1806.03536
    """
    def __init__(self, num_layer, emb_dim, num_tasks, JK = "last", 
                 drop_ratio = 0, graph_pooling = "mean", gnn_type = "gine", model_class = 'token'):
        super(GNN_graphpred, self).__init__()
        self.num_layer = num_layer
        self.drop_ratio = drop_ratio
        self.JK = JK
        self.emb_dim = emb_dim
        self.num_tasks = num_tasks
        self.model_class = model_class

        if self.num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")
        if self.model_class == 'token':
            self.tokenizer = GNN(1, emb_dim, input_layer=True, JK=JK, 
                       drop_ratio=0, gnn_type=gnn_type)
            self.encoder = GNN(num_layer-1, emb_dim, JK = JK, 
                  drop_ratio = 0, gnn_type = gnn_type, input_layer=False)
        elif self.model_class == 'GPS':
            self.gps_model = GPSModel(dim_in = self.emb_dim)
        elif self.model_class == 'GPS-token':
            self.feature_encoder = FeatureEncoder(dim_in = self.emb_dim)
            self.gps_tokenizer = GPSTokenizer(dim_in = self.emb_dim)
            self.gps_encoder = GPSEncoder(dim_in = self.emb_dim)
        else:
            self.gnn = GNN(num_layer, emb_dim, JK, drop_ratio, gnn_type = gnn_type)

        #Different kind of graph pooling
        if graph_pooling == "sum":
            self.pool = global_add_pool
        elif graph_pooling == "mean":
            self.pool = global_mean_pool
        elif graph_pooling == "max":
            self.pool = global_max_pool
        elif graph_pooling == "attention":
            if self.JK == "concat":
                self.pool = GlobalAttention(gate_nn = torch.nn.Linear((self.num_layer + 1) * emb_dim, 1))
            else:
                self.pool = GlobalAttention(gate_nn = torch.nn.Linear(emb_dim, 1))
        elif graph_pooling[:-1] == "set2set":
            set2set_iter = int(graph_pooling[-1])
            if self.JK == "concat":
                self.pool = Set2Set((self.num_layer + 1) * emb_dim, set2set_iter)
            else:
                self.pool = Set2Set(emb_dim, set2set_iter)
        else:
            raise ValueError("Invalid graph pooling type.")

        #For graph-level binary classification
        if graph_pooling[:-1] == "set2set":
            self.mult = 2
        else:
            self.mult = 1
        
        if self.JK == "concat":
            self.graph_pred_linear = torch.nn.Linear(self.mult * (self.num_layer + 1) * self.emb_dim, self.num_tasks)
        else:
            self.graph_pred_linear = torch.nn.Linear(self.mult * self.emb_dim, self.num_tasks)
            # self.graph_pred_linear = torch.nn.Sequential(
            #         # ResidualBlock(emb_dim,emb_dim),
            #         torch.nn.Linear(emb_dim, 450),
            #         torch.nn.ReLU(),
            #         torch.nn.Linear(450, emb_dim),
            #         torch.nn.ReLU(),
            #         torch.nn.Linear(emb_dim, self.num_tasks))


    def from_pretrained(self, model_file):
        #self.gnn = GNN(self.num_layer, self.emb_dim, JK = self.JK, drop_ratio = self.drop_ratio)
        if self.model_class == 'token':
            model_dict = torch.load(model_file)
            self.tokenizer.load_state_dict(model_dict['tokenizer'])
            self.encoder.load_state_dict(model_dict['encoder'])
        elif self.model_class == 'GPS':
            gps_model_dict = torch.load(model_file)
            self.gps_model.load_state_dict(gps_model_dict['model_state_dict'])
        elif self.model_class == 'GPS-token':
            model_dict = torch.load(model_file)
            self.feature_encoder.load_state_dict(model_dict['feature_encoder']['model_state_dict'])
            self.gps_tokenizer.load_state_dict(model_dict['tokenizer']['model_state_dict'])
            self.gps_encoder.load_state_dict(model_dict['encoder']['model_state_dict'])
        else:
            self.gnn.load_state_dict(torch.load(model_file))

    def forward(self, *argv):
        if len(argv) == 4:
            x, edge_index, edge_attr, batch = argv[0], argv[1], argv[2], argv[3]
        elif len(argv) == 1:
            data = argv[0]
            x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        else:
            raise ValueError("unmatched number of arguments.")
        if self.model_class == 'token':
            token = self.tokenizer(x, edge_index, edge_attr)
            activation = torch.nn.ReLU()
            node_representation = self.encoder(activation(token), edge_index, edge_attr)
        elif self.model_class == 'GPS':
            data = self.gps_model(data)
            node_representation = data.x
        elif self.model_class =='GPS-token':
            data = self.feature_encoder(data)
            data = self.gps_tokenizer(data)
            data = self.gps_encoder(data)
            node_representation = data.x
        else:
            node_representation = self.gnn(x, edge_index, edge_attr)

        return self.graph_pred_linear(self.pool(node_representation, batch))



class ResidualBlock(torch.nn.Module):
    def __init__(self, input_dim, output_dim):
        super(ResidualBlock, self).__init__()
        self.fc1 = torch.nn.Linear(input_dim, 2 * input_dim)
        self.fc2 = torch.nn.Linear(2 * input_dim, output_dim)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out += residual  # Add the residual connection
        return self.relu(out)

if __name__ == "__main__":
    pass

