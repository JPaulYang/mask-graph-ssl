import torch.nn as nn

class ReactPE(nn.Module):

    def __init__(self, dim_h):
        super().__init__()

        self.dim_h = dim_h
        # Product reactant positional encoder
        self.react_encoder = nn.Embedding(num_embeddings=2, embedding_dim=dim_h)

    def forward(self, batch):
        # add reaction positional encoder
        # h = batch.x
        h_react_pos = self.react_encoder((batch.react_indicator!=0).int())

        batch.x += h_react_pos
        return batch