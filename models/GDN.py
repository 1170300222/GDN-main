import torch
from torch import Tensor, nn
from torch_geometric.data import Batch, Data
import numpy as np
from .GraphLayer import GraphLayer
from torchvision.transforms import functional as F
from .multi_attention_blocks import Inception_Attention_Block
from .Conv_Blocks import Inception_Block
from .attn_layer import (PositionalEmbedding,
                              AttentionLayer,
                              complex_dropout,
                              complex_operator)

class GDN(nn.Module):
    def __init__(
        self,
        batch_size: int,
        num_nodes: int,
        sequence_len: int,
        d_hidden: int,
        d_output_hidden: int,
        k: int,
        num_output_layer: int = 1,
        *,
        dtype=None,
        device=None
    ):
        super(GDN, self).__init__()

        self.k = k

        self.dtype = dtype
        self.device = device

        self.embedding = nn.Embedding(num_nodes, d_hidden)
        self.graph_layer = GraphLayer(sequence_len, d_hidden)
        self.process_layer = nn.Sequential(
            nn.BatchNorm1d(d_hidden),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.output_layer = nn.ModuleList()
        if num_output_layer == 1:
            self.output_layer.append(nn.Linear(d_hidden, 1))
        else:
            self.output_layer.append(nn.Linear(d_hidden, d_output_hidden))
            for i in range(num_output_layer - 2):
                self.output_layer.append(nn.Linear(d_output_hidden, d_output_hidden))
                self.output_layer.append(nn.BatchNorm1d(d_output_hidden))
                self.output_layer.append(nn.ReLU())
            self.output_layer.append(nn.Linear(d_output_hidden, 1))

        ######################################
        self.slide_win = sequence_len

        # multiscale_ts_attention
        self.n_heads = 1
        # w_size 窗口大小
        self.multiscale_ts_attention = Inception_Attention_Block(w_size=self.slide_win,
                                                                 in_dim=num_nodes,
                                                                 d_model=num_nodes,
                                                                 patch_list=[5, 2, 1],
                                                                 n_heads=self.n_heads)
        self.mults_norm_layers = nn.LayerNorm(num_nodes)
        self.mults_norm_layers = nn.Identity()

        # num_in_fc_networks = 2
        # conv1d卷积预处理，降噪抗干扰
        kernel_sizes = [1, 3, 5, 7]
        self.conv1d = Inception_Block(in_channels=num_nodes,  # self.select_len\num_nodes
                                      out_channels=num_nodes,
                                      kernel_list=kernel_sizes,
                                      groups=num_nodes
                                      )
        # self.conv1d_norm_layers = nn.LayerNorm(25)
        self.conv1d_norm_layers = nn.LayerNorm(sequence_len)

        # fc_transformer
        w_model = sequence_len // 2 + 1
        attention_layer = AttentionLayer(w_size=num_nodes, d_model=w_model, n_heads=1, dropout=0.1)
        self.fc_transformer = nn.ModuleList([EncoderLayer(attn=attention_layer,  ##简单来说就是调用这个attn
                                                          d_model=w_model,
                                                          dropout=0.1,
                                                          activation='gelu'
                                                          )
                                             for _ in range(3)])
        # 对每个样本的每个窗口内的时序特征（沿 win_size 维度）计算均值和方差，然后进行归一化
        # self.fc_norm_layers = nn.LayerNorm(24)
        self.fc_norm_layers = nn.LayerNorm(self.slide_win)
        ########################################################

        self.to(device)
        self.to(dtype)

    @staticmethod
    def __cos_similarity(x: Tensor, y: Tensor) -> Tensor:
        x_norm = x.norm(dim=-1).unsqueeze(-1)
        y_norm = y.norm(dim=-1).unsqueeze(-1)

        return (x @ y.T) / (x_norm @ y_norm.T)

    def __get_edges(self, x: Tensor, y: Tensor) -> Tensor:
        similarity = self.__cos_similarity(x, y)

        _, indices = torch.topk(similarity, self.k, dim=-1)

        source_nodes = torch.arange(x.shape[0], device=self.device).repeat_interleave(self.k)
        target_nodes = indices.reshape(-1)

        edges = torch.stack([source_nodes, target_nodes], dim=0)

        return edges

    def forward(self, x: Tensor) -> Tensor:
        batch_size, num_nodes, _ = x.shape

        xs = x

        xs = xs.permute(0, 2, 1)
        xs = self.multiscale_ts_attention(xs)
        xs = self.mults_norm_layers(xs)
        xs = xs.permute(0, 2, 1) + x

        xs = self.conv1d(xs)
        xs = self.conv1d_norm_layers(xs)

        xs = torch.fft.rfft(xs, dim=-1)
        # xs = self.compression(xs)######压缩
        xs = self.fc_transformer[0](xs)
        xs = self.fc_transformer[1](xs)
        xs = self.fc_transformer[2](xs)
        # xs = self.fc_transformer[3](xs)
        # xs = self.fc_transformer[4](xs)
        xs = torch.fft.irfft(xs, dim=-1)
        xs = self.fc_norm_layers(xs)

        x = xs

        node_embeddings = self.embedding(torch.arange(num_nodes).to(self.device))  # [num_nodes, d_hidden]
        edges = self.__get_edges(node_embeddings, node_embeddings)  # [2, num_nodes * k]

        data_list = [Data(x=x[i], edge_index=edges) for i in range(batch_size)]
        batch = Batch.from_data_list(data_list)

        node_embeddings_batch = node_embeddings.repeat(batch_size, 1)

        z = self.graph_layer(batch['x'], batch['edge_index'], node_embeddings_batch)  # [batch_size * num_nodes, d_hidden]

        s_hat = z * node_embeddings_batch
        s_hat = self.process_layer(s_hat)
        for model in self.output_layer:
            s_hat = model(s_hat)

        output = s_hat.reshape(batch_size, num_nodes)

        return output
