import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
import math
from torch.nn.parameter import Parameter
from torch_geometric.nn import GCNConv, GATConv, GINConv, global_mean_pool, global_max_pool, SAGEConv, MLP


class MLP(torch.nn.Module):
    def __init__(self, input_dim, embed_dims, dropout, output_layer):
        super().__init__()
        layers = list()
        for embed_dim in embed_dims:
            layers.append(torch.nn.Linear(input_dim, embed_dim))
            layers.append(torch.nn.BatchNorm1d(embed_dim))
            layers.append(torch.nn.ReLU())
            layers.append(torch.nn.Dropout(p=dropout))
            input_dim = embed_dim
        layers.append(torch.nn.Linear(input_dim, output_layer))
        self.mlp = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


class MMoEModel(torch.nn.Module):
    def __init__(self, emb_dim, mlp_dims, dropout, num_head):
        super(MMoEModel, self).__init__()
        self.num_expert = 4
        self.num_head = num_head
        self.weight = torch.nn.Parameter(torch.randn(1))

        expert = []
        for i in range(self.num_expert):
            expert.append(MLP(emb_dim, mlp_dims, dropout, False))
        self.expert = nn.ModuleList(expert)

        head = []
        for i in range(self.num_head):
            head.append(torch.nn.Linear(mlp_dims[-1], 1))
        self.head = nn.ModuleList(head)

        gate = []
        for i in range(self.num_head):
            gate.append(torch.nn.Sequential(
                torch.nn.Linear(emb_dim, mlp_dims[-1]),
                torch.nn.ReLU(),
                torch.nn.Linear(mlp_dims[-1], self.num_expert),
                torch.nn.Softmax(dim=1)
            ))
        self.gate = nn.ModuleList(gate)

        self.attention = MaskAttention(emb_dim)

    def forward(self, x):
        # Attention applied on input
        x = self.attention(x)

        # Experts' outputs
        expert_outputs = [expert(x) for expert in self.expert]
        expert_outputs = torch.stack(expert_outputs, dim=1)

        # Task-specific outputs
        final_outputs = []
        for i in range(self.num_head):
            gate_output = self.gate[i](x)
            gate_output = gate_output.unsqueeze(2)
            task_output = (expert_outputs * gate_output).sum(dim=1)
            final_output = self.head[i](task_output)
            final_outputs.append(final_output)

        return final_outputs


class MaskAttention(torch.nn.Module):
    """
    Compute attention layer
    """

    def __init__(self, input_shape):
        super(MaskAttention, self).__init__()
        self.attention_layer = torch.nn.Linear(input_shape, 1)

    def forward(self, inputs, mask=None):
        # print("inputs: ", inputs.shape)     #(128, 170, 768)
        scores = self.attention_layer(inputs).view(-1, inputs.size(1))
        # print("scores: ", scores.shape)     #(128, 170)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        scores = torch.softmax(scores, dim=-1).unsqueeze(1)
        # print("scores: ", scores.shape)     #(128, 1, 170)
        outputs = torch.matmul(scores, inputs).squeeze(1)
        # print("outputs: ", outputs.shape)   #(128, 768)

        return outputs, scores


class Attention(torch.nn.Module):
    """
    Compute 'Scaled Dot Product Attention
    """

    def forward(self, query, key, value, mask=None, dropout=None):
        scores = torch.matmul(query, key.transpose(-2, -1)) \
                 / math.sqrt(query.size(-1))

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        p_attn = F.softmax(scores, dim=-1)

        if dropout is not None:
            p_attn = dropout(p_attn)

        return torch.matmul(p_attn, value), p_attn


class MultiHeadedAttention(torch.nn.Module):
    """
    Take in model size and number of heads.
    """

    def __init__(self, h, d_model, dropout=0.1):
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0

        # We assume d_v always equals d_k
        self.d_k = d_model // h
        self.h = h

        self.linear_layers = torch.nn.ModuleList([torch.nn.Linear(d_model, d_model) for _ in range(3)])
        self.output_linear = torch.nn.Linear(d_model, d_model)
        self.attention = Attention()

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        if mask is not None:
            mask = mask.repeat(1, self.h, 1, 1)
        # 1) Do all the linear projections in batch from d_model => h x d_k
        query, key, value = [l(x).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
                             for l, x in zip(self.linear_layers, (query, key, value))]

        # 2) Apply attention on all the projected vectors in batch.
        x, attn = self.attention(query, key, value, mask=mask, dropout=self.dropout)

        # 3) "Concat" using a view and apply a final linear.
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)

        return self.output_linear(x), attn


class SelfAttentionFeatureExtract(torch.nn.Module):
    def __init__(self, multi_head_num, input_size, output_size):
        super(SelfAttentionFeatureExtract, self).__init__()
        self.attention = MultiHeadedAttention(multi_head_num, input_size)
        self.out_layer = torch.nn.Linear(input_size, output_size)

    def forward(self, inputs, query, mask=None):
        mask = mask.view(mask.size(0), 1, 1, mask.size(-1))

        feature, attn = self.attention(query=query,
                                       value=inputs,
                                       key=inputs,
                                       mask=mask
                                       )
        feature = feature.contiguous().view([-1, feature.size(-1)])
        out = self.out_layer(feature)
        return out, attn


class CoAttention(nn.Module):
    def __init__(self, dim):
        super(CoAttention, self).__init__()
        self.dim = dim
        self.f_h = nn.Linear(dim, dim)
        self.f_v = nn.Linear(dim, dim)
        self.f_co = nn.Linear(dim, dim)
        self.tanh = nn.Tanh()

    def forward(self, h, v):
        """
        h: 第一个序列的特征向量，形状为(batch_size, seq_len_h, dim)
        v: 第二个序列的特征向量，形状为(batch_size, seq_len_v, dim)
        """
        # 通过线性层计算注意力得分
        H = self.f_h(h)  # (batch_size, seq_len_h, dim)
        V = self.f_v(v)  # (batch_size, seq_len_v, dim)

        # 注意力得分矩阵
        S = torch.bmm(H, V.permute(0, 2, 1))  # (batch_size, seq_len_h, seq_len_v)

        # 应用 softmax 来获得注意力权重
        attention_weights_h = F.softmax(S, dim=2)  # (batch_size, seq_len_h, seq_len_v)
        attention_weights_v = F.softmax(S.permute(0, 2, 1), dim=2)  # (batch_size, seq_len_v, seq_len_h)

        # 计算加权的特征表示
        co_h = torch.bmm(attention_weights_h, V)  # (batch_size, seq_len_h, dim)
        co_v = torch.bmm(attention_weights_v, H)  # (batch_size, seq_len_v, dim)

        # 更新原始特征向量
        h = self.tanh(self.f_co(h + co_h))  # (batch_size, seq_len_h, dim)
        v = self.tanh(self.f_co(v + co_v))  # (batch_size, seq_len_v, dim)

        return h, v


class DenseModel(nn.Module):
    def __init__(self, in_dim, num_hidden, out_dim, num_layers, dropout):
        super(DenseModel, self).__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        self.dropout_layer = nn.Dropout(p=dropout)
        if num_layers == 1:
            self.layers.append(nn.Linear(in_dim, out_dim))
        else:
            self.layers.append(nn.Linear(in_dim, num_hidden))
            for lay in range(1, (num_layers - 1)):
                self.layers.append(nn.Linear(num_hidden, num_hidden))
            self.layers.append(nn.Linear(num_hidden, out_dim))

    def forward(self, x):
        for lay in range(self.num_layers - 1):
            x = self.dropout_layer(x)
            x = self.layers[lay](x)
            x = torch.tanh(x)
        x = self.dropout_layer(x)
        x = self.layers[-1](x)

        return x


class LogisticRegression(nn.Module):
    def __init__(self, num_dim, num_class, dropout):
        super().__init__()
        self.dropout_layer = nn.Dropout(p=dropout)
        self.linear = nn.Linear(num_dim, num_class)

    def forward(self, x):
        x = self.dropout_layer(x)
        logits = self.linear(x)
        return logits









class GNNClassifier(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout, gnn_type='SAGE'):
        super(GNNClassifier, self).__init__()
        self.dropout = dropout
        if gnn_type == 'GCN':
            self.conv1 = GCNConv(in_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, out_dim)
        elif gnn_type == 'GAT':
            self.conv1 = GATConv(in_dim, hidden_dim)
            self.conv2 = GATConv(hidden_dim, out_dim)
        elif gnn_type == 'SAGE':
            self.conv1 = SAGEConv(in_dim, out_dim)
        self.fc = nn.Linear(out_dim, 1)

    def forward(self, x, edge_index, batch):
        edge_index = edge_index.to(x.device)
        # x = self.conv1(x, edge_index)
        # x = F.dropout(x, p=self.dropout)
        # x = self.conv2(x, edge_index)
        # x = F.relu(x)
        # x = self.fc(x)
        # x = F.dropout(x, p=self.dropout, training=self.training)
        x = global_mean_pool(x, batch)
        x = torch.sigmoid(x).squeeze(1)
        return x


class GINBlock(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim):
        super().__init__()
        mlp1 = MLP(in_channels=in_dim, hidden_channels=hidden_dim, out_channels=hidden_dim, norm='batchnorm', act='prelu')
        self.conv1 = GINConv(nn=mlp1)
        mlp2 = MLP(in_channels=hidden_dim, hidden_channels=hidden_dim, out_channels=out_dim, norm='batchnorm', act='prelu')
        self.conv2 = GINConv(nn=mlp2)

    def forward(self, x, edge_index):
        hidden_list = []
        x = torch.relu(self.conv1(x, edge_index))
        hidden_list.append(x)
        x = torch.dropout(x, p=self.dropout, train=self.training)
        x = torch.relu(self.conv2(x, edge_index))
        hidden_list.append(x)
        return x, hidden_list


class GnnModel(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout, type):
        super(GnnModel, self).__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.dropout = dropout
        self.type = type

        if self.type =='gcn':
            self.conv1 = GCNConv(self.in_dim, self.hidden_dim)
            self.conv2 = GCNConv(self.hidden_dim, self.out_dim)
        elif self.type =='sage':
            self.conv1 = SAGEConv(self.in_dim, self.hidden_dim)
            self.conv2 = SAGEConv(self.hidden_dim, self.out_dim)
        elif self.type =='gat':
            self.conv1 = GATConv(self.in_dim, self.hidden_dim)
            self.conv2 = GATConv(self.hidden_dim, self.out_dim)

        self.fc = nn.Linear(self.out_dim, 1)

    def forward(self, x, edge_index, batch):
        hidden_list = []
        x = F.selu(self.conv1(x, edge_index))
        hidden_list.append(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.selu(self.conv2(x, edge_index))
        hidden_list.append(x)

        return x, hidden_list

