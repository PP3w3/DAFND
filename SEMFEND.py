import argparse
import math
import time

import torch
import torch.nn as nn
from tqdm import tqdm
import torch.nn.functional as F
from torch.utils.data import random_split
from torch_geometric.data import DataLoader, DataListLoader
from torch_geometric.nn import DataParallel
from torch.nn import Linear
from .layers import MLP
from torch_geometric.nn import GINConv, global_mean_pool, GATConv, GCNConv, SAGEConv
import wandb
import torch.nn.init as init
from utils.eval_helper import *


class mix_prediction(nn.Module):
    def __init__(self, in_dim, out_dim, dropout):
        super(mix_prediction, self).__init__()
        self.lin1 = nn.Linear(in_dim, in_dim)
        self.lin2 = nn.Linear(in_dim, in_dim)
        self.dropout = nn.Dropout(dropout)
        self.init_weights()

    def init_weights(self):
        init.xavier_normal_(self.lin1.weight)
        init.xavier_normal_(self.lin2.weight)

    def forward(self, pred_1, pred_2):
        emb = torch.cat([pred_1.unsqueeze(dim=0), pred_2.unsqueeze(dim=0)], dim=0)
        weight_score = F.softmax(self.lin2(torch.tanh(self.lin1(emb))), dim=0)
        weight_score = self.dropout(weight_score)
        out = torch.sum(weight_score * emb, dim=0)
        return out

class Co_Fend(torch.nn.Module):
    def __init__(self, feature_type, hidden_dim, out_dim, dropout, mlp_dims=[384]):
        super(Co_Fend, self).__init__()
        self.feature_type = feature_type
        # bge_m3
        if self.feature_type == 'bert':
            self.in_dim = 768
        elif self.feature_type == 'spacy':
            self.in_dim = 300
        elif self.feature_type == 'content':
            self.in_dim = 310
        elif self.feature_type == 'inf':
            self.in_dim = 1
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        # self.num_layers = num_layers
        self.dropout = dropout
        self.mlp1 = MLP(self.in_dim, mlp_dims, dropout, self.hidden_dim * 2)
        self.mlp2 = MLP(self.hidden_dim, mlp_dims, dropout, self.out_dim)
        self.text_mlp = MLP(768, [384], dropout, 768)
        self.text_mlp2 = MLP(768, [384], dropout, 768)
        # self.conv1 = GINConv(nn=self.mlp1, train_eps=False)
        # self.conv2 = GINConv(nn=self.mlp2, train_eps=False)
        self.conv1 = GATConv(self.in_dim, self.hidden_dim * 2)
        self.conv2 = GATConv(self.hidden_dim, self.out_dim)
        # self.conv1 = SAGEConv(in_channels=self.in_dim, out_channels=self.hidden_dim * 2)
        # self.conv2 = SAGEConv(in_channels=self.hidden_dim, out_channels=self.out_dim)
        self.fc1 = Linear(self.hidden_dim * 2, hidden_dim)
        self.fc2 = Linear(self.out_dim, 2)
        self.text_fc = Linear(768, 2)
        self.gate = mix_prediction(in_dim=out_dim, out_dim=1, dropout=0.2)
        self.pred_lin = Linear(self.out_dim, 2)

    def forward(self, data):
        edge_index = data.edge_index
        if self.feature_type == 'spacy':
            x = data.spacy
        elif self.feature_type == 'content':
            x = data.content
        elif self.feature_type == 'inf':
            x = torch.softmax(data.node_inf, dim=0)
        elif self.feature_type == 'bert':
            x = data.bert
        batch = data.batch
        text = data.text_emb

        text_x = self.text_mlp(text)

        x = F.selu(self.conv1(x, edge_index))
        x = F.selu(self.fc1(x))

        x = F.dropout(x, p=self.dropout, training=self.training)

        x = F.selu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = global_mean_pool(x, batch)
        out_g = x
        pred_g = F.log_softmax(self.fc2(x), dim=-1)

        text_x = self.text_mlp(text_x)
        out_t = text_x
        text_x = F.relu(self.text_fc(text_x))
        text_x = F.dropout(text_x, self.dropout, training=self.training)
        pred_t = F.log_softmax(text_x)
        out = self.gate(out_g, out_t)
        pred = self.pred_lin(out)
        pred = F.log_softmax(pred, dim=1)

        return out_g, out_t, pred_g, pred_t, pred


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=800):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2)).float() * -(math.log(10000.0) / d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)
