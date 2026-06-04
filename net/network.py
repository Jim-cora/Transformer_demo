import torch
import numpy as np
import torch.nn.functional as F
import torch.nn as nn
import math


def attention(Q, K, V, mask=None):
    """
    Q: (batch_size, heads, sqe_len, d_k)
    K: (batch_size, heads, sqe_len, d_k)
    V: (batch_size, heads, sqe_len, d_v)

    return: (output, attn)
    """
    d_k = Q.size(-1)
    # Q K^T
    scores = torch.matmul(Q, K.transpose(-2, -1))  # 5,8 *[8,5] -> 5,5

    # scale
    scores = scores / math.sqrt(d_k)   # 防止点积过大，梯度消失
    # print("scores:", scores[1, 1])
    # mask
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    # softmax
    attn = F.softmax(scores, dim=-1)

    # * V
    output = torch.matmul(attn, V)
    # print(output.shape)
    return output, attn


class MultiHeadAttention(nn.Module):
    """
    return (output, attn)
    """
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, \
            f"d_model={d_model} must be divisible by num_heads={num_heads}"

        self.d_model = d_model
        self.heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, self.d_k * num_heads)
        self.W_k = nn.Linear(d_model, self.d_k * num_heads)
        self.W_v = nn.Linear(d_model, self.d_k * num_heads)  # muti-heads线性映射三个不同的q k v
        self.W_out = nn.Linear(d_model, self.d_model)

    def forward(self, x):
        Q = self.W_q(x)  # B, L dmodel
        K = self.W_k(x)
        V = self.W_v(x)

        # 分解头
        Q = Q.view(Q.size(0), Q.size(1), self.heads, self.d_k)  # B, L, heads, dk
        Q = Q.transpose(1, 2)
        K = K.view(K.size(0), K.size(1), self.heads, self.d_k)
        K = K.transpose(1, 2)
        V = V.view(V.size(0), V.size(1), self.heads, self.d_k)
        V = V.transpose(1, 2)
        # print(Q.shape)

        output, attn = attention(Q, K, V)  # x= [2,5,32] ,Q= [2,4,5,8] = output

        # 拼接多头 concat heads
        output = output.transpose(1, 2)
        # print(output.shape)  # [2,5,4,8]
        output = output.contiguous().view(output.size(0), output.size(1), self.d_model)  # [2,5,32]
        # print(output.shape)
        output = self.W_out(output)  # 输出线性映射

        return output, attn


class FFN(nn.Module):
    def __init__(self, d_model, hidden_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        self.act = nn.ReLU()
        # self.act = nn.GELU()

    def forward(self, x):
        out = self.fc1(x)
        out = self.act(out)
        out = self.fc2(out)

        return out


class TransformerBlock(nn.Module):
    """
    self defined transformer block

    args: dmodel, d_ffn, num_heads, x

    return output
    """
    def __init__(self, d_model, num_heads, d_ff=256):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.l_norm1 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model, d_ff)
        self.l_norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        out, attn = self.mha(x)  # MultiHeadAttention

        x = out + x  # add
        x = self.l_norm1(x)  # norm

        ffn_out = self.ffn(x)  # feedforward

        x = self.l_norm2(ffn_out + x)  # add + norm

        return x, attn


# def test_transformer():
#     out = math.log(1000)

class PositionEncoder(nn.Module):
    """
    Position encoder

    return: out [= x + posencoder]
    """
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        PE = torch.zeros(max_len, d_model)  # init position encoder sheet [len, d]
        position = torch.arange(0, max_len).unsqueeze(1)  # [len, 1]
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))  # [0, 2, 4,..] * div

        # even col
        PE[:, 0::2] = torch.sin(position * div_term)  # [len, d/2]
        # odd col
        PE[:, 1::2] = torch.cos(position * div_term)  # [len, d/2]
        # add PE new D
        PE = PE.unsqueeze(0)  # PE=[1, len, d]
        self.register_buffer('PE', PE)

    def forward(self, x):
        # token embedding+ pos_encoding
        out = x + self.PE[:, : x.size(1)]  # x=[bsize, x_len, d]  PE=[1, len -> x_len, d]
        return out


class TransformerEncoder(nn.Module):
    def __init__(self, num_classes, d_model, num_heads, num_layers, vocab_size=100):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        # token embed + pos encode
        self.pe = PositionEncoder(d_model)
        # out put class logits
        self.fc = nn.Linear(d_model, num_classes)
        # transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads) for _ in range(num_layers)
        ])

    def forward(self, x):
        x = self.embed(x)  # token embedding
        x = self.pe(x)
        attn_list = []
        for layer in self.layers:
            x, attn = layer(x)
            attn_list.append(attn)
        x = x[:, -1, :]  # get last token and down the dim to 2 [B, dmodel]
        out_logits = self.fc(x)

        return out_logits, attn_list







