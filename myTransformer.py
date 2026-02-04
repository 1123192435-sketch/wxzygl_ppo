import torch
import torch.nn as nn
from pygments.lexer import combined

from Constants import *
import torch.nn.functional as F
import math

#最初的model是self.layer1 = nn.Linear(37, 512)
        # self.layer2 = nn.Linear(512, 1024)
        # self.layer3 = nn.Linear(1024, 2048)
        # self.transformer1 = MyTransformerEncoderLayer(2048, 8, 2048)
        # self.transformer2 = MyTransformerEncoderLayer(2048, 8, 2048)
        # self.transformer3 = MyTransformerEncoderLayer(2048, 8, 2048)
        # self.transformer4 = MyTransformerEncoderLayer(2048, 8, 2048)
        # self.transformer5 = MyTransformerEncoderLayer(2048, 8, 2048)
        # self.transformer6 = MyTransformerEncoderLayer(2048, 8, 2048)
        # self.layer4 = nn.Linear(2048, 512)
        # self.layer5 = nn.Linear(512, 37)
#并没有加入位置编码，在Transformer之前也有3层全连接层。现在（2024年12月25日）希望加入位置编码，为了使全连接层不破坏原始数据的位置关系，删除Transformer前的全连接层，加入位置编码尝试。

class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=5000):
        """
        初始化位置编码层

        :param embed_dim: 嵌入维度
        :param max_len: 序列的最大长度
        """
        super(PositionalEncoding, self).__init__()

        # 确保 embed_dim 为偶数，如果是奇数，则增加 1
        if embed_dim % 2 != 0:
            embed_dim += 1

        # 生成位置编码
        self.positional_encoding = self._generate_positional_encoding(embed_dim, max_len)

    def forward(self, x):
        """
        在输入张量 x 上应用位置编码

        :param x: 输入张量，形状为 (batch_size, seq_len, embed_dim)
        :return: 加上位置编码后的张量
        """
        # 获取输入序列长度
        seq_len = x.size(1)

        # 将位置编码加到输入张量
        # 对应地调整位置编码的形状为 (1, seq_len, embed_dim)
        pos_encoding = self.positional_encoding[:seq_len, :].unsqueeze(0).to(x.device)

        # 返回加上位置编码的结果
        return x + pos_encoding

    def _generate_positional_encoding(self, embed_dim, max_len):
        """
        生成位置编码矩阵

        :param embed_dim: 嵌入维度
        :param max_len: 最大序列长度
        :return: 位置编码矩阵，形状为 (max_len, embed_dim)
        """
        # 初始化一个全零矩阵，形状为 (max_len, embed_dim)
        pe = torch.zeros(max_len, embed_dim)

        # 生成位置索引 (0, 1, 2, ..., max_len-1)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # Shape: [max_len, 1]

        # 创建一个因子用于控制每个位置的频率变化 (1, 2, 3, ..., embed_dim/2)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))  # Shape: [embed_dim / 2]

        # 对于奇数列 (0, 2, 4, ...)，使用正弦函数
        pe[:, 0::2] = torch.sin(position * div_term)

        # 对于偶数列 (1, 3, 5, ...)，使用余弦函数
        pe[:, 1::2] = torch.cos(position * div_term)

        # 将矩阵的维度调整为 (max_len, embed_dim)，并返回
        return pe

class CustomMultiheadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(CustomMultiheadAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        # Update: Use a linear layer to ensure output dimension matches input query dimension
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, query, key, value, attn_mask=None):
        batch_size, seq_len, embed_dim = query.size()

        # Ensure dimensions match
        assert embed_dim == self.embed_dim, f"Query embedding dimension {embed_dim} does not match {self.embed_dim}"

        # Project Q, K, V and split into heads
        Q = self.q_proj(query).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # 应用注意力掩码（如果提供）
        if attn_mask is not None:
            scores += attn_mask.unsqueeze(0).unsqueeze(0)  # 添加批次和头维度

        attn = F.softmax(scores, dim=-1)

        # Weighted sum of values
        context = torch.matmul(attn, V)

        # Concatenate heads and project back to embed_dim
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        output = self.out_proj(context)

        return output

class MyTransformerEncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, dim_feedforward, dropout=0.1):
        super(MyTransformerEncoderLayer, self).__init__()
        self.self_attn = CustomMultiheadAttention(embed_dim, num_heads)
        self.linear1 = nn.Linear(embed_dim, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim)

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = F.relu
    def forward(self, src):
        src2 = self.norm1(src + self._sa_forward(src))
        src = src2 + self._ff_forward(src2)
        return self.norm2(src)
    def _sa_forward(self, src):
        # Self-attention forward pass
        # 编码器中的自注意力不使用掩码
        return self.self_attn(src, src, src, attn_mask=None)

    def _ff_forward(self, src):
        # Feedforward forward pass
        src = self.linear1(src)
        src = self.activation(src)
        src = self.dropout(src)
        src = self.linear2(src)
        return self.dropout2(src)


class MyTransformerDecoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, dim_feedforward, dropout=0.1):
        super(MyTransformerDecoderLayer, self).__init__()
        # 自注意力机制
        self.self_attn = CustomMultiheadAttention(embed_dim, num_heads)
        # 编码器-解码器注意力机制
        self.multihead_attn = CustomMultiheadAttention(embed_dim, num_heads)
        # 前馈网络
        self.linear1 = nn.Linear(embed_dim, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, embed_dim)

        # Layer Normalization
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = F.relu

    def forward(self, tgt, memory, tgt_mask=None):
        # 自注意力 (使用掩码)
        tgt2 = self.norm1(tgt + self._sa_forward(tgt, tgt_mask))
        # 编码器-解码器注意力
        tgt2 = self.norm2(tgt2 + self._mha_forward(tgt2, memory))
        # 前馈网络
        tgt = self.norm3(tgt2 + self._ff_forward(tgt2))
        return tgt

    def _sa_forward(self, tgt, mask=None):
        # Self-attention forward pass with mask
        # 如果没有提供掩码，则生成因果掩码
        if mask is None:
            seq_len = tgt.shape[1]
            mask = self.generate_causal_mask(seq_len, tgt.device)
        
        # 将掩码传递给自注意力机制
        return self.self_attn(tgt, tgt, tgt, mask)

    def _mha_forward(self, tgt, memory):
        # Multi-head attention forward pass
        return self.multihead_attn(tgt, memory, memory)

    def _ff_forward(self, src):
        # Feedforward forward pass
        src = self.linear1(src)
        src = self.activation(src)
        src = self.dropout(src)
        src = self.linear2(src)
        return self.dropout3(src)
    
    def generate_causal_mask(self, seq_len, device):
        """
        生成因果掩码，防止关注未来位置
        """
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask

class Model(nn.Module):
    def __init__(self,input_dim, embed_dim):
        super(Model, self).__init__()
        self.embedding = nn.Linear(input_dim, embed_dim)
        self.positional_encoding = PositionalEncoding(embed_dim)
        self.transformer1 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer2 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer3 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer4 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer5 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer6 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.layer4 = nn.Linear(embed_dim, 512)
        self.layer5 = nn.Linear(512, 1)

    def forward(self, x):
        x = x.unsqueeze(-1)  # 扩展最后一个维度: (batch_size, seq_len, 1)
        x = self.embedding(x)# (batch_size, seq_len, embed_dim)
        x = self.positional_encoding(x)  # 添加位置编码
        x = self.transformer1(x)
        x = self.transformer2(x)
        x = self.transformer3(x)
        x = self.transformer4(x)
        x = self.transformer5(x)
        x = self.transformer6(x)
        x = F.relu(self.layer4(x))
        x = self.layer5(x)
        x = x.squeeze(-1)
        return x

class TransformerModel(nn.Module):
    def __init__(self,input_dim, embed_dim):
        super(TransformerModel, self).__init__()
        self.embedding = nn.Linear(input_dim, embed_dim)
        self.positional_encoding = PositionalEncoding(embed_dim)
        self.transformer1 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer2 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer3 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer4 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer5 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer6 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.layer4 = nn.Linear(embed_dim, 512)
        self.layer5 = nn.Linear(512, 1)

    def forward(self, x):
        x = x.unsqueeze(-1)  # 扩展最后一个维度: (batch_size, seq_len, 1)
        x = self.embedding(x)# (batch_size, seq_len, embed_dim)
        x = self.positional_encoding(x)  # 添加位置编码
        x = self.transformer1(x)
        x = self.transformer2(x)
        x = self.transformer3(x)
        x = self.transformer4(x)
        x = self.transformer5(x)
        x = self.transformer6(x)
        x = F.relu(self.layer4(x))
        x = self.layer5(x)
        x = x.squeeze(-1)
        return x


class TransformerModelWithBand(nn.Module):
    def __init__(self, input_dim, embed_dim):
        super(TransformerModelWithBand, self).__init__()  # 修正了父类初始化
        self.embedding = nn.Linear(input_dim, embed_dim)
        self.positional_encoding = PositionalEncoding(embed_dim)
        self.transformer1 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer2 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer3 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer4 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer5 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer6 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.layer4 = nn.Linear(embed_dim, 512)
        self.layer5 = nn.Linear(512, 1)

    def forward(self, x, band):
        x = torch.cat([x, band], dim=1)
        # x 应该是 (batch_size, 38) 的形状
        x = x.unsqueeze(-1)  # 扩展最后一个维度: (batch_size, 38, 1)
        x = self.embedding(x)  # (batch_size, 38, embed_dim)
        x = self.positional_encoding(x)  # 添加位置编码
        x = self.transformer1(x)
        x = self.transformer2(x)
        x = self.transformer3(x)
        x = self.transformer4(x)
        x = self.transformer5(x)
        x = self.transformer6(x)
        x = F.relu(self.layer4(x))  # (batch_size, 38, 512)
        x = self.layer5(x)  # (batch_size, 38, 37)
        x = x.squeeze(-1)
        x = x[:, :37]
        return x


class PastStateActionTransformer(nn.Module):
    def __init__(self, input_dim, embed_dim):
        super(PastStateActionTransformer, self).__init__()
        self.state_embedding = nn.Linear(input_dim, embed_dim)
        self.embedding = nn.Linear(input_dim, embed_dim)
        self.action_embedding = nn.Linear(input_dim, embed_dim)
        self.positional_encoding = PositionalEncoding(embed_dim)
        self.transformer1 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer2 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer3 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer4 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer5 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.transformer6 = MyTransformerEncoderLayer(embed_dim, 8, 2048)
        self.layer4 = nn.Linear(embed_dim, 512)
        self.layer5 = nn.Linear(512, 1)

        self.last = nn.Linear(111, 37)

    def forward(self, x, lastState, lastAction):
        # 扩展最后一个维度
        x = x.unsqueeze(-1)  # (batch_size, seq_len, 1)
        lastState = lastState.unsqueeze(-1)  # (batch_size, seq_len, 1)
        lastAction = lastAction.unsqueeze(-1)  # (batch_size, seq_len, 1)

        # 分别进行嵌入
        x_embedded = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        lastState_embedded = self.state_embedding(lastState)  # (batch_size, seq_len, embed_dim)
        lastAction_embedded = self.action_embedding(lastAction)  # (batch_size, seq_len, embed_dim)

        # 拼接三个嵌入向量在序列维度上
        combined = torch.cat([x_embedded, lastState_embedded, lastAction_embedded], dim=1)  # (batch_size, 3*seq_len, embed_dim)

        # 添加位置编码
        combined = self.positional_encoding(combined)  # (batch_size, 3*seq_len, embed_dim)

        # 通过Transformer层
        x = self.transformer1(combined)
        x = self.transformer2(x)
        x = self.transformer3(x)
        x = self.transformer4(x)
        x = self.transformer5(x)
        x = self.transformer6(x)

        # 输出层处理
        x = F.relu(self.layer4(x))
        x = self.layer5(x)
        x = x.squeeze(-1)
        x = self.last(x)
        return x



class LoRALayer(nn.Module):
    def __init__(self, original_layer, rank=4, alpha=16):
        super(LoRALayer, self).__init__()
        self.original_layer = original_layer
        self.rank = rank
        self.alpha = alpha

        # self.A = nn.Parameter(torch.zeros(original_layer.out_features, rank))
        # self.B = nn.Parameter(torch.zeros(rank, original_layer.in_features))
        #实现Microsoft和PEFT同款LoRA
        self.A = nn.Parameter(torch.zeros(rank,original_layer.in_features))
        self.B = nn.Parameter(torch.zeros(original_layer.out_features, rank))

        # 记录上一 epoch 权重
        self.register_buffer("A_prev", self.A.clone().detach())
        self.register_buffer("B_prev", self.B.clone().detach())

        self.scaling = alpha / rank
        self.reset_parameters()
    def forward(self, x):
        # return self.original_layer(x) + self.scaling * (x @ self.B.t() @ self.A.t())
        #实现Microsoft和PEFT同款LoRA
        return self.original_layer(x) + self.scaling * (x @self.A.transpose(0, 1) @ self.B.transpose(0, 1))

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)
        self.A_prev.copy_(self.A.detach())
        self.B_prev.copy_(self.B.detach())

    def update_prev_params(self):
        """在每个 epoch 结束后，更新 A_prev 和 B_prev"""
        self.A_prev.copy_(self.A.detach())
        self.B_prev.copy_(self.B.detach())

    @property
    def weight(self):
        return self.original_layer.weight

    @property
    def bias(self):
        return self.original_layer.bias

class LoRALayerZeroInit(LoRALayer):
    def reset_parameters(self):
        nn.init.zeros_(self.A)
        nn.init.zeros_(self.B)

def replace_with_lora_and_freeze(model, layers_to_replace, rank=64, alpha=64, init_A = 'kaiming_uniform'):
    for name, module in model.named_modules():
        if name in layers_to_replace and isinstance(module, nn.Linear):
            # 冻结原始层的参数
            for param in module.parameters():
                param.requires_grad = False
            # 创建LoRALayer实例并替换原始层
            if(init_A == 'zero'):
                lora_module = LoRALayerZeroInit(module, rank, alpha)
            else:
                lora_module = LoRALayer(module, rank, alpha)
            if '.' in name:
                parent_name, attr_name = name.rsplit('.', 1)
                parent_module = model
                for attr in parent_name.split('.'):
                    parent_module = getattr(parent_module, attr)
                setattr(parent_module, attr_name, lora_module)
            else:
                setattr(model, name, lora_module)
    return model


# class DecisionTransformer(nn.Module):
#     def __init__(self, state_dim, act_dim, hidden_dim=128, n_layer=3, n_head=4, n_inner=256, dropout=0.1,
#                  max_timestep=1000):
#         super(DecisionTransformer, self).__init__()
#
#         self.state_dim = state_dim
#         self.act_dim = act_dim
#         self.hidden_dim = hidden_dim
#
#         # Embedding layers
#         self.state_embedding = nn.Linear(state_dim, hidden_dim)
#         self.action_embedding = nn.Linear(act_dim, hidden_dim)
#         self.return_embedding = nn.Linear(1, hidden_dim)
#         self.timestep_embedding = nn.Embedding(max_timestep, hidden_dim)
#
#         # Positional encoding
#         self.positional_encoding = nn.Parameter(torch.zeros(1, 3 * max_timestep, hidden_dim))
#
#         # Transformer decoder layers
#         decoder_layer = nn.TransformerDecoderLayer(
#             d_model=hidden_dim,
#             nhead=n_head,
#             dim_feedforward=n_inner,
#             dropout=dropout,
#             batch_first=True
#         )
#         self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layer)
#
#         # Output layers
#         self.action_head = nn.Linear(hidden_dim, act_dim)
#         self.dropout = nn.Dropout(dropout)
#
#     def forward(self, states, actions, returns_to_go, timesteps):
#         batch_size, seq_length = states.shape[0], states.shape[1]
#
#         # Embedding
#         state_embeddings = self.state_embedding(states)
#         action_embeddings = self.action_embedding(actions)
#         return_embeddings = self.return_embedding(returns_to_go.unsqueeze(-1))
#         timestep_embeddings = self.timestep_embedding(timesteps)
#
#         # Add timestep embeddings to each
#         state_embeddings = state_embeddings + timestep_embeddings
#         action_embeddings = action_embeddings + timestep_embeddings[:, :-1, :]  # actions比states少一个
#         return_embeddings = return_embeddings + timestep_embeddings
#
#         # Stack embeddings: [r_0, s_0, a_0, r_1, s_1, a_1, ...]
#         # 注意：actions比states少一个，所以需要特殊处理
#         stacked_inputs = []
#         for i in range(seq_length):
#             stacked_inputs.append(return_embeddings[:, i, :])
#             stacked_inputs.append(state_embeddings[:, i, :])
#             if i < seq_length - 1:  # 最后一个状态没有对应的动作
#                 stacked_inputs.append(action_embeddings[:, i, :])
#
#         stacked_inputs = torch.stack(stacked_inputs, dim=1)
#
#         # Apply positional encoding
#         stacked_inputs = stacked_inputs + self.positional_encoding[:, :stacked_inputs.shape[1], :]
#         stacked_inputs = self.dropout(stacked_inputs)
#
#         # Create target sequence for decoder (causal mask is automatically handled)
#         tgt = stacked_inputs
#         memory = stacked_inputs
#
#         # Apply transformer decoder
#         transformer_outputs = self.transformer_decoder(tgt, memory)
#
#         # Predict actions - 提取动作位置的输出
#         action_positions = list(range(2, stacked_inputs.shape[1], 3))  # 2, 5, 8, ...
#         action_outputs = transformer_outputs[:, action_positions, :]
#         action_preds = self.action_head(action_outputs)
#
#         return action_preds
#
#
#
# class SingleStepDecisionTransformer(nn.Module):
#     def __init__(self, state_dim, act_dim, hidden_dim=128, n_layer=3, n_head=4, n_inner=256, dropout=0.1,
#                  max_timestep=1000):
#         super(SingleStepDecisionTransformer, self).__init__()
#
#         self.state_dim = state_dim
#         self.act_dim = act_dim
#         self.hidden_dim = hidden_dim
#
#         # Embedding layers
#         self.state_embedding = nn.Linear(state_dim, hidden_dim)
#         self.timestep_embedding = nn.Embedding(max_timestep, hidden_dim)
#
#         # Positional encoding
#         self.positional_encoding = nn.Parameter(torch.zeros(1, 1, hidden_dim))
#
#         # Transformer decoder layers (只使用单步解码)
#         decoder_layer = nn.TransformerDecoderLayer(
#             d_model=hidden_dim,
#             nhead=n_head,
#             dim_feedforward=n_inner,
#             dropout=dropout,
#             batch_first=True
#         )
#         self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layer)
#
#         # Output layers
#         self.action_head = nn.Linear(hidden_dim, act_dim)
#         self.dropout = nn.Dropout(dropout)
#
#     def forward(self, states, actions, returns_to_go, timesteps):
#         batch_size, seq_length = states.shape[0], states.shape[1]
#
#         # Embedding - 只处理状态和时间步
#         state_embeddings = self.state_embedding(states)
#         timestep_embeddings = self.timestep_embedding(timesteps)
#
#         # Add timestep embeddings to states
#         state_embeddings = state_embeddings + timestep_embeddings
#
#         # Apply positional encoding
#         state_embeddings = state_embeddings + self.positional_encoding[:, :seq_length, :]
#         state_embeddings = self.dropout(state_embeddings)
#
#         # Create target sequence for decoder (使用自身作为memory)
#         tgt = state_embeddings
#         memory = state_embeddings
#
#         # Apply transformer decoder
#         transformer_outputs = self.transformer_decoder(tgt, memory)
#
#         # Predict actions - 直接从transformer输出预测动作
#         action_preds = self.action_head(transformer_outputs)
#
#         return action_preds
#
#
#
#
# class DecisionTransformerWithStateAction(nn.Module):
#     def __init__(self, state_dim, act_dim, hidden_dim=128, n_layer=3, n_head=4, n_inner=256, dropout=0.1,
#                  max_timestep=1000):
#         super(DecisionTransformer, self).__init__()
#
#         self.state_dim = state_dim
#         self.act_dim = act_dim
#         self.hidden_dim = hidden_dim
#
#         # Embedding layers
#         self.state_embedding = nn.Linear(state_dim, hidden_dim)
#         self.action_embedding = nn.Linear(act_dim, hidden_dim)
#         self.return_embedding = nn.Linear(1, hidden_dim)
#         self.timestep_embedding = nn.Embedding(max_timestep, hidden_dim)
#
#         # Positional encoding
#         self.positional_encoding = nn.Parameter(torch.zeros(1, 3 * max_timestep, hidden_dim))
#
#         # Transformer decoder layers
#         decoder_layer = nn.TransformerDecoderLayer(
#             d_model=hidden_dim,
#             nhead=n_head,
#             dim_feedforward=n_inner,
#             dropout=dropout,
#             batch_first=True
#         )
#         self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layer)
#
#         # Output layers
#         self.action_head = nn.Linear(hidden_dim, act_dim)
#         self.dropout = nn.Dropout(dropout)
#
#     def forward(self, states, actions, returns_to_go, timesteps):
#         batch_size, seq_length = states.shape[0], states.shape[1]
#
#         # Embedding
#         state_embeddings = self.state_embedding(states)
#         action_embeddings = self.action_embedding(actions)
#         timestep_embeddings = self.timestep_embedding(timesteps)
#
#         # Add timestep embeddings to each
#         state_embeddings = state_embeddings + timestep_embeddings
#         action_embeddings = action_embeddings + timestep_embeddings[:, :-1, :]  # actions比states少一个
#
#         # Stack embeddings: [r_0, s_0, a_0, r_1, s_1, a_1, ...]
#         # 注意：actions比states少一个，所以需要特殊处理
#         stacked_inputs = []
#         for i in range(seq_length):
#             stacked_inputs.append(state_embeddings[:, i, :])
#             if i < seq_length - 1:  # 最后一个状态没有对应的动作
#                 stacked_inputs.append(action_embeddings[:, i, :])
#
#         stacked_inputs = torch.stack(stacked_inputs, dim=1)
#
#         # Apply positional encoding
#         stacked_inputs = stacked_inputs + self.positional_encoding[:, :stacked_inputs.shape[1], :]
#         stacked_inputs = self.dropout(stacked_inputs)
#
#         # Create target sequence for decoder (causal mask is automatically handled)
#         tgt = stacked_inputs
#         memory = stacked_inputs
#
#         # Apply transformer decoder
#         transformer_outputs = self.transformer_decoder(tgt, memory)
#
#         # Predict actions - 提取动作位置的输出
#         action_positions = list(range(2, stacked_inputs.shape[1], 3))  # 2, 5, 8, ...
#         action_outputs = transformer_outputs[:, action_positions, :]
#         action_preds = self.action_head(action_outputs)
#
#         return action_preds


# 使用示例
if __name__ == "__main__":
    pass