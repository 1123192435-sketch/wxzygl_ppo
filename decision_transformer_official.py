# decision_transformer_official.py
import torch
import torch.nn as nn
import transformers
from typing import Optional


class DecisionTransformer(nn.Module):
    def __init__(
            self,
            state_dim: int,
            act_dim: int,
            hidden_size: int = 2048,
            max_length: int = 5,
            max_ep_len: int = 4096,
            action_tanh: bool = True,
            n_layer: int = 8,
            n_head: int = 8,
            n_inner: int = 4096,
            dropout: float = 0.1,
            **kwargs
    ):
        super().__init__()

        self.state_dim = state_dim
        self.act_dim = act_dim
        self.hidden_size = hidden_size
        self.max_length = max_length
        self.max_ep_len = max_ep_len

        # 使用自定义配置
        config = transformers.GPT2Config(
            vocab_size=1,
            n_embd=hidden_size,
            n_layer=n_layer,
            n_head=n_head,
            n_inner=n_inner,
            resid_pdrop=dropout,
            embd_pdrop=dropout,
            attn_pdrop=dropout,
            **kwargs
        )

        self.transformer = transformers.GPT2Model(config)

        # 嵌入层
        self.embed_timestep = nn.Embedding(max_ep_len, hidden_size)
        self.embed_return = nn.Linear(1, hidden_size)
        self.embed_state = nn.Linear(state_dim, hidden_size)
        self.embed_action = nn.Linear(act_dim, hidden_size)

        self.embed_ln = nn.LayerNorm(hidden_size)

        # 预测层
        self.predict_action = nn.Sequential(
            nn.Linear(hidden_size, act_dim),
            *([nn.Tanh()] if action_tanh else [])
        )

    def forward(
            self,
            states: torch.Tensor,
            actions: torch.Tensor,
            returns_to_go: torch.Tensor,
            timesteps: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None
    ):
        batch_size, seq_length = states.shape[0], states.shape[1]

        # 确保returns_to_go是3D张量
        if returns_to_go.dim() == 2:
            returns_to_go = returns_to_go.unsqueeze(-1)  # (batch_size, seq_length, 1)

        # 确保动作序列长度正确
        if actions.shape[1] < seq_length:
            # 填充动作序列到与状态序列相同长度
            pad_length = seq_length - actions.shape[1]
            action_padding = torch.zeros(batch_size, pad_length, self.act_dim,
                                         device=actions.device, dtype=actions.dtype)
            actions = torch.cat([actions, action_padding], dim=1)

        # 嵌入处理
        state_embeddings = self.embed_state(states)  # (batch_size, seq_length, hidden_size)
        action_embeddings = self.embed_action(actions)  # (batch_size, seq_length, hidden_size)
        returns_embeddings = self.embed_return(returns_to_go)  # (batch_size, seq_length, hidden_size)
        time_embeddings = self.embed_timestep(timesteps)  # (batch_size, seq_length, hidden_size)

        # 添加时间嵌入
        state_embeddings = state_embeddings + time_embeddings
        action_embeddings = action_embeddings + time_embeddings
        returns_embeddings = returns_embeddings + time_embeddings

        # 标准DT序列构建: (R_1, s_1, a_1, R_2, s_2, a_2, ...)
        # 将三个嵌入在序列维度上交错堆叠
        stacked_inputs = torch.stack([
            returns_embeddings, state_embeddings, action_embeddings
        ], dim=2)  # (batch_size, seq_length, 3, hidden_size)

        # 重塑为 (batch_size, 3*seq_length, hidden_size)
        stacked_inputs = stacked_inputs.reshape(batch_size, 3 * seq_length, self.hidden_size)
        stacked_inputs = self.embed_ln(stacked_inputs)

        # 创建注意力掩码
        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_length),
                                        dtype=torch.long, device=states.device)

        # 扩展注意力掩码以匹配堆叠的输入
        stacked_attention_mask = attention_mask.repeat_interleave(3, dim=1)

        # Transformer前向传播
        transformer_outputs = self.transformer(
            inputs_embeds=stacked_inputs,
            attention_mask=stacked_attention_mask,
        )
        x = transformer_outputs.last_hidden_state

        # 重塑输出: (batch_size, 3*seq_length, hidden_size) -> (batch_size, seq_length, 3, hidden_size)
        x = x.reshape(batch_size, seq_length, 3, self.hidden_size)

        # 提取状态对应的输出（用于预测动作）
        state_outputs = x[:, :, 1, :]  # (batch_size, seq_length, hidden_size)

        # 预测动作
        action_preds = self.predict_action(state_outputs)  # (batch_size, seq_length, act_dim)

        return action_preds

    def get_action(
            self,
            states: torch.Tensor,
            actions: torch.Tensor,
            returns_to_go: torch.Tensor,
            timesteps: torch.Tensor,
            **kwargs
    ):
        return self.forward(states, actions, returns_to_go, timesteps, **kwargs)[:, -1, :]