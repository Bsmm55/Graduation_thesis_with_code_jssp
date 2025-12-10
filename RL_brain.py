# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import normalized_columns_initializer, weights_init

class ActorCritic(nn.Module):
    def __init__(self, num_channels, num_tasks, resource_feature_dim):
        super(ActorCritic, self).__init__()
        
        self.conv1 = nn.Conv1d(num_channels, 32, kernel_size=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=1)
        self.resource_fc = nn.Linear(resource_feature_dim, 64)
        self.global_fusion = nn.Linear(64 + 64, 128)
        
        # 512 隐藏层
        self.lstm = nn.LSTMCell(128, 512) 
        
        self.critic_linear = nn.Linear(512, 1)
        self.actor_conv = nn.Conv1d(64 + 512 + 64, 1, kernel_size=1)

        self.apply(weights_init)
        self.actor_conv.weight.data = normalized_columns_initializer(self.actor_conv.weight.data, 0.01)
        self.actor_conv.bias.data.fill_(0)
        self.critic_linear.weight.data = normalized_columns_initializer(self.critic_linear.weight.data, 1.0)
        self.critic_linear.bias.data.fill_(0)
        self.lstm.bias_ih.data.fill_(0)
        self.lstm.bias_hh.data.fill_(0)
        self.train()

    def forward(self, inputs):
        (t_state, r_state), (hx, cx) = inputs
        if t_state.dim() == 2: t_state = t_state.unsqueeze(0)
        if r_state.dim() == 1: r_state = r_state.unsqueeze(0)
        
        x = F.relu(self.conv1(t_state))
        x_tasks = F.relu(self.conv2(x)) 
        
        x_global_task = torch.mean(x_tasks, dim=2) 
        x_res = F.relu(self.resource_fc(r_state)) 
        
        fusion = torch.cat([x_global_task, x_res], dim=1) 
        fusion = F.relu(self.global_fusion(fusion))
        
        hx, cx = self.lstm(fusion, (hx, cx)) 
        
        B, _, N = x_tasks.size()
        hx_exp = hx.unsqueeze(2).expand(-1, -1, N)    
        res_exp = x_res.unsqueeze(2).expand(-1, -1, N)
        
        actor_in = torch.cat([x_tasks, hx_exp, res_exp], dim=1)
        logits = self.actor_conv(actor_in).squeeze(1) 
        value = self.critic_linear(hx)
        
        return value, logits, (hx, cx)

    def choose_action(self, inputs, action_mask):
        (t_s, r_s), (hx, cx) = inputs
        value, logits, (hx, cx) = self.forward(((t_s, r_s), (hx, cx)))
        
        # 确保 mask 在同一设备
        mask_t = torch.from_numpy(action_mask).float().to(logits.device).unsqueeze(0)
        masked_logits = logits + (mask_t - 1.0) * 1e9
        probs = F.softmax(masked_logits, dim=-1)
        
        if mask_t.sum() == 0:
            # 🔥 修改点：指定 device
            action = torch.randint(0, logits.size(1), (1, 1), device=logits.device)
        else:
            action = probs.multinomial(num_samples=1).detach()
            
        log_probs = F.log_softmax(masked_logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=1, keepdim=True)
        
        return action, log_probs, entropy, value, (hx, cx)