# -*- coding: utf-8 -*-
"""
trainer.py: 训练脚本 (GPU 支持版)
"""

import numpy as np
import torch
import torch.optim as optim
import os
import time
from job_env import job_shop_env
from RL_brain import ActorCritic
from utils import v_wrap

# 🔥 设置全局设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Using Device: {device}")

VERBOSE = False

def train_curriculum():
    # 课程学习配置
    curriculum_stages = [
        {"task_csv": "./data/task_50.csv", "episodes": 2000, "lr": 1e-3, "save_name": "model_stage1.pth"},
        {"task_csv": "./data/task_200.csv", "episodes": 3000, "lr": 5e-4, "save_name": "model_stage2.pth"},
        {"task_csv": "./data/task_1000.csv", "episodes": 5000, "lr": 1e-4, "save_name": "model_final.pth"},
    ]
    
    if not os.path.exists("./data/task_50.csv"):
        print("错误: 请先运行 utils.py 生成数据！")
        return

    # 初始化全局模型
    temp_env = job_shop_env(task_csv="./data/task_50.csv", verbose=VERBOSE)
    num_channels = temp_env.state_channels
    res_dim = temp_env.resource_feature_dim
    
    # 🔥 模型移动到 GPU
    model = ActorCritic(num_channels, temp_env.num_tasks, res_dim).to(device)
    
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    for stage_idx, stage_conf in enumerate(curriculum_stages):
        print(f"\n==========================================")
        print(f"🚀 开始阶段 {stage_idx+1}: {stage_conf['task_csv']}")
        print(f"   Episodes: {stage_conf['episodes']}, LR: {stage_conf['lr']}")
        print(f"==========================================")
        
        env = job_shop_env(task_csv=stage_conf['task_csv'], verbose=VERBOSE)
        num_tasks = env.num_tasks
        
        optimizer = optim.Adam(model.parameters(), lr=stage_conf['lr'])
        
        for episode in range(stage_conf['episodes']):
            # 🔥 初始化张量在 GPU 上
            hx = torch.zeros(1, 512, device=device) 
            cx = torch.zeros(1, 512, device=device)
            
            t_state_np, r_state_np = env.reset()
            # 🔥 移动数据到 GPU
            t_state = v_wrap(t_state_np, device=device)
            r_state = v_wrap(r_state_np, device=device)
            
            done = False
            ep_r = 0.0
            steps = 0
            
            values, log_probs, rewards, entropies = [], [], [], []
            max_steps = 2000 + num_tasks * 5 

            while not done and steps < max_steps:
                steps += 1
                mask = env.build_action_mask()
                
                # 模型推断（输入已经在 GPU）
                action_idx, lp, ent, val, (hx, cx) = model.choose_action(((t_state, r_state), (hx, cx)), mask)
                
                action_vec = np.zeros(num_tasks)
                action_vec[action_idx.item()] = 1 # .item() 取回 CPU 数值用于 env
                
                # 环境交互 (CPU)
                (next_t_np, next_r_np), r, done, info = env.step(action_vec)
                
                selected_lp = lp.gather(1, action_idx)
                values.append(val)
                log_probs.append(selected_lp)
                rewards.append(r)
                entropies.append(ent)
                ep_r += r
                
                # 🔥 移动下一状态到 GPU
                t_state = v_wrap(next_t_np, device=device)
                r_state = v_wrap(next_r_np, device=device)
                
                if len(rewards) >= 200 or done:
                    # 🔥 初始化计算张量在 GPU 上
                    R = torch.zeros(1, 1, device=device)
                    if not done:
                        v, _, _ = model.forward(((t_state, r_state), (hx, cx)))
                        R = v.detach()
                    values.append(R)
                    
                    p_loss, v_loss = 0, 0
                    gae = torch.zeros(1, 1, device=device)
                    
                    for i in reversed(range(len(rewards))):
                        R = 0.99 * R + rewards[i]
                        adv = R - values[i]
                        v_loss += 0.5 * adv.pow(2)
                        delta = rewards[i] + 0.99 * values[i+1] - values[i]
                        gae = gae * 0.99 * 0.95 + delta
                        p_loss -= log_probs[i] * gae.detach() + 0.01 * entropies[i]
                    
                    loss = p_loss + 0.5 * v_loss
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()
                    
                    hx = hx.detach()
                    cx = cx.detach()
                    
                    values, log_probs, rewards, entropies = [], [], [], []

            if episode % 20 == 0:
                print(f"[Stage {stage_idx+1} | Ep {episode}] Reward: {ep_r:.2f} | Makespan: {env.time_index:.1f}")

        # 保存时，建议保存到 CPU 以便兼容性
        torch.save(model.cpu().state_dict(), stage_conf['save_name'])
        model.to(device) # 保存完放回 GPU
        print(f"💾 模型已保存: {stage_conf['save_name']}")

if __name__ == '__main__':
    train_curriculum()