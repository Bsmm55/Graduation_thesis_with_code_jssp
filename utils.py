# -*- coding: utf-8 -*-
"""
utils.py: 包含 DRL 训练所需的工具函数和数据生成器
"""

from torch import nn
import torch
import numpy as np
import pandas as pd
import random
import json
import os

# ===========================
# 1. 神经网络辅助函数
# ===========================

def v_wrap(np_array, dtype=np.float32, device=None):
    """
    将 numpy 数组转换为 torch tensor，并移动到指定设备 (CPU/GPU)
    """
    if np_array.dtype != dtype:
        np_array = np_array.astype(dtype)
    tensor = torch.from_numpy(np_array)
    if device is not None:
        tensor = tensor.to(device)
    return tensor

def normalized_columns_initializer(weights, std=1.0):
    out = torch.randn(weights.size())
    out *= std / torch.sqrt(out.pow(2).sum(1, keepdim=True))
    return out

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        weight_shape = list(m.weight.data.size())
        fan_in = np.prod(weight_shape[1:4])
        fan_out = np.prod(weight_shape[2:4]) * weight_shape[0]
        w_bound = np.sqrt(6. / (fan_in + fan_out))
        m.weight.data.uniform_(-w_bound, w_bound)
        if m.bias is not None:
            m.bias.data.fill_(0)
    elif classname.find('Linear') != -1:
        weight_shape = list(m.weight.data.size())
        fan_in = weight_shape[1]
        fan_out = weight_shape[0]
        w_bound = np.sqrt(6. / (fan_in + fan_out))
        m.weight.data.uniform_(-w_bound, w_bound)
        if m.bias is not None:
            m.bias.data.fill_(0)

# ===========================
# 2. 数据集生成配置 (保持不变)
# ===========================
REAL_MODULE_CONFIG = {
    "Type_A": {"num": 7, "time": (4, 12)},
    "Type_B": {"num": 2, "time": (9, 17)},
    "Type_C": {"num": 10, "time": (6, 13)},
    "Type_D": {"num": 4, "time": (5, 11)},
    "Type_E": {"num": 9, "time": (7, 15)},
    "Type_F": {"num": 3, "time": (8, 18)},
    "Type_G": {"num": 6, "time": (4, 10)},
    "Type_H": {"num": 1, "time": (10, 19)},
    "Type_I": {"num": 8, "time": (7, 16)},
    "Type_J": {"num": 3, "time": (5, 14)},
    "Type_K": {"num": 6, "time": (4, 11)},
    "Type_L": {"num": 5, "time": (9, 18)},
    "Type_M": {"num": 10, "time": (3, 12)},
    "Type_N": {"num": 2, "time": (6, 14)},
    "Type_O": {"num": 4, "time": (8, 15)},
    "Type_P": {"num": 7, "time": (9, 19)},
    "Type_Q": {"num": 1, "time": (5, 13)},
    "Type_R": {"num": 9, "time": (4, 12)},
    "Type_S": {"num": 8, "time": (7, 17)},
    "Type_T": {"num": 2, "time": (6, 16)},
    "Type_U": {"num": 5, "time": (3, 11)},
    "Type_V": {"num": 10, "time": (8, 18)},
    "Type_W": {"num": 3, "time": (9, 17)},
    "Type_X": {"num": 6, "time": (7, 15)},
    "Type_Y": {"num": 4, "time": (10, 19)},
    "Type_Z": {"num": 1, "time": (5, 14)},
    "Buffer": {"num": 50, "time": (0, 0)}
}


def generate_task_file(filename, num_tasks, module_config, max_stages=6):
    """ 生成单个任务文件 """
    task_data = []
    primary_resources = [m for m in module_config.keys() if m != "Buffer"]

    # 设定：前 20% 为基数任务 (T=0)，剩下 80% 为动态任务
    num_base = int(num_tasks * 0.2)
    
    # 估算整个 workload 的大概时长，用于分布到达时间
    # 假设平均每个任务耗时 50，并行度 5 -> 总时长约 num_tasks * 10
    estimated_horizon = num_tasks * 15 

    for i in range(num_tasks):
        task_id = f"Task_{i+1}"
        data_len = random.randint(100, 500)
        priority = random.randint(1, 10) 
        
        # --- 新增：生成到达时间 ---
        if i < num_base:
            arrival_time = 0.0
        else:
            # 后续任务随机分布在时间轴上
            arrival_time = random.uniform(0, estimated_horizon)
            # 或者排序使其更有序: arrival_time = (i - num_base) * (estimated_horizon / (num_tasks - num_base))
            # 这里保持随机，更加真实
            arrival_time = float(int(arrival_time)) # 取整好看点

        num_stage = random.randint(2, max_stages)
        stage_list = []
        
        for s in range(num_stage):
            num_res_types = random.randint(1, 2)
            selected_res = random.sample(primary_resources, num_res_types)
            
            res_dict = {}
            for r in selected_res:
                max_avail = module_config[r]["num"]
                count = random.randint(1, max(1, max_avail - 1))
                res_dict[r] = count
            
            if random.random() < 0.3:
                res_dict["Buffer"] = 1

            stage_list.append({
                "stage": s + 1,
                "modules": res_dict
            })

        task_data.append({
            "task_id": task_id,
            "data_len": data_len,
            "priority": priority,
            "arrival_time": arrival_time, # <--- 保存到达时间
            "stages": json.dumps(stage_list)
        })
    
    # 按照到达时间排序 (这对环境处理很重要)
    task_data.sort(key=lambda x: x["arrival_time"])

    df_task = pd.DataFrame(task_data)
    df_task.to_csv(filename, index=False)
    print(f"✅ 生成任务文件: {filename} (Tasks: {num_tasks}, Dynamic Arrival Mode)")

def generate_fpga_rl_data(save_path="./data/"):
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    module_list = []
    for m_name, config in REAL_MODULE_CONFIG.items():
        avg_time = int(sum(config["time"]) / 2)
        module_list.append({
            "module": m_name,
            "num": config["num"],
            "makespan": avg_time
        })
    pd.DataFrame(module_list).to_csv(os.path.join(save_path, "module.csv"), index=False)
    print(f"✅ 生成资源文件: module.csv")

    generate_task_file(os.path.join(save_path, "task_50.csv"), 50, REAL_MODULE_CONFIG)
    generate_task_file(os.path.join(save_path, "task_200.csv"), 200, REAL_MODULE_CONFIG)
    generate_task_file(os.path.join(save_path, "task_1000.csv"), 1000, REAL_MODULE_CONFIG)

if __name__ == "__main__":
    generate_fpga_rl_data()