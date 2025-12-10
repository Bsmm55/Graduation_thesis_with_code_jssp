# -*- coding: utf-8 -*-
"""
job_env.py: FPGA 任务调度强化学习环境
"""

import numpy as np
import pandas as pd
import json
import heapq

class job_shop_env():
    def __init__(self, module_csv='./data/module.csv', task_csv='./data/task.csv', verbose=False):
        print("======== 初始化 FPGA 任务调度环境 (Pipeline Mode) ========")
        self.verbose = verbose
        
        # 1. 读取资源
        module_df = pd.read_csv(module_csv)
        self.modules = {row["module"]: (row["num"], row["makespan"]) for _, row in module_df.iterrows()}
        self.module_list = list(self.modules.keys())
        self.module_num = {m: self.modules[m][0] for m in self.module_list}
        self.module_makespan = {m: self.modules[m][1] for m in self.module_list}
        self.total_buffer = self.module_num.get("Buffer", 50)

        # 2. 读取任务
        task_df = pd.read_csv(task_csv)
        self.tasks = []
        for _, row in task_df.iterrows():
            task_info = {
                "task_id": row["task_id"],
                "data_len": row["data_len"],
                "priority": row["priority"],
                "arrival_time": row.get("arrival_time", 0.0),
                "stages": []
            }
            stages_data = json.loads(row["stages"])
            for stage in stages_data:
                mod_req = stage["modules"]
                if isinstance(mod_req, str):
                    req_dict = {}
                    for m in mod_req.split("+"):
                        req_dict[m] = req_dict.get(m, 0) + 1
                    stage["modules"] = req_dict
                elif isinstance(mod_req, dict):
                    stage["modules"] = mod_req
                task_info["stages"].append(stage)
            self.tasks.append(task_info)

        # 3. 归一化参数计算 
        # 计算整个任务集中可能出现的最大单阶段耗时，用于归一化
        if self.tasks:
            self.max_processing_time = 0.0
            for task in self.tasks:
                for stage in task["stages"]:
                    req_counts = stage["modules"]
                    time = max(
                        self.module_makespan.get(m, 0) + task["data_len"] 
                        for m in req_counts.keys()
                    )
                    if time > self.max_processing_time: self.max_processing_time = time
            self.max_priority = max(task["priority"] for task in self.tasks)
        else:
            self.max_processing_time, self.max_priority = 1.0, 1.0

        self.num_tasks = len(self.tasks)
        self.num_modules = len(self.module_list)
        self.state_channels = 6  
        self.resource_feature_dim = self.num_modules * 2 
        self.state_dim = (self.num_tasks, self.state_channels) 
        self.action_dim = self.num_tasks 
        
        self.reset()

    def reset(self):
        self.time_index = 0.0
        self.done = False
        self.available_modules = self.module_num.copy()
        
        self.task_current_stage = np.zeros(self.num_tasks, dtype=int)
        self.task_status = np.zeros(self.num_tasks, dtype=int) 
        self.task_busy = np.zeros(self.num_tasks, dtype=int)
        self.task_started = np.zeros(self.num_tasks, dtype=int)
        
        self.task_arrived = np.zeros(self.num_tasks, dtype=int)

        self.running_tasks_heap = [] 
        
        self.arrival_queue = []
        for i, task in enumerate(self.tasks):
            heapq.heappush(self.arrival_queue, (task["arrival_time"], i))
            
        self._process_arrivals()
        
        return self.build_state()

    def _process_arrivals(self):
        while len(self.arrival_queue) > 0:
            arr_time, t_id = self.arrival_queue[0]
            if arr_time <= self.time_index:
                heapq.heappop(self.arrival_queue)
                self.task_arrived[t_id] = 1 
            else:
                break

    def step(self, action):
        reward = 0.0
        scheduled_indices = []
        done_jobs = [] 
        stage_done_jobs = []
        
        # --- 1. 调度决策 ---
        for i in range(self.num_tasks):
            if int(action[i]) != 1: continue
            if self.task_status[i] == 1 or self.task_busy[i] == 1: continue 
            if self.task_arrived[i] == 0: continue 

            stage_idx = self.task_current_stage[i]
            if stage_idx >= len(self.tasks[i]["stages"]): continue

            req_counts = self.tasks[i]["stages"][stage_idx]["modules"]
            
            can_run = True
            for m, cnt in req_counts.items():
                if self.available_modules.get(m, 0) < cnt:
                    can_run = False; break

            if can_run:
                for m, cnt in req_counts.items(): self.available_modules[m] -= cnt
                # Time = Latency + DataLen
                proc_time = max(
                    self.module_makespan.get(m, 0) + self.tasks[i]["data_len"] 
                    for m in req_counts.keys()
                )
                finish_time = self.time_index + proc_time
                
                self.task_busy[i] = 1
                self.task_started[i] = 1
                heapq.heappush(self.running_tasks_heap, (finish_time, i, req_counts))
                scheduled_indices.append(i)
                reward += 0.1
            else:
                reward -= 0.1

        # --- 2. 时间推进 ---
        should_forward = (len(scheduled_indices) == 0)
        if should_forward:
            next_finish = self.running_tasks_heap[0][0] if self.running_tasks_heap else float('inf')
            next_arrival = self.arrival_queue[0][0] if self.arrival_queue else float('inf')
            next_event_time = min(next_finish, next_arrival)
            
            if next_event_time != float('inf') and next_event_time > self.time_index:
                self.time_index = next_event_time

        # 处理事件
        self._process_arrivals()

        while len(self.running_tasks_heap) > 0:
            f_time, t_id, res_used = self.running_tasks_heap[0]
            if f_time <= self.time_index:
                heapq.heappop(self.running_tasks_heap)
                for m, cnt in res_used.items(): self.available_modules[m] += cnt
                self.task_busy[t_id] = 0
                self.task_current_stage[t_id] += 1
                stage_done_jobs.append(t_id)
                
                if self.task_current_stage[t_id] >= len(self.tasks[t_id]["stages"]):
                    self.task_status[t_id] = 1
                    done_jobs.append(t_id)
                    p_score = (self.tasks[t_id]["priority"] / self.max_priority) * 10.0
                    reward += p_score
            else:
                break

        # 3. 动态 WIP 惩罚
        current_buffer = self.available_modules.get("Buffer", 50)
        buffer_used = self.total_buffer - current_buffer
        buffer_usage_ratio = buffer_used / (self.total_buffer + 1e-9)

        wip_indices = np.where((self.task_started == 1) & (self.task_status == 0))[0]
        if len(wip_indices) > 0:
            wip_cost = 0.0
            penalty_factor = 1.0
            if buffer_usage_ratio > 0.8: penalty_factor = 10.0
            if buffer_usage_ratio > 0.9: penalty_factor = 50.0
            for idx in wip_indices:
                p_factor = self.tasks[idx]["priority"] / self.max_priority
                wip_cost += (0.01 + 0.02 * p_factor) * penalty_factor
            reward -= wip_cost

        self.done = bool(np.all(self.task_status == 1))
        
        info = {
            "scheduled_tasks": scheduled_indices,
            "done_jobs": done_jobs,
            "stage_done_jobs": stage_done_jobs,
            "current_time": self.time_index,
            "running_jobs_count": len(self.running_tasks_heap),
            "arrived_jobs_count": int(np.sum(self.task_arrived))
        }
        
        if self.verbose:
            if scheduled_indices or done_jobs or stage_done_jobs or (self.arrival_queue and self.arrival_queue[0][0] <= self.time_index):
                 pass

        return self.build_state(), reward, self.done, info

    def build_state(self):
        t_state = np.zeros((self.state_channels, self.num_tasks), dtype=np.float32)
        for i in range(self.num_tasks):
            if self.task_arrived[i] == 0: continue

            stage_idx = self.task_current_stage[i]
            total_stages = len(self.tasks[i]["stages"]) if self.tasks[i]["stages"] else 1
            
            t_state[0, i] = float(self.task_status[i])
            t_state[1, i] = float(stage_idx) / float(total_stages)
            
            if stage_idx < total_stages:
                req = self.tasks[i]["stages"][stage_idx]["modules"]
                can = all(self.available_modules.get(m,0) >= c for m,c in req.items())
                t_state[2, i] = 1.0 if can else 0.0
                raw_time = max(
                    self.module_makespan.get(m,0) + self.tasks[i]["data_len"] 
                    for m in req.keys()
                )
                t_state[3, i] = raw_time / (self.max_processing_time + 1e-9)
            
            t_state[4, i] = self.tasks[i]["priority"] / (self.max_priority + 1e-9)
            t_state[5, i] = float(self.task_busy[i])

        r_state = np.zeros(self.num_modules * 2, dtype=np.float32)
        module_remaining_times = {m: [] for m in self.module_list}
        for finish_t, _, reqs in self.running_tasks_heap:
            remain = finish_t - self.time_index
            for m, cnt in reqs.items(): module_remaining_times[m].append(remain)

        for i, m in enumerate(self.module_list):
            used = self.module_num[m] - self.available_modules[m]
            r_state[i*2] = used / (self.module_num[m] + 1e-9)
            remains = module_remaining_times.get(m, [])
            if remains: r_state[i*2 + 1] = (sum(remains)/len(remains)) / (self.max_processing_time + 1e-9)

        return t_state, r_state

    def build_action_mask(self):
        mask = np.zeros(self.num_tasks, dtype=np.float32)
        for i in range(self.num_tasks):
            if self.task_status[i] == 1: continue
            if self.task_busy[i] == 1: continue
            if self.task_arrived[i] == 0: continue 

            stage_idx = self.task_current_stage[i]
            if stage_idx >= len(self.tasks[i]["stages"]): continue
            req = self.tasks[i]["stages"][stage_idx]["modules"]
            if all(self.available_modules.get(m,0) >= c for m,c in req.items()): mask[i] = 1.0
        return mask