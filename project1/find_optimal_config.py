import argparse
import logging
import time
import warnings
from typing import List, Dict, Tuple

import vllm
import subprocess
import re

import numpy as np
import torch
from datasets import load_dataset
from scipy.optimize import curve_fit
from tqdm import tqdm
from transformers import AutoConfig
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer # 确保在文件顶部导入
import csv
import os
from datetime import datetime

# 配置日志和警告
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
warnings.filterwarnings("ignore")

# --- 论文中的性能模型函数 ---

def prefill_model(x_data: np.ndarray, p1: float, p2: float, p3: float, p4: float) -> np.ndarray:
    """
    论文中的公式 (3): 预填充阶段耗时模型.
    x_data: shape (2, N), N是数据点数量. [0] 是 batch_size, [1] 是 I_B (批次中最长输入长度).
    """
    b, I_B = x_data
    return p1 * b * I_B + p2 * b + p3 * I_B + p4

def decode_model(x_data: np.ndarray, p5: float, p6: float, p7: float, p8: float) -> np.ndarray:
    """
    论文中的公式 (4): 解码阶段总耗时模型.
    x_data: shape (3, N). [0] 是 batch_size, [1] 是 I_B, [2] 是 O_B (批次中最长输出长度).
    """
    b, I_B, O_B = x_data
    
    # 公式(4)是一个等差数列求和, 可以用公式直接计算
    # T_k = (p5*b + p7) * (I_B + k) + (p6*b + p8)
    # Let A = (p5*b + p7), C = (p5*b*I_B + p6*b + p7*I_B + p8)
    # Sum(A*k + C) for k=1 to O_B = A * O_B*(O_B+1)/2 + C * O_B
    
    A = p5 * b + p7
    C = p5 * b * I_B + p6 * b + p7 * I_B + p8
    
    sum_k = O_B * (O_B + 1) / 2
    
    return A * sum_k + C * O_B

# --- 核心复现类 ---

class OptimalConfigFinder:
    def __init__(self, args):
        self.args = args
        self.model_config = AutoConfig.from_pretrained(args.model_id)
        self.prompts = self._load_and_prepare_dataset()

        self.model_properties = []

    def _load_and_prepare_dataset(self) -> List[str]:
        """加载并准备数据集."""
        logging.info(f"正在加载数据集 {self.args.dataset_id}...")
        try:
            dataset = load_dataset(self.args.dataset_id, split="train")
        except Exception:
            logging.error(f"无法加载数据集 {self.args.dataset_id}。请检查数据集名称和网络连接。")
            exit(1)
        
        # 从数据集中提取 prompts (根据数据集结构可能需要调整)
        if 'prompt' in dataset.column_names:
            prompts = [item['prompt'] for item in dataset]
        elif 'instruction' in dataset.column_names:
             prompts = [item['instruction'] for item in dataset if item['instruction']]
        elif 'text' in dataset.column_names:
            prompts = [item['text'] for item in dataset]
        else:
            logging.error("无法在数据集中找到 'prompt', 'instruction' 或 'text' 列。请检查数据集结构。")
            exit(1)
            
        logging.info(f"数据集加载完成，共 {len(prompts)} 条 prompts。")
        return prompts

    def profile_and_fit(self, tp_size: int) -> Dict[str, float]:
        """
        针对给定的张量并行度(tp_size)进行性能剖析和参数拟合.
        """
        logging.info(f"--- 开始为 TP={tp_size} 进行性能剖析 ---")
        
        # 1. 初始化 vLLM 引擎
        try:
            llm = LLM(
                model=self.args.model_id,
                tensor_parallel_size=tp_size,
                gpu_memory_utilization=self.args.gpu_mem_utilization,
                dtype='float16',
                trust_remote_code=True,
                enable_chunked_prefill=False
            )
        except Exception as e:
            logging.error(f"初始化 vLLM (TP={tp_size}) 失败: {e}")
            return None

        # --- 所有需要的静态信息 ---
        worker = llm.llm_engine.model_executor.driver_worker
        model_runner = worker.model_runner
        
        num_params = sum(p.numel() for p in model_runner.model.parameters())
        num_params *= tp_size # 总参数量
        num_layers = getattr(self.model_config, 'num_hidden_layers')
        hidden_size = getattr(self.model_config, 'hidden_size')
        
        self.model_properties = [num_params, num_layers, hidden_size]
        print(f"模型参数数量: {num_params}, 层数: {num_layers}, 隐藏层大小: {hidden_size}")

        # 2. 收集性能数据
        profiling_data = {'prefill': [], 'decode': []}
        
        pbar = tqdm(self.args.profiling_batch_sizes, desc=f"Profiling TP={tp_size}")
        for b_size in pbar:
            for i in range(self.args.num_profiling_samples):
                pbar.set_postfix_str(f"Batch Size: {b_size}, Sample: {i+1}/{self.args.num_profiling_samples}")
                
                # 随机采样 prompts
                batch_prompts = np.random.choice(self.prompts, b_size, replace=False).tolist()
                
                # 设置采样参数
                sampling_params = SamplingParams(temperature=0.0, max_tokens=self.args.max_new_tokens)
                
                # 运行推理并计时
                start_time = time.time()
                outputs = llm.generate(batch_prompts, sampling_params, use_tqdm=False)
                
                # 提取性能指标
                for out in outputs:
                    metrics = out.metrics
                    if metrics.finished_time > 0: # 确保请求已完成
                        t_prefill = metrics.first_token_time - metrics.arrival_time
                        t_decode = metrics.finished_time - metrics.first_token_time
                        
                        I_B = len(out.prompt_token_ids)
                        O_B = len(out.outputs[0].token_ids)
                        
                        if t_prefill > 0 and t_decode > 0 and O_B > 0:
                            profiling_data['prefill'].append((b_size, I_B, t_prefill))
                            profiling_data['decode'].append((b_size, I_B, O_B, t_decode))

        del llm
        torch.cuda.empty_cache()
        
        # 3. 拟合参数
        logging.info(f"TP={tp_size} 的性能数据收集完成，开始拟合参数...")
        
        # 拟合 Prefill 参数 (p1-p4)
        prefill_data = np.array(profiling_data['prefill']).T
        if prefill_data.shape[1] < 4:
            logging.error(f"TP={tp_size} 的有效 prefill 数据不足，无法拟合。")
            return None
        x_prefill = np.vstack((prefill_data[0], prefill_data[1]))
        y_prefill = prefill_data[2]
        try:
            popt_prefill, _ = curve_fit(prefill_model, x_prefill, y_prefill, maxfev=10000)
        except RuntimeError as e:
            logging.error(f"TP={tp_size} prefill 拟合失败: {e}")
            return None

        # 拟合 Decode 参数 (p5-p8)
        decode_data = np.array(profiling_data['decode']).T
        if decode_data.shape[1] < 4:
            logging.error(f"TP={tp_size} 的有效 decode 数据不足，无法拟合。")
            return None
        x_decode = np.vstack((decode_data[0], decode_data[1], decode_data[2]))
        y_decode = decode_data[3]
        try:
            popt_decode, _ = curve_fit(decode_model, x_decode, y_decode, maxfev=10000)
        except RuntimeError as e:
            logging.error(f"TP={tp_size} decode 拟合失败: {e}")
            return None

        params = {
            'p1': popt_prefill[0], 'p2': popt_prefill[1], 'p3': popt_prefill[2], 'p4': popt_prefill[3],
            'p5': popt_decode[0], 'p6': popt_decode[1], 'p7': popt_decode[2], 'p8': popt_decode[3]
        }
        logging.info(f"TP={tp_size} 参数拟合成功: {params}")
        return params

    def estimate_throughput(self, tp_size: int, params: Dict[str, float]) -> float:
        """
        实现 Algorithm 1 来估算系统吞吐量.
        """
        logging.info(f"--- 开始为 TP={tp_size} 估算吞吐量 ---")
        
        # 1. 准备评估数据
        eval_requests = []
        sampled_prompts = np.random.choice(self.prompts, self.args.eval_requests_count, replace=False)
        # TODO: 使用更复杂的输出长度预测器，这里用平均值代替
        avg_output_len = self.args.max_new_tokens // 2 
        
        # 使用 vLLM tokenizer 获取输入长度
        tokenizer = AutoTokenizer.from_pretrained(self.args.model_id, trust_remote_code=True)
        for prompt in sampled_prompts:
            input_len = len(tokenizer.encode(prompt))
            eval_requests.append({'input': input_len, 'output': avg_output_len})
        del tokenizer
        torch.cuda.empty_cache()

        # 2. 计算可用 KV 缓存 (公式 1, 2)
        BYTES_PER_PARAM = 2 # FP16
        num_params, num_layers, hidden_size = self.model_properties
        
        total_gpu_mem_bytes = self.args.gpu_mem_gb * (1024**3)
        usable_mem_per_gpu = total_gpu_mem_bytes * self.args.gpu_mem_utilization
        engine_reserved_mem = self.args.engine_reserved_mem_gb * (1024**3)
        
        model_mem_per_gpu = (num_params / tp_size) * BYTES_PER_PARAM
        
        available_kv_cache_bytes = (usable_mem_per_gpu - engine_reserved_mem) * tp_size - model_mem_per_gpu * tp_size
        
        if available_kv_cache_bytes < 0:
            logging.warning(f"TP={tp_size} 模型大小超过可用内存，无法部署。")
            return 0.0

        # 3. 模拟批处理 (Algorithm 1)
        total_time = 0.0
        batched_req_num = 0
        q = len(eval_requests)

        while batched_req_num < q:
            current_batch = []
            begin_idx = batched_req_num
            
            for r_idx in range(begin_idx, q):
                req = eval_requests[r_idx]
                
                # 计算如果加入此请求，批次所需的KV缓存
                # 这里简化处理，直接用 (input+output)*len，实际 vLLM 更高效
                kv_cache_per_token = 2 * num_layers * hidden_size * BYTES_PER_PARAM
                
                temp_batch = current_batch + [req]
                total_tokens_in_batch = sum(r['input'] + r['output'] for r in temp_batch)
                kv_needed = total_tokens_in_batch * kv_cache_per_token

                if kv_needed <= available_kv_cache_bytes:
                    current_batch.append(req)
                else:
                    break # 当前批次已满
            
            if not current_batch:
                logging.error("单个请求所需的KV缓存超过了可用内存，无法处理。")
                break # 避免死循环
            
            # 使用模型预测批处理时间
            b = len(current_batch)
            I_B = max(r['input'] for r in current_batch)
            O_B = max(r['output'] for r in current_batch)
            
            x_prefill = np.array([[b], [I_B]])
            t_prefill = prefill_model(x_prefill, **{k:v for k,v in params.items() if k in ['p1','p2','p3','p4']})
            
            x_decode = np.array([[b], [I_B], [O_B]])
            t_decode = decode_model(x_decode, **{k:v for k,v in params.items() if k in ['p5','p6','p7','p8']})

            total_time += (t_prefill[0] + t_decode[0])
            batched_req_num += len(current_batch)
            
        # 4. 计算最终吞吐量
        total_tokens = sum(r['input'] + r['output'] for r in eval_requests)
        instance_throughput = total_tokens / total_time if total_time > 0 else 0
        
        num_instances = self.args.num_gpus_total // tp_size
        system_throughput = instance_throughput * num_instances
        
        logging.info(f"TP={tp_size} 估算结果: 实例吞吐量={instance_throughput:.2f} tokens/s, 系统吞吐量={system_throughput:.2f} tokens/s")
        return system_throughput

        # 将这个新方法添加到你的 OptimalConfigFinder 类里面
    
    def _get_hardware_info(self) -> Dict[str, any]:
        """
        以编程方式收集关键的硬件和软件版本信息。
        """
        info = {}
        try:
            # 1. 从 PyTorch 获取 GPU 信息
            info['gpu_model'] = torch.cuda.get_device_name(0)
            total_mem_bytes = torch.cuda.get_device_properties(0).total_memory
            info['gpu_memory_gb'] = round(total_mem_bytes / (1024**3), 2)
            
            # 2. 关键的软件版本
            info['torch_version'] = torch.__version__
            info['cuda_version_torch'] = torch.version.cuda
            info['vllm_version'] = vllm.__version__

            # 3. 从 nvidia-smi 命令获取 NVIDIA 驱动版本 (避免增加新依赖)
            try:
                result = subprocess.run(['nvidia-smi', '-q'], capture_output=True, text=True, check=True)
                driver_match = re.search(r'Driver Version\s+:\s+([\d\.]+)', result.stdout)
                info['nvidia_driver_version'] = driver_match.group(1) if driver_match else "N/A"
            except (FileNotFoundError, subprocess.CalledProcessError):
                info['nvidia_driver_version'] = "nvidia-smi not found"

        except Exception as e:
            logging.error(f"无法收集完整的硬件信息: {e}")
            # 如果出错，用占位符填充，确保程序不会崩溃
            for key in ['gpu_model', 'gpu_memory_gb', 'torch_version', 'cuda_version_torch', 'vllm_version', 'nvidia_driver_version']:
                info.setdefault(key, "N/A")
                
        return info

    def run(self):
        """
        执行单个TP配置的完整流程，并将包含硬件信息的详细结果写入CSV进行比较。
        """
        # --- 1. 定义结果文件和包含硬件信息的表头 ---
        results_csv_path = "results.csv"
        fieldnames = [
            "timestamp", "model_id", "tp_config", "system_throughput",
            "gpu_model", "gpu_memory_gb", "num_gpus_total", "nvidia_driver_version",
            "torch_version", "cuda_version_torch", "vllm_version",
            "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8"
        ]
        
        # --- 2. 收集硬件信息并执行实验 ---
        hardware_info = self._get_hardware_info()
        tp = self.args.tp_config
        
        if tp > self.args.num_gpus_total:
            logging.warning(f"跳过 TP={tp}，因为它超过了总GPU数 {self.args.num_gpus_total}。")
            return

        fitted_params = self.profile_and_fit(tp)
        if fitted_params:
            throughput = self.estimate_throughput(tp, fitted_params)
        else:
            throughput = 0.0

        # --- 3. 准备并将当前结果写入CSV ---
        current_result = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model_id": self.args.model_id, # 记录更有意义的模型名
            "tp_config": tp,
            "system_throughput": throughput,
            "num_gpus_total": self.args.num_gpus_total,
            **hardware_info,
            **(fitted_params or {f'p{i+1}': 0 for i in range(8)})
        }
        
        file_exists = os.path.exists(results_csv_path)
        with open(results_csv_path, 'a', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(current_result)
        logging.info(f"当前结果已写入 {results_csv_path}")

        # --- 4. 读取所有历史结果并找到最优解 ---
        all_results = []
        if os.path.exists(results_csv_path):
            with open(results_csv_path, 'r') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    try:
                        row['system_throughput'] = float(row['system_throughput'])
                        all_results.append(row)
                    except (ValueError, KeyError):
                        continue # 跳过格式错误的行
        
        
        relevant_results = [
            r for r in all_results 
            if r.get('model_id') == current_result['model_id'] and \
            r.get('gpu_model') == current_result['gpu_model']
        ]
        
        best_run = max(relevant_results, key=lambda x: x['system_throughput']) if relevant_results else None
        
        # --- 5. 格式化并打印包含硬件信息的最终报告 ---
        print("\n" + "="*60)
        print("                    实验环境与硬件信息")
        print("="*60)
        print(f"  GPU 型号:         {hardware_info.get('gpu_model', 'N/A')}")
        print(f"  GPU 显存:         {hardware_info.get('gpu_memory_gb', 'N/A')} GB")
        print(f"  NVIDIA 驱动版本:  {hardware_info.get('nvidia_driver_version', 'N/A')}")
        print(f"  PyTorch 版本:     {hardware_info.get('torch_version', 'N/A')}")
        print(f"  CUDA for PyTorch: {hardware_info.get('cuda_version_torch', 'N/A')}")
        print(f"  vLLM 版本:        {hardware_info.get('vllm_version', 'N/A')}")
        print("="*60)

        print("\n" + "="*60)
        print("                    本次运行详细报告")
        print("="*60)
        print(f"  模型: {current_result['model_id']}, TP 配置: {tp}")
        print(f"  估算系统吞吐量: {throughput:.2f} tokens/s")
        print("------------------------------------------------------------")
        if fitted_params:
            for i in range(1, 9):
                key = f'p{i}'
                print(f"    参数 {key:<3}: {fitted_params.get(key, 0):.8f}")
        else:
            print("    没有有效的拟合参数。")
        print("="*60)
        
        if best_run:
            print("\n" + "="*60)
            print("                    历史最优配置（所有模型）")
            print("="*60)
            print(f"  记录于:           {best_run.get('timestamp', 'N/A')}")
            print(f"  硬件环境 (GPU):   {best_run.get('gpu_model', 'N/A')}")
            print(f"  模型 ID:          {best_run.get('model_id', 'N/A')}")
            print(f"  最优 TP 配置:     {best_run.get('tp_config', 'N/A')}")
            print(f"  最高吞吐量:       {best_run.get('system_throughput', 0.0):.2f} tokens/s")
            print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="复现论文第一步：寻找单机最优部署配置")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3-8B", help="要测试的Hugging Face模型ID")
    parser.add_argument("--dataset_id", type=str, default="databricks/databricks-dolly-15k", help="用于生成 prompts 的数据集ID")
    parser.add_argument("--num_gpus_total", type=int, default=torch.cuda.device_count(), help="服务器上的总GPU数量")
    parser.add_argument("--tp_config", type=int, default=1, help="要测试的张量并行度列表，用逗号分隔")
    
    # 剖析参数
    parser.add_argument("--profiling_batch_sizes", type=int, nargs='+', default=[1, 2, 4, 8, 16], help="性能剖析时使用的批次大小")
    parser.add_argument("--num_profiling_samples", type=int, default=5, help="每个批次大小的采样次数")
    parser.add_argument("--max_new_tokens", type=int, default=256, help="剖析和评估时生成的最大token数")

    # 估算参数
    parser.add_argument("--eval_requests_count", type=int, default=200, help="用于吞吐量估算的请求数量")

    # 硬件和引擎参数 (与论文对齐)
    parser.add_argument("--gpu_mem_gb", type=int, default=32, help="单个GPU的显存大小(GB)")
    parser.add_argument("--gpu_mem_utilization", type=float, default=0.9, help="vLLM的GPU内存使用率")
    parser.add_argument("--engine_reserved_mem_gb", type=float, default=2.0, help="引擎为CUDA graph等保留的内存(GB)")

    np.random.seed(42)
    torch.manual_seed(42)

    args = parser.parse_args()
    
    finder = OptimalConfigFinder(args)
    finder.run()