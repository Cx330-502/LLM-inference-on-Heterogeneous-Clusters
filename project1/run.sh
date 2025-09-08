#!/bin/bash
set -e # 如果任何命令失败，则立即退出脚本

MODEL_PATH="/home/zhouxiao25/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"

# 你想要测试的TP配置列表
TP_CONFIGS=(1 2) 

echo "开始执行所有TP配置的测试..."

for tp in "${TP_CONFIGS[@]}"; do
    echo ""
    echo "-------------------------------------------------------"
    echo "                 正在运行 TP = $tp"
    echo "-------------------------------------------------------"
    
    uv run find_optimal_config.py \
        --num_gpus_total 2 \
        --model_id "$MODEL_PATH" \
        --tp_config "$tp" # 注意这里变成了 --tp_config
done

echo ""
echo "所有测试已完成！"