#!/bin/bash
# ============================================================
# Gen3R 完整迁移脚本
# 将整个项目、对话记录、环境配置迁移到新服务器
#
# 使用方法：
#   1. 修改下面的 NEW_SERVER 为新服务器地址
#   2. 在新服务器上先创建目录结构
#   3. 运行此脚本
# ============================================================
set -e

# ===== 配置 =====
NEW_SERVER="user@new-server-ip"   # 替换为新服务器地址
NEW_PORT="22"                       # SSH 端口，默认 22

RSYNC_OPTS="-avP --progress -e ssh"

# ===== 第1步：Gen3R 项目全部数据 (~599GB) =====
echo "=== 1/5: 传输 Gen3R 项目全部数据 (~599GB) ==="

rsync $RSYNC_OPTS \
    /workspace/projects/Gen3R/ \
    ${NEW_SERVER}:/workspace/projects/Gen3R/

# ===== 第2步：Stage1 训练输出（已在 Gen3R 目录下，确认完整） =====
echo "=== 2/5: 确认 Stage1 输出完整 ==="

rsync $RSYNC_OPTS \
    /workspace/projects/Gen3R/.worktrees/gen3r-baseline-worktree/output/ \
    ${NEW_SERVER}:/workspace/projects/Gen3R/.worktrees/gen3r-baseline-worktree/output/

# ===== 第3步：Claude Code 全部数据 =====
echo "=== 3/5: 传输 Claude Code 数据 (~19MB) ==="

rsync $RSYNC_OPTS \
    /home/qyh/.claude/ \
    ${NEW_SERVER}:/home/qyh/.claude/

# ===== 第4步：Codex 全部数据 =====
echo "=== 4/5: 传输 Codex 数据 (~214MB) ==="

rsync $RSYNC_OPTS \
    /home/qyh/.codex/ \
    ${NEW_SERVER}:/home/qyh/.codex/

# ===== 第5步：conda 环境导出文件 =====
echo "=== 5/5: 传输 conda 环境配置 ==="

rsync $RSYNC_OPTS \
    /workspace/projects/Gen3R/gen3r_env_conda.yaml \
    /workspace/projects/Gen3R/gen3r_env_pip.txt \
    ${NEW_SERVER}:/workspace/projects/Gen3R/

echo ""
echo "============================================"
echo "  迁移完成！接下来在新服务器上执行："
echo "  1. 恢复 conda 环境："
echo "     conda env create -f /workspace/projects/Gen3R/gen3r_env_conda.yaml"
echo "     conda activate gen3r"
echo "     pip install -r /workspace/projects/Gen3R/gen3r_env_pip.txt"
echo ""
echo "  2. 验证 GPU："
echo "     nvidia-smi"
echo "     python -c 'import torch; print(torch.cuda.is_available())'"
echo ""
echo "  3. 验证 Stage1 checkpoint："
echo "     ls /workspace/projects/Gen3R/.worktrees/gen3r-baseline-worktree/output/geo_adapter_iggt/ckpt_diffusers/"
echo ""
echo "  4. 启动 Claude Code / Codex 检查对话记录"
echo "============================================"
