# 新服务器环境配置指南

## 一、前置条件

新服务器需要满足：
- **GPU**: NVIDIA 24GB+ (推荐相同 Blackwell 架构，否则需调整 torch 版本)
- **CUDA**: >=12.8 (当前使用 CUDA 12.8，驱动版本 13.2)
- **磁盘**: 至少 1TB 空闲（Gen3R 项目 ~600GB）
- **系统**: Ubuntu 22.04 / 24.04

## 二、创建目录结构

```bash
mkdir -p /workspace/projects/Gen3R
mkdir -p /home/$USER/.claude
mkdir -p /home/$USER/.codex
```

## 三、恢复 conda 环境

### 3a. 安装 Miniconda（如没有）

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p /workspace/miniconda3
eval "$(/workspace/miniconda3/bin/conda shell.bash hook)"
```

### 3b. 恢复 gen3r 环境

```bash
# 方法1: 从 conda yaml 恢复（推荐）
conda env create -f /workspace/projects/Gen3R/gen3r_env_conda.yaml
conda activate gen3r

# 方法2: 如果 yaml 有跨平台问题，手动 pip install
conda create -n gen3r python=3.11 -y
conda activate gen3r
conda install cuda-nvcc cuda-cudart-dev -c nvidia -y
pip install -r /workspace/projects/Gen3R/gen3r_env_pip.txt
```

### 3c. 安装可选依赖

```bash
pip install litlogger tensorboard wandb nvidia-ml-py3
pip install deepspeed    # Stage2 需要
```

## 四、传输数据

在原服务器上运行迁移脚本：

```bash
# 原服务器
bash /workspace/projects/Gen3R/.worktrees/gen3r-baseline-worktree/migrate_to_new_server.sh
```

或手动 rsync（如脚本不方便）：

```bash
# Gen3R 项目
rsync -avP --progress /workspace/projects/Gen3R/ \
    user@new-server:/workspace/projects/Gen3R/

# Claude Code 对话
rsync -avP --progress ~/.claude/ \
    user@new-server:~/.claude/

# Codex 对话
rsync -avP --progress ~/.codex/ \
    user@new-server:~/.codex/
```

## 五、传输后验证

### 5a. 环境验证

```bash
conda activate gen3r
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "from diffusers import WanTransformer3DModel; print('Diffusers OK')"
python -c "from gen3r.models import IGGT, GeometryAdapter; print('Gen3R OK')"
```

### 5b. Stage1 Checkpoint 验证

```bash
python -c "
import torch
from gen3r.models import GeometryAdapter

ckpt = torch.load('output/geo_adapter_iggt/ckpt_diffusers/checkpoint-1830/geo_adapter.safetensors')
print(f'GeoAdapter checkpoint loaded: {len(ckpt)} keys')
"
```

### 5c. Claude Code 验证

```bash
# 启动 Claude Code，检查 /help 是否能看到之前的对话历史
claude
# 然后在 claude 里输入 /resume 看有没有之前的 session
```

### 5d. Codex 验证

```bash
# 启动 Codex，检查对话历史
codex
```

## 六、可能的兼容性问题

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| CUDA kernel 不兼容 | GPU 架构不同 | 重新安装 torch: `pip install torch --index-url https://download.pytorch.org/whl/cu128` |
| flash-attn 报错 | Blackwell 特有 | 安装适配版本: `pip install flash-attn --no-build-isolation` |
| DeepSpeed OOM | 显存不同 | 调整 `--video_sample_n_frames` 或 batch_size |
| 路径报错 | 用户名/路径不同 | 修改脚本中硬编码路径，或创建软链接 |

## 七、传输时间估算

| 网速 | 600GB 传输时间 |
|------|---------------|
| 千兆 (125MB/s) | ~1.5 小时 |
| 百兆 (12.5MB/s) | ~14 小时 |
| rsync 增量 (已有部分) | 只传差异，很快 |
