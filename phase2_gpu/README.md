# Round 16 · GPU 竞速

**第二十一步**　[MoriZwanzigMuon 的 PINN 四组分层实验与六卡启动](STEP21.md) · [Round 16 正式结果与研究裁决](../experiments/round16/README.md)。新入口为 `bash run_step21.sh --plan`，无需下载语料。

## Round 16 原六卡入口

NanoGPT 开跑前请按[数据来源、离线验收与复现步骤](DATA.md)核对 FineWeb-Edu 双域切片。

请先查看[六卡运行与故障恢复指南](SIX_GPU.md)。已进入 `phase2_gpu/` 且已激活 CUDA 版 PyTorch 环境时，直接运行

```bash
bash run_6x3090.sh
```

脚本检查六卡、准备语料，运行高维初筛、两项网络的单独选参与配对确认，归档至 `results/six-*.tar.gz`。用 `--check` 只查卡，`--smoke` 走短流程。正式和短测结果分目录保存。

## 单卡入口

在 Linux 单卡、Python 3.10+、已安装 CUDA 版 PyTorch 2.4+ 的环境中执行。首次准备语料需要访问 Hugging Face 和 GPT-2 词表。三条命令在同一个 Bash 窗口依次运行。

```bash
git clone https://github.com/HaiTaoYan-NanKai/epmuon-research.git && cd epmuon-research/phase2_gpu && python test_phase2.py && python bench_highdim_gpu.py
python bench_pinn_gpu.py
python -m pip install -r requirements-data.txt && python prepare_data.py && python bench_nanogpt_gpu.py
```

已有仓库可在根目录运行 `git pull --ff-only` 后进入 `phase2_gpu`。日志逐次写入 `results/{highdim,pinn,nanogpt}/`。复跑请用 `--out` 指向新目录。三个入口都支持 `--dtype fp32|bf16`、`--rank 4|8`、`--refresh-period 30`、`--tilt-rank 0`。CPU 仅供冒烟。

| 实验 | 默认预算与主指标 |
|---|---|
| 高维 | 64×64、256×128，各做三档双边旋转、脉冲、半程切换、白噪声叠加 AR(0.8)。目标奇异值与主曲率均按 `k^(-1.2)` 衰减。每个方法、尺寸、场景各试 4 个固定 LR，按 1200 步中后 900 步平均跟踪损失选取，记录每元素更新 RMS 及内积。 |
| PINN | FP32，8 层宽 128 正弦 MLP。单位方形反平面剪切 Helmholtz 方程 −Δu−(6.5π)²u=f，齐次 Dirichlet，真解为 (1,1) 模态加半幅 (8,8) 模态。每个 LR 20 秒，确认每次 120 秒，比较 128² 网格相对 L2。 |
| NanoGPT | BF16，26,513,664 参数，4 层、6 头、上下文 256。每个 LR 30 秒，确认每次 180 秒，训练时间过半切域，比较最终两域等权验证交叉熵。另记两域步数、损失、总 token 和峰值显存。 |

[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) 的 sample-10BT 按教育评分 3 和 ≥4 分域。每域 800 万训练 token、262144 验证 token，验证前 1/4 专用于调参，按文档隔离。可用 `python prepare_data.py --parquet /path/*.parquet` 读取本地同格式分片。训练语料留在本地，正式实验已公开脱敏结果。

**一致性**　两主线与五条矩阵基线共享同一五次多项式迭代 5 次，状态 FP32。AdamW 独立参照。SoftMusec 用增广矩阵 [M, DI] 的 NS5 左块近似逐奇异值软截断并回写动量，固定 D 依次为 0.125、0.01、0.001，参数更新用裁剪动量除以 D。无逐步 RMS 配平。偏置统一 AdamW，GPT 的嵌入与归一化也统一 AdamW。

**几何**　Cosserat 对上一 NS5 帧做两次三次多项式修正与薄 QR，仅供正交分解。当前 NS5 方向右乘两次定点迭代近似的 Cayley 变换，相干系数乘以受 0.3 和单位动量弦长共同约束的预测幅度。恒定方向不会因帧误差获得额外旋转。限角不能保证当前梯度下降。Mori 每 30 步以两轮块幂迭代刷新左子空间，仅保存一个秩 8 基，宏观与微观 β 为 0.7、0.98。

**扩卡判据**　种子 901 调参，两项真实任务各方法各试 3 个 LR。固定所选 LR 后，种子 1200、1201、1202 配对确认。计时含取批、前后向、更新和 CUDA 同步，验证另计。每步同步，容许至多 1% 计时偏差。任一真实任务，同一主线逐种子严格优于当次六条基线最优值即 `GO`。缺项、非有限、超时或 CPU 测试记 `HOLD`。查看各自的 `screen.csv`，三种子只用于扩卡筛选。
