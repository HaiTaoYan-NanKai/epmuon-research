# 六张 RTX 3090 的运行指南

每张卡同时只跑一个独立实验。每个任务与种子的八种方法在同一卡上依次比较。模型、批量大小、优化器和单卡学习率网格保持不变。

## 1. 登录与获取代码

在同一台 Linux 计算节点上使用 Bash。需要 Git、Python 3.10+、CUDA 版 PyTorch 2.4+、可用的 `nvidia-smi`。请先激活实验室的 GPU Python 环境。使用作业调度系统时，在已分配六张卡的作业内操作，保留调度器设置的 `CUDA_VISIBLE_DEVICES`。以下路径以放在家目录为例。

首次使用

```bash
cd ~
git clone https://github.com/HaiTaoYan-NanKai/epmuon-research.git
cd epmuon-research/phase2_gpu
```

已有仓库时

```bash
cd ~/epmuon-research
git switch main && git pull --ff-only
cd phase2_gpu
```

## 2. 检查环境

```bash
nvidia-smi -L
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())'
bash run_6x3090.sh --check
bash run_6x3090.sh --plan
```

`--check` 应显示 6 个不同的 GPU UUID。默认按可见设备筛选，恰好选到六张 RTX 3090 才运行。跳过 4090，发现选中卡已有计算进程时退出。请勿终止他人任务。若有更多 3090 且自行分配，先用 `nvidia-smi --query-gpu=index,uuid,name --format=csv` 查看，再把获准使用的六个完整 GPU UUID 以逗号连接填入 `CUDA_VISIBLE_DEVICES`。槽位按选择顺序排列，程序打印实际物理编号。

首次运行需要能访问 Hugging Face 与 GPT-2 词表。脚本只在缺少语料依赖时将它们安装在 `results/.data-tools-*`，沿用当前环境的 PyTorch。语料由一个进程准备，可与高维初筛重叠。已有本项目生成的 `data/fineweb.json` 和四个 bin 文件时直接复用。

离线节点可在联网机器上进入同一版 `phase2_gpu/`，运行下面两行，把完整 `data/` 目录复制到计算节点的 `phase2_gpu/data/`，或在启动时用 `--data-dir /absolute/path/to/data` 指定。不要把语料推送到公共仓库。

```bash
python -m pip install -r requirements-data.txt
python prepare_data.py
```

请按[双域数据说明](DATA.md)核对离线包。在空闲的 RTX 3090 上运行以下命令，使用实验室原始 ZIP 时可追加 `--archive ~/epmuon-fineweb-edu.zip`。此验收独立于正式实验。

```bash
python -s verify_nanogpt_data.py --device cuda:0
```

## 3. 短测和正式启动

首轮建议先跑短测。短测会准备完整语料、缩短训练和验证，不参与扩卡判定，`HOLD` 是预期状态。看到 `RESULT` 后再启正式实验。

```bash
bash run_6x3090.sh --smoke
```

正式一键运行

```bash
bash run_6x3090.sh
```

远程 SSH 如需后台运行，可改用以下方式，避免重复启动。在调度系统中应遵循分配的作业时限。

```bash
mkdir -p results
log="results/console-$(date +%Y%m%d-%H%M%S).log"
nohup bash run_6x3090.sh >"$log" 2>&1 </dev/null &
echo "PID=$!  LOG=$log"
tail -f "$log"
```

此时 Ctrl+C 仅退出日志查看。前台运行时 Ctrl+C 会中断调度，并停止其创建的子进程。所有相对路径都以脚本目录为准。可用 `--stage highdim`、`--stage neural`、`--stage pinn` 或 `--stage nanogpt` 单独运行某一部分。仅运行 PINN 或高维时无需语料。

## 4. 分配与时间公平性

| 槽位 | 高维任务，每项两种尺寸 | 独立选参的训练时间 | 确认任务与种子 |
|---|---|---:|---|
| 0 | rotate_1 | 210 秒 | PINN 1200 |
| 1 | rotate_4 | 210 秒 | PINN 1201 |
| 2 | rotate_16 | 210 秒 | PINN 1202 |
| 3 | spike | 210 秒 | NanoGPT 1200 |
| 4 | data_switch | 180 秒 | NanoGPT 1201 |
| 5 | noise | 180 秒 | NanoGPT 1202 |

- 高维仍为定步数测试。12 个场景与尺寸组合各有 8 种方法、4 个调参学习率和 3 个确认种子，共 384 条调参记录、288 条确认记录。
- 真实任务先用独立种子 901。每个任务下同一方法的 3 个学习率在同一卡测试。所有卡完成后，每任务每方法确定一个 LR，三个确认种子共用。PINN 每个 LR 20 秒，NanoGPT 每个 LR 30 秒。
- 每条真实试验先在临时实例跑 4 步预热，再重建模型、优化器和采样流。计时包含取批、前后向、参数更新及逐步 CUDA 同步。初始化和验证另计。相同种子的训练样本流有共同前缀，各方法实际处理的步数和 token 数可以不同。
- 每个确认种子内，八种方法共享一张卡。方法顺序按种子轮换，三次位置编号之和相差至多 1。PINN 每次 120 秒，NanoGPT 每次 180 秒，后者前后域各 90 秒。最多产生一个完整更新的计时越界。对调参和确认均核验总时长，GPT 另核验两段时长，各自偏差上限 1%。
- 理论训练预算为 210 + max(8 × 120, 8 × 180) = 1650 秒，约 27.5 分钟，单卡为 140 分钟。此估算不含高维、取数准备、进程启动、预热、验证等。PINN 组会提前约 8 分钟结束，避免中途换卡。请预留全部六卡至任务完成。
- 约每 30 秒记录温度、频率、功耗、利用率、显存和计算进程数。采样无法排除短时抢占和热降频。请使用独占、散热稳定的节点。真实任务中采到所选卡存在多个计算进程，会产生 `contention.csv` 并暂停扩卡判定。

## 5. 查看结果与恢复

终端的 `RUN` 行给出当前目录。主进程每隔约 30 秒显示活跃槽位。用下面命令查看后台输出和最近的结果包。

```bash
ls -td results/six-*/ | head
ls -lt results/six-*.tar.gz | head
```

将下方路径替换成终端实际打印的目录。

```bash
run=results/six-YYYYMMDD-HHMMSS-all
ls "$run/logs"
tail -n 20 "$run/logs/confirm-3.log"
cat "$run"/{pinn,nanogpt}/screen.csv
```

中断后，确认之前的进程已退出，修复数据或环境问题，在相同代码版本、同一分卡顺序和原始数据下执行

```bash
bash run_6x3090.sh --resume "$run"
```

恢复以阶段内的整张卡为单位。已成功退出的卡保留结果，未完成的卡从本阶段第一项重跑，部分日志不参与合并。任一卡报错时其他卡完成当前阶段后停止，具体原因看对应的 `logs/`。数据下载失败时首先看 `logs/data.log`。如已有完整结果，只会重新打包。需要更改数据或分卡时启动新实验。

每项真实任务应有 24 条调参和 24 条确认记录。看 `pinn/pinn_results.csv` 的相对 L2 和 `nanogpt/nanogpt_results.csv` 的两域等权验证损失。每行含卡号、UUID、方法位置、LR、实际时间和峰值显存。各任务 `screen.csv` 中，同一主线在三个种子逐一胜过对应种子的最强基线才记 `GO`，否则为 `NO_GO`。短测、计时异常、确认指标非有限或检测到争用时记 `HOLD`。缺项、重复、LR 或卡号错配会报错并阻止相关结果签发。

请保留正式实验结束时 `RESULT` 后面的 `.tar.gz` 文件。它包含配置、汇总 CSV、日志与 GPU 记录，不含语料或模型权重。
