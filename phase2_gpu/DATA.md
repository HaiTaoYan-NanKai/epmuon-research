# NanoGPT 双域数据与离线验收

本页记录六卡筛选所用的 FineWeb-Edu 切片。公开仓库保存生成代码、样本定义和校验值。实验室在受控共享目录中保留原始传输包和运行记录，分发时直接复制同一份包。不要把语料、访问凭据或临时下载链接提交到 Git 仓库。

## 已有实验室离线包

从 `phase2_gpu/` 执行。数据若已解压，直接运行最后一行。使用旧版项目 ZIP 时，只需把 [verify_nanogpt_data.py](verify_nanogpt_data.py) 放在 `bench_nanogpt_gpu.py` 旁。

```bash
# 仅首次执行，目标目录已存在时跳过解压
test -e data || python -m zipfile -e ~/epmuon-fineweb-edu.zip .
python -s verify_nanogpt_data.py --archive ~/epmuon-fineweb-edu.zip --device cuda:0
```

- 文件名为 `epmuon-fineweb-edu.zip`，大小为 22,825,532 字节。原包 SHA-256 为 `afce61acc33639a7bb49ab9d0c75a7618d42a7322065141fe087a51d1b14d424`。
- `--archive` 核对原包和解压后的全部六个文件。重新打包的 ZIP 可能有不同的时间戳，用下方独立重建方式验证内容。
- 脚本还会核对 `fineweb.json` 的字段、四个二进制文件的长度和各自的 SHA-256，逐个检查全部 token 编号。四项参考值保存在脚本的 `FILES` 中。
- 脚本直接调用 [训练程序](bench_nanogpt_gpu.py) 的 `load_tokens`、`val_slice`、`windows`。它从每个训练、调参、确认切片取首尾各一个 257 token 窗口，与单独解码的无符号值比对，再用 26,513,664 参数的 NanoGPT 前向计算，检查损失有限。整个过程只读、离线，无参数更新。
- 尾行应为 `NANOGPT DATA: PASS`。CUDA 模式使用 BF16 自动混合精度。无 GPU 的机器可用 `--device cpu` 做 FP32 预检。通过只表示数据与读取路径可用，不计为任何优化器的成绩。

## 数据来源与切分

源数据为 Anton Lozhkov、Loubna Ben Allal、Leandro von Werra、Thomas Wolf 发布的 [FineWeb-Edu](https://doi.org/10.57967/hf/2497)（Hugging Face，2024）。参见[数据集卡](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)、[ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) 与 [Common Crawl 使用条款](https://commoncrawl.org/terms-of-use)。

本次从 [固定版本](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT) 的 `sample/10BT/000_00000.parquet` 开头顺序读取，直到两组都达到配额。使用[生成脚本](https://github.com/HaiTaoYan-NanKai/epmuon-research/blob/dc0b15cd18066b188c2db3bd3ffd58fd3aefe93f/phase2_gpu/prepare_data.py) 的默认参数。脚本跳过空文本，用文档 ID 和去除首尾空白后的文本去除完全重复项。每个切分边界以文档结束符 50256 收尾，边界文档多出的部分丢弃。此步骤没有检测语义近重复。

| 分组 | 教育评分 | 训练文件 | 验证文件 | 每组训练 / 调参 / 确认 token |
|---|---|---|---|---|
| A | `int_score = 3` | `train.bin` | `val.bin` | 8,000,000 / 65,536 / 196,608 |
| B | `int_score ≥ 4` | `train_b.bin` | `val_b.bin` | 8,000,000 / 65,536 / 196,608 |

GPT-2 编码，按小端无符号 16 位存储。每域验证文件的前 1/4 仅供调参，后 3/4 仅供确认。表中为可用容量，每次评估由程序按固定规则抽取窗口。训练时间过半从 A 切换到 B。两组来自同一语料的不同评分层，实验检验这种分布变化下的表现，不能直接推断跨语言或跨专业迁移。

## 从上游独立重建

在可联网的环境中，从 `phase2_gpu/` 执行。目标目录应尚不存在。原包生成时使用 Python 3.12、tiktoken 0.14.0、pyarrow 25.0.1、huggingface_hub 2.9.0、requests 2.34.2 和 socksio 1.0.0。

```bash
python -m pip install -r requirements-data.txt
python prepare_data.py --out data-rebuilt
```

把生成的目录传到有 PyTorch 的机器上，以下命令假定目录位于 `phase2_gpu/data-rebuilt/`。也可用 `--data-dir` 指向其实际位置。

```bash
python -s verify_nanogpt_data.py --data-dir data-rebuilt --device cpu
```

独立重建生成四个二进制文件和 `fineweb.json`。原包附有额外的 `SOURCE.txt`，仅在指定 `--archive` 时核验。独立重建请保留默认上游入口，使用 `--parquet` 会将本地路径写入来源字段，无法通过本参考切片的来源核验。不同样本应另行标注。

## 实验记录

保留代码版本、原包 SHA-256、验收输出和六卡实验结果包。用 GitHub ZIP 部署时，程序可能将版本记为 `unversioned`，请同时记录下载的提交号。实验室最初部署的训练代码版本为 `dc0b15cd18066b188c2db3bd3ffd58fd3aefe93f`。数据校验脚本独立运行，不改变训练预算或计时。
