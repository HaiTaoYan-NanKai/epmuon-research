# Round 17 · PINN 四组因子实验

**[阅读完整研究报告](muon_mechanics_research_prompt_and_round17.md)** · [查看冻结方案](https://github.com/HaiTaoYan-NanKai/epmuon-research/blob/bd7976ca705cab264108f2a9eb5522008b5c87e6/phase2_gpu/STEP21.md) · [下载脱敏结果包](step21-20270102-222634-formal.tar.gz)

2027 年 1 月 2 日的正式批次共 6 个配对种子、4 种权重分配、2 个预算，全部通过验收。组号第一位表示六个隐藏矩阵，第二位表示首尾两个矩阵，1 为 Mori，0 为普通 Muon。CSV 的 arm 列请作为文本读取。

| 相对 L2 误差的配对几何比 | 3000 步 | 120 秒 |
|---|---:|---:|
| 仅隐藏层 / 普通 Muon | 0.9812，3/6 胜 | 0.7210，5/6 胜 |
| 仅首尾层 / 普通 Muon | 1.4264，0/6 胜 | 1.2191，0/6 胜 |
| 全网 Mori / 普通 Muon | 0.7813，4/6 胜 | 0.7287，6/6 胜 |

保留隐藏层机制实验，暂不扩卡。隐藏层的平均效应需要结合首尾层条件解释。下一步建议比较动态主子空间、随机子空间、固定动量和投影匹配的自适应标量动量。

## 本地独立复算

在克隆或解压的仓库根目录，用 Python 3.10+ 运行以下命令。只需标准库，不读网络、不占 GPU，也不会执行压缩包内的代码。

```bash
cd experiments/round17
python recompute.py
python figures.py
```

第一个命令从六个 slot 文件重建下表，逐项对照原始日志及汇总。根据需要可用 `--archive 文件路径 --out 新目录` 指定原包和输出位置。第二个命令从本目录的 `tables/` 生成两张 SVG 图，供报告引用。重复运行会更新对应的派生文件。不同 Python 版本的浮点尾数可能略有差别。

| 数据表 | 含义 |
|---|---|
| [trials_48.csv](tables/trials_48.csv) | 48 条试验及独立重构的相对 L2、峰均比、采样数、更新速度、刷新相位和组间峰值分离比 |
| [arms_8.csv](tables/arms_8.csv) | 双轨四组的原尺度描述统计 |
| [effects_12.csv](tables/effects_12.csv) | 每个种子每条轨道的八项对数差 |
| [contrasts_16.csv](tables/contrasts_16.csv) | 几何比、百分比、负号数、未经多重校正的 t 参考区间、逐一留出范围、前四种子敏感性及模态对数贡献 |
| [time_vs_steps.csv](tables/time_vs_steps.csv) | 同一种子等时对数差减固定步数对数差，取指数得到两轨比值之比 |
| [diagnostics.csv](tables/diagnostics.csv) | 各指标在两轨的八个配对对比，比值小于 1 表示数值降低。步数、耗时等指标需分别解释 |

## 公开归档范围

批次 `step21-20270102-222634-formal` 的压缩包共 28 个文件。含六个逐卡 CSV、六份训练日志、设备监测、配置、完成标志、合并与汇总表、九个训练源码文件。保留了所有数值、时间、试验顺序与组别。发布前清除归档属主等元数据，六个设备 UUID 分别映射为 `GPU-slot0` 至 `GPU-slot5`。逆映射验证过 28 个文件的内容与原包一致。公开包供复核，不能用于断点恢复。原始私有包请继续保留。

本轮独立复算以记录为起点。没有重新训练，也没有保存可用于从头评价的模型权重或预测场。源码快照与部署提交 [bd7976c](https://github.com/HaiTaoYan-NanKai/epmuon-research/tree/bd7976ca705cab264108f2a9eb5522008b5c87e6/phase2_gpu) 一致。上一批见 [Round 16](../round16/README.md)。
