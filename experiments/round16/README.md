# Round 16 正式结果 · 2027-01-01

6 张 RTX 3090，PyTorch 2.7.0+cu128。批次 `six-20270101-202407-all`，正式运行，未混入短测。原部署使用 [dc0b15c 版本](https://github.com/HaiTaoYan-NanKai/epmuon-research/tree/dc0b15cd18066b188c2db3bd3ffd58fd3aefe93f/phase2_gpu) 的源码 ZIP。日志标为 `unversioned`，仅凭结果包不能反向确认版本。

## 裁决

| 主指标，越低越好 | 最强基线均值 | CosseratMuon | MoriZwanzigMuon |
|---|---|---|---|
| PINN 相对 L2，120 秒 | AdamW 0.020826 | 0.057380，0/3 | 0.031093，0/3 |
| NanoGPT 双域验证交叉熵，180 秒 | dual+_NS5 5.070360 | 5.583827，0/3 | 5.174836，0/3 |

两条主线在两个任务上均为 **NO_GO**。每个种子分别与六条基线的最小值比较，三次全胜才进入扩卡讨论。96 条真实网络记录全部满足原计时限制。高维合成包含 384 次调参和 288 次确认。两条主线分别在 36 个固定步数配对中获得 0 次第一名。

保留的研究问题是 PINN 中 Mori 相对普通 Muon 的三次改善来自哪些层。0.008 学习率下，三个配对的相对 L2 降幅均值为 36.53%，但仅有 1 个种子的目标高频系数更准。此观察属于事后诊断，不能代替扩卡判据。暂停当前 Cosserat 的规模实验。

## 文件与复核

- [完整实验包](six-20270101-202407-all.tar.gz) 含实验配置、调参和确认 CSV、运行日志、逐卡监测及裁决表。已将个人主目录替换为 `/home/USER`，将物理卡 UUID 一致映射为 `GPU-slot0` 至 `GPU-slot5`，移除压缩包属主信息。所有数值、时序、日志记录与卡间配对保持不变。原包请保留在实验室。公开包用于复核，不用于断点续跑。
- [Round 16 报告](muon_mechanics_research_prompt_and_round16.md) 包括逐种子结果、误差分解、切换对照和下一轮设计。
- [全部 768 条记录](round16_phase2_trials_768.csv) 可按 benchmark、phase、seed、method 筛选。gain 列为正代表改善。
- 直接查看 [PINN 裁决](pinn_screen.csv)、[NanoGPT 裁决](nanogpt_screen.csv)、[PINN 选率](pinn_selected_lrs.json) 和 [NanoGPT 选率](nanogpt_selected_lrs.json)。
- [生成实验的说明](../../phase2_gpu/SIX_GPU.md) 与 [数据准备](../../phase2_gpu/DATA.md)。未提交训练语料或模型权重。
