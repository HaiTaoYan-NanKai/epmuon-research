# EPMuon Research

Research code and reproducible experiments for the EPMuon project.

## Phase 2

- [Round 17 正式结果与复算](experiments/round17/README.md) · [研究报告](experiments/round17/muon_mechanics_research_prompt_and_round17.md) · [48 条实验记录](experiments/round17/tables/trials_48.csv)。PINN 等时间下全网 Mori 相对普通 Muon 的误差几何平均降低 27.13%，6/6 胜。保留机制检验，暂不扩卡。

- [第二十一步 · MoriZwanzigMuon 的 PINN 四组分层对照与六卡运行](phase2_gpu/STEP21.md) · 6 个新种子，每组分别训练 3000 步和 120 秒。进入 `phase2_gpu/` 后用 `bash run_step21.sh --plan` 查看方案。
- [Round 16 正式结果与裁决](experiments/round16/README.md) · [研究报告](experiments/round16/muon_mechanics_research_prompt_and_round16.md) · [768 条实验记录](experiments/round16/round16_phase2_trials_768.csv)。两条主线均未达到扩卡条件。
- [Round 16 训练代码与原实验入口](phase2_gpu/README.md) · [FineWeb-Edu 数据说明](phase2_gpu/DATA.md)。
