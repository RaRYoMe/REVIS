# REVIS 公开发布前代码审查报告

- 审查范围：仓库 `c:\Users\MSI-PC\Desktop\REVIS\REVIS`
- 权威依据：`REVIS.pdf`（方法、实验设置、模块定义）
- 代码用途：核实实现；旧名称与旧配置不得自动视为最终方法
- `README.md`：历史草稿，未作为设计依据
- 本报告只做审查，**未修改、删除或移动**除本文件外的任何内容
- 未确认被当前训练/推理/评估引用的代码，**不标记为废弃**

---

## A. 当前项目结构

根目录**没有** `.git`、`.gitignore`、根级 `LICENSE`。存在嵌套仓库 `third_party/vmt/.git`。

```
REVIS/
├── REVIS.pdf                          # 论文（权威）
├── README.md                          # 历史草稿，不可作为方法依据
├── requirements.txt
├── train_net_video.py                 # 训练/评估入口
├── configs/                           # Detectron2 yaml
│   ├── ytvis19|ytvis21|ovis|VIPSeg|VSPW/
│   │   ├── Base_*.yaml
│   │   └── revis/vit-large/
│   │       ├── revis_online_ViTL_dinov2.yaml
│   │       ├── revis_online_ViTL_dinov2_adaptive_pareto.yaml
│   │       ├── revis_online_ViTL_dinov3.yaml
│   │       └── revis_online_ViTL_dinov2_hierarchical.yaml  # 仅 ytvis21
├── datasets/                          # 数据说明与转换脚本
│   ├── README.md
│   └── utils/
├── model_zoo/                         # 权重表/评测说明（内容仍是 PMT 数字）
├── revis/                             # 主代码包
│   ├── config.py
│   ├── revis.py                       # meta-arch: revis / revis_segmenter / revis_online
│   ├── criterion_revis.py
│   ├── data_video/                    # mapper、loader、YTVIS/VPS/VSS 评测
│   ├── modeling/
│   │   ├── hierarchical_reflection.py # 论文专家 + 风险决策（文件名仍是 hierarchical）
│   │   ├── adaptive_pareto.py         # 时序预测 / suspicion / 旧 Pareto 决策
│   │   ├── query_state_reflector.py   # 观察、occupancy、旧 QSR/ALPD
│   │   ├── proposed_query_strategy.py # 仅 QUERY_STRATEGY 别名
│   │   ├── decoders/video_decoder_online.py
│   │   ├── backbone/{revis,vit,scale_block,dinov3_layers}.py
│   │   └── test_*.py
│   └── utils/
├── tools/                             # preflight、profiling、summarize
├── scripts/local_env.sh               # 本机服务器路径
├── utils/                             # YT-22 / VIPSeg / VSPW / HQ-VIS 外部评测
├── visualization/                     # demo + 本地可视化输出
└── third_party/vmt/                   # HQ-VIS cocoapi + 编译产物 + 嵌套 git
```

### 角色识别

| 角色 | 路径 | 依据 |
|------|------|------|
| 核心模型 | `revis/modeling/backbone/revis.py`，`revis/modeling/decoders/video_decoder_online.py`，`revis/modeling/hierarchical_reflection.py`，`revis/revis.py` 中 `revis_online` | 论文流水线：PMT decoder + track 后一次 revision |
| 时序/证据 | `revis/modeling/adaptive_pareto.py` 中 `predict_query_reference`、`observation_evidence`、`update_suspect_state` | 对应论文式 (1)–(4) |
| 训练入口 | `train_net_video.py` | Detectron2 `Trainer` |
| 推理入口 | 同上 `--eval-only`；`visualization/video_demo.py` | |
| 损失 | `revis/criterion_revis.py` | Hungarian + hier gain/joint/risk |
| 数据配置 | `revis/data_video/datasets/builtin.py`，`datasets/README.md` | YT-19/21/22、OVIS、VIPSeg、VSPW、HQ-VIS |
| 实验 yaml | `configs/*/revis/vit-large/*.yaml` | 论文方法开关仅在 hierarchical yaml |
| 评估 | `revis/data_video/{ytvis,vps,vss}_eval.py`，`utils/eval_*.py`，`utils/yt2022_evaluate.py` | |
| 工具 | `tools/preflight_official_finetune.py`，`tools/summarize_ytvis_per_video.py`，`tools/profiling/` | |
| 单元测试 | `revis/modeling/test_*.py` | 仍大量覆盖 Pareto 路径 |

仓库内**未发现** `.pth/.ckpt` 权重文件。`visualization/outputs/` 约 5.5MB 演示图；`third_party` 约 6MB（含 `.so/.o`）。

---

## B. 命名不统一问题

以下均为**命名/注释层**问题，不等于算法错误。

1. **项目名 vs 版权头**  
   论文为 REVIS / Soochow University。`train_net_video.py`、`revis/modeling/backbone/revis.py` 仍写 “© 2025 Mobile Perception Systems Lab at TU/e”。`revis/config.py`、`revis/revis.py` 仍带 Nvidia Source Code License-NC（MinVIS）。公开发布前必须统一版权与许可证。

2. **`QUERY_STRATEGY` 三名合一**  
   `revis/modeling/proposed_query_strategy.py` 把 `adaptive_pareto`、`pmt` 映射为 `revis`。文件名仍是 `proposed_query_strategy`。依据：该文件第 10–18 行。

3. **官方方法模块仍叫 Hierarchical Reflection**  
   论文模块名是 Temporal/Visual Expert、Joint Gain、Action Risk。代码节点 `MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION`（`revis/config.py` 第 285 行起）、类 `HierarchicalMultiExpertFramework`、文件 `hierarchical_reflection.py`。`hierarchical_reflection.py` 第 8–10 行写明“文件名保留是为了 checkpoint”。**仍被当前 REVIS 路径引用，不得当废弃删除。**

4. **动作名混用**  
   论文 `{NONE, T, V, TV}`。代码 `TEMP/VIS/BOTH`（`hierarchical_reflection.py`）、Pareto 路径 `{NONE, VIS, HIST, BOTH}`（`adaptive_pareto.py` 文件头）。推理直方图循环仍含 `'OBJECT'`（见 F 节）。

5. **Stage A/B/C 注释**  
   `revis/config.py` 第 178–184、`revis/modeling/backbone/revis.py` 第 531–536 行仍用 Stage B/C。论文无此分期。

6. **配置键双轨**  
   - `NUM_OBJECT_QUERIES`：实际 query 数（`backbone/revis.py` 第 495 行）  
   - `NUM_Q`：仅在 `config.py` 第 135 行赋 200，**无读取点**  
   - 默认 `NUM_OBJECT_QUERIES=100`（`config.py` 第 57 行），ViT-L yaml 覆盖为 200。论文 N=200。

7. **QSR / Pareto / ALPD 词汇残留在官方路径函数名**  
   decoder 主函数仍叫 `_run_adaptive_pareto_frame`、`_segmenter_adaptive_pareto`（`video_decoder_online.py` 第 724、1078 行），状态 `_pareto_s_prior`。在 `HIERARCHICAL_REFLECTION.ENABLED=True` 时该函数跑的是论文 REVIS 决策，不是 Pareto 选 λ。

8. **文档与论文数字不一致**  
   `model_zoo/dinov2.md` 把 YT-21 标成 AP 63.8 / FPS 124（PMT），论文 REVIS 为 65.6 / 37。链接指向 `tue-mps/PMT_Video`。`README.md` 不得当依据，但公开发布时会误导。

9. **数据集目录名**  
   `datasets/README.md` 同时写 `ytvis_2019/` 与本机 `YT-19/`、`YT-21/`、`/VIS/datasets`。`builtin.py` 注册的是 `YT-21/` 等。

10. **类名大小写**  
    meta-arch 注册名 `revis` / `revis_online`（小写），backbone `REVIS`。

---

## C. 历史遗留代码清单

判定标准：仓库中存在旧名称或旧实验开关，并标明**当前是否仍被官方 REVIS 路径引用**。未引用 ≠ 已确认可删，需你确认后再动。

### C1. 名称出现但当前官方 REVIS 仍依赖（保留）

| 项 | 路径 | 引用情况 | 判断 |
|----|------|----------|------|
| Pareto 时序/证据函数 | `revis/modeling/adaptive_pareto.py`：`predict_query_reference`、`compute_entry_velocity`、`observation_evidence`、`update_suspect_state`、`build_reflect_evidence` | `_run_adaptive_pareto_frame` 无条件调用 | **论文式 (1)–(6) 的实现位置，必须保留** |
| `QueryStateReflector` | `revis/modeling/query_state_reflector.py` | decoder 用其做 Q_pred 观察、occupancy、`k*γ` | **观察模块仍需要** |
| `HIERARCHICAL_*` 命名 | `hierarchical_reflection.py`，config 节点 | `hierarchical.yaml` 打开后实例化 `HierarchicalMultiExpertFramework` | **论文专家/风险头在此文件** |
| `QUERY_STRATEGY=adaptive_pareto` 别名 | `proposed_query_strategy.py` | 旧 yaml 仍可启动 | 别名层；策略本体已强制 `revis` |

### C2. 当前默认关闭，但 `HIERARCHICAL_REFLECTION.ENABLED=False` 时仍会执行（不能当死代码）

多数数据集 yaml 只有 `*_adaptive_pareto.yaml`，**未**打开 hierarchical。此时 decoder 走 `decide_correction_action` / `apply_decided_correction`（`video_decoder_online.py` 第 897–933 行），动作空间是 `{NONE, VIS, HIST, BOTH}` + λ 候选 `[0,0.25,0.5,1.0]`。这是论文之前的 Adaptive-Pareto 路径，**不是**论文最终四动作风险约束。

相关文件：

- `revis/modeling/adaptive_pareto.py` 全文决策/value head
- `revis/modeling/query_state_reflector.py` 中 `AdaptiveLearnableParetoDecision`、`pareto_nondominated`、`DECISION_SELECT`
- `configs/*/revis/vit-large/revis_online_ViTL_dinov2_adaptive_pareto.yaml`
- `revis/modeling/test_adaptive_pareto.py`（体量很大，覆盖该路径）
- `tools/preflight_official_finetune.py` 仍描述 “official adaptive_pareto finetune”

**RPDS**：全仓库 `.py/.yaml/.md` **无匹配**。没有 RPDS 实现可删或可留。

**Reflective Pareto / ALPD**：`query_state_reflector.py` 中 `AdaptiveLearnableParetoDecision`；`DECISION_SELECT.MODE=adaptive_learnable`。官方 hierarchical yaml 将 `DECISION_SELECT.ENABLED=False`，decoder 构造 reflector 时还把 `decision_enabled` 强制 False（`video_decoder_online.py` 第 205–216 行）。ALPD **不在论文最终推理路径上**，但仍随 `QueryStateReflector` 类定义存在，且旧 checkpoint 加载逻辑依赖它。

### C3. 配置存在、当前主路径未读取（空壳兼容）

`revis/config.py` 第 360–378 行写明 “Empty nodes so dumped yamls from retired experiments still merge”：

- `MODEL.BACKBONE.{GRASSMANN_CUSUM,FRGR,TCGR,CLIP_REFLECT,OVVIS}`
- `SUSPICION.SUBSPACE_GATE`
- `QUERY_CORRECTION`（QueryStateCorrector / 一阶外推 + Pareto λ∈{0..0.6}）
- `SELECTIVE_CORRECTION.MODE` ∈ `{baseline, risk_only, selective_correction}`（论文无此三分法）
- `drop_retired_config_keys` / `filter_retired_opts`

这些是**加载兼容层**，不是运行时模块。未见独立 `.py` 实现 Grassmann/FRGR。

### C4. 专家框架内的额外头（论文未写，但仍随 ENABLED=True 实例化）

`ReflectionExpert` 含 `problem_head` / `severity_head` / `cause_head` / 专家级 `risk_head`（`hierarchical_reflection.py` 第 279–326 行）。论文专家只产出 `(Δ, Ĝ)`。

`MetaDecisionExpert`：论文决策是风险约束 argmax，不是 meta MLP。但 `hierarchical.yaml` 设 `META_DECISION: True`，forward 仍计算 meta logits；**真正写入 query 的动作被 decoder 覆盖为** `assign_risk_constrained_gain_action`（execute=False 后外部写入，`video_decoder_online.py` 第 805–836 行）。`loss_hier_decision` / `loss_hier_strength` 在 `revis/revis.py` `_add_value_loss_weight` 中仍注册。属于**训练侧额外模块**，不是未引用死代码。

### C5. 其它历史字符串

- `query_state_reflector.py` 第 2868 行注释 “ECBF v1”
- `config.py` 第 211–212 行 “job 242184”
- `visualization/outputs/1f6696cdd9_suspect_ecbf_c_65.31/` 目录名含 `ecbf`
- `N_PROBLEM = 5` 注释 “unused slot is historical OBJECT”（`hierarchical_reflection.py` 第 32 行）

---

## D. 需要清理的消融实验清单

此处 “清理” = 公开发布时建议归档或改名为 ablation；**本轮未改文件**。仅当确认不再复现论文 Table VI–VIII 时再删。

| 项 | 路径/开关 | 与论文关系 | 建议 |
|----|-----------|------------|------|
| Pareto λ 消融 | `ADAPTIVE_PARETO.CANDIDATES`，`DECISION_SCORE_MODE=efficiency/net_utility` | 论文无 λ 目录 | 非最终方法；若不再复现旧实验可归档 yaml |
| VIS/HIST 可靠性消融 | `VIS_RELIABILITY_ENABLED`，`HIST_RESIDUAL_COMPENSATION` | 论文无 | 默认 False |
| 训练 warmup 强制动作 | `VIS_WARMUP_*`，`ACTION_WARMUP_*` | 论文无 | 默认 False |
| 专家串行/Pareto-on-experts | `PARETO_ON_EXPERTS`，`SERIAL_EXPERTS` | 论文是四动作一次选择 | 默认 False；decoder 已把 `hier_pareto_on_experts` 写死 False |
| variant 消融 | `VARIANT`: `single_temporal` / `single_visual` / `three_no_meta` | 对应 Table VI Temp-only / Vis-only | **论文消融需要这些开关，建议保留但移出默认 yaml** |
| independent/exclusive seg sup | `INDEPENDENT_SEG_SUP`，`EXCLUSIVE_SEG_SUP`，阈值 0.07/0.045 | 论文未写 | 默认 False |
| 分阶段只训子模块 | `EXPERT_ONLY_TRAIN`，`GAIN_ONLY_TRAIN`，`JOINT_GAIN_ONLY_TRAIN`，`ACTION_RISK_ONLY_TRAIN`，`TRAIN_ONLY` | 论文只说 two-stage，未定义这些开关 | 可能是真实训练配方，**未确认前不删** |
| `INFER_FORCE_EXPERT` | `config.py` 默认 `"risk_constrained_gain"` | 解析进 kwargs 后 **decoder 未再读取** | 死配置；与真实推理无关 |
| `GAIN_MARGIN=0.002` | config + `hier_gain_margin` | 赋了值，**未进入** `assign_risk_constrained_gain_action` | 死配置 |
| DINOv3 yaml | `configs/*/revis_online_ViTL_dinov3.yaml` | 论文 backbone 为 DINOv2 ViT-L | 论文实验外扩展 |
| 方向诊断 | `DIRECTION_DIAGNOSTICS` 等 | 论文无 | 默认 False |
| Base_R50 / MaskFormer 遗留 | `configs/*/Base_R50.yaml`，`NUM_OBJECT_QUERIES: 100` | 非论文设定 | PMT/Detectron2 继承，评估依赖 `_BASE_` 链，不能整目录删 |

**没有**独立的 “Table VI 脚本”。消融靠改 yaml 开关 + 同一 `train_net_video.py`。

---

## E. 论文与代码实现一致性检查

对照 `REVIS.pdf` §III–IV。实现以 `HIERARCHICAL_REFLECTION.ENABLED=True` 的路径为准（目前仅 `configs/ytvis21/revis/vit-large/revis_online_ViTL_dinov2_hierarchical.yaml`）。

### E1. 论文模块 → 代码

| 论文 | 代码 | 结论 |
|------|------|------|
| 保留 native query entry / memory | `query_updater` + `q.weight`（`video_decoder_online.py` 第 549–550、573–576 行）；track 用 `q_entry` 不是 `q_pred` | 一致 |
| Q_pred 仅作参考，式 (1)，β=0.2 | `predict_query_reference`，`DEFAULT_TREND_BETA=0.2` | 一致 |
| 历史 detach | velocity / trend increment 均 `.detach()` | 一致 |
| 无历史则 Q_pred=Q_entry，首帧不校正 | `history_ok`；`apply_correction` 为 False 时不写 residual | 一致 |
| Q_obs：Q_pred 与 vis 做 MHA，式 (2) | `_observe_predicted_query` → reflector observe | 一致（实现细节在 QSR） |
| s_obs 相对范数 clip，式 (3) | `observation_evidence` / `compute_query_discrepancy` | 一致 |
| S_t=ρ S_{t-1}+(1-ρ)s_obs，ρ=0.5，式 (4) | `update_suspect_state`，`SUSPECT_RHO: 0.5` | 一致 |
| u_t=LN(Y-Q_pred)，δ_vis=kγu，k=0.1，式 (5)(6) | `build_reflect_evidence`；`K_VALUE: 0.1` | 一致 |
| δ_hist=Q_entry_t − Q_entry_{t-1} | `committed_history_delta` | 一致 |
| 专家 (Δ_T, Ĝ_T, Δ_V, Ĝ_V) | `ReflectionExpert` temporal/visual | **主体一致，额外 problem/cause 头论文未写** |
| 联合增益 f_joint(s_obs,S_t,Ĝ_T,Ĝ_V)，gain detach | `JointGainHead` | 一致 |
| r̂_a=σ(f_risk(z, onehot(a)))，a∈{T,V,TV} | `ActionRiskHead` | 一致 |
| o_t=1−P(no-object)，τ_occ=0.5 | `occupancy_from_logits`；`occ >= 0.5` | 一致 |
| τ_risk=0.15；可行集；argmax G；NONE 增益 0 | `assign_risk_constrained_gain_action`；yaml `RISK_THRESHOLD: 0.15` | 一致 |
| Δ 应用一次：BOTH=Δ_T+Δ_V，式 (14)(15) | `apply_tv_both_correction` | 一致（注意：meta `execute=True` 分支**不会**把 BOTH 加成和，但官方 decoder 不用该分支） |
| 其余 decoder 层 Segment[L,6)，TRACK=3，NUM_BLOCKS=6 | `TRACK_LAYERS: 3` | 一致 |
| Q_entry_{t+1}=updater(Q_seg)+q.weight，式 (17) | `_commit_query_memory(x_seg)` | 一致 |
| D=1024，N=200，冻结 ViT，DINOv2 | yaml `HIDDEN_DIM: 1024`，`NUM_OBJECT_QUERIES: 200`，`FROZEN_ENCODER: True` | 配置层一致 |
| AdamW + poly 0.9 | `train_net_video.py` AdamW + `WarmupPolySchedule` | 一致 |
| LLRD=0.8 | 仅 `cfg.SOLVER.LLRD=0.8`，**optimizer 未使用** | **不一致** |
| two-stage training | 代码有 `TRAIN_ONLY` / `TRAIN_DECODER` / 多个 `*_ONLY_TRAIN`，无与论文对应的唯一官方两阶段 yaml | **实验配方未钉死** |
| 七个基准均用同一决策层 | 仅 YT-21 有 hierarchical yaml；OVIS/VIPSeg/VSPW/YT-19 停在 adaptive_pareto yaml；**无 YT-22 / HQ-VIS 的 REVIS yaml** | **发布缺口** |

### E2. 调用顺序（论文 vs decoder）

论文：Track → 证据 → 专家 → 联合增益/风险 → 占用+风险约束选择 → 写一次 → Segment → Memory。

代码 `_run_adaptive_pareto_frame`：Q_pred（不进 decoder）→ cat(Q_entry, vis) 跑 track layers → 观察 Q_pred → 更新 S_t → 专家（execute=False）→ `assign_risk_constrained_gain_action` → `apply_tv_both_correction` → 后续 block → `_commit_query_memory`。

与论文顺序一致。

### E3. 明确不一致或超规格

1. **默认 yaml 不是论文方法。** 未设 `HIERARCHICAL_REFLECTION.ENABLED` 时跑 Pareto/value，动作是 VIS/HIST 而非 TEMP/VIS。  
2. **Meta 头仍训练、推理不用其 argmax。**  
3. **专家内部 diagnosis 头论文未定义。**  
4. **`SOLVER.LLRD` 未接入 `build_optimizer`。** 论文 IV.A。  
5. **`NUM_OBJECT_QUERIES` 默认 100** 与论文 200；靠 yaml 覆盖。  
6. **论文 two-stage + 单卡 4090**；`preflight_official_finetune.py` 仍按 Pareto reflector/decoder 两阶段，且要求 `ENABLE_VALUE_LOSS=True`（hierarchical 路径用的是 `loss_hier_*` 而非 `loss_value`）。  
7. **`model_zoo` 数字是 PMT 不是 REVIS。**  
8. **推理直方图**把 `pick==3` 计成 `OBJECT`（BOTH 的枚举值是 3），BOTH 被错位（见 F）。  
9. **占用统计**决策用 `>= 0.5`，直方图用 `occ > 0.5`（`video_decoder_online.py` 第 880 行）。边界 query 会计数偏差。  
10. **论文未写 `STRENGTH_LOSS`、候选专家再前向 `CANDIDATE_EVAL_*`。** yaml 打开了 `CANDIDATE_EVAL_ENABLED: True`，训练会额外跑专家修正后的分割头（计算图更重）。这是实现超规格，不是缺失。

---

## F. 潜在运行风险

1. **无 Git 根仓库。** 无法按标准开源流程打 tag/PR；`third_party/vmt/.git` 会把嵌套历史带进拷贝。  
2. **无 `.gitignore`。** `__pycache__`、可视化输出、Linux `.so` 容易被误传。  
3. **硬编码服务器路径**  
   - `scripts/local_env.sh`：`/VIS/code/.conda/envs/videomt`，`DETECTRON2_DATASETS=/VIS/datasets`，`HF_HOME=/VIS/pmt-master/video/.hf_home`  
   - `configs/ovis/.../revis_online_ViTL_dinov2_adaptive_pareto.yaml`：`WEIGHTS: /VIS/pmt-master/video/checkpoints/yt-21_dinov2_65.2.pth`  
   - `configs/ytvis19/..._adaptive_pareto.yaml`：`/VIS/pmt-master/video/outputs/yt19_original_official_finetune_decoder/model_0029999.pth`  
   - `datasets/README.md`：`/VIS/datasets`，旧路径 `/public/home/jqfan/users/yar/data`  
   - `utils/eval_hqvis_boundary.py` 默认 `--gt /VIS/datasets/HQ-VIS/ytvis_hq-val.json`  
   他人机器上直接训/评会找不到权重或数据。  
4. **论文方法 yaml 覆盖不全。** 用 OVIS/VIPSeg yaml 复现 Table II/III 会跑错决策器。  
5. **权重键。** hierarchical 模块与旧 PMT/Pareto checkpoint 字段不同；`query_state_reflector.py` 有大量非 strict 门控加载逻辑，加载“成功”不一定是论文模型。  
6. **许可证冲突。** MIT（TU/e 头）与 Nvidia NC（MinVIS 头）并存，公开发布有法律风险。  
7. **依赖。** `requirements.txt` 无 torch/detectron2；README 草稿要求 Python 3.13.2 + cu128，第三方 cocoapi 编译产物是 **linux cpython-3.12** `.so`，在当前 Windows 工作区不可用。  
8. **`wandb.Settings(start_method="fork")`**（`train_net_video.py` 第 303 行）在 Windows 上不合适。  
9. **`revis.py` 中 `revis` 与 `revis_online` 大量重复推理函数**；`get_cl_loss_ref` 定义后未见当前 `forward` 调用，存在维护分叉。  
10. **动作直方图 bug**（`video_decoder_online.py` 约 880–882 行）：  
    `for i, name in enumerate(('NONE', 'TEMP', 'VIS', 'OBJECT', 'BOTH'))` 且 `ACTION_BOTH=3`，会把 BOTH 记进 `OBJECT`，`BOTH` 计数对应 `pick==4`（不存在）。论文 Table VIII 若从该 hist 汇总会错。  
11. **`preflight_official_finetune.py` 与论文训练目标不一致**，按其 FLOW 检查会强制 value loss / Pareto 设定。  
12. **重复 YTVIS API**：`revis/data_video/datasets/ytvis_api/`、`utils/ytvis_api/`、`third_party/vmt/cocoapi_hq/`。评测脚本 `sys.path` 不同会导致用错实现。  
13. **`visualization/outputs/`** 含实验视频掩码，可能涉及数据集画面，不适合无授权上传。

---

## G. 建议保留的核心文件

公开复现论文方法至少需要：

- `REVIS.pdf`
- `train_net_video.py`
- `requirements.txt`（需后续改内容，本轮不动）
- `revis/config.py`，`revis/revis.py`，`revis/criterion_revis.py`，`revis/__init__.py`
- `revis/modeling/hierarchical_reflection.py`
- `revis/modeling/adaptive_pareto.py`（证据与时序；即使改名也要保留函数）
- `revis/modeling/query_state_reflector.py`（观察/occupancy；可后续裁剪但现在不能删）
- `revis/modeling/proposed_query_strategy.py`
- `revis/modeling/decoders/video_decoder_online.py`
- `revis/modeling/backbone/{revis,vit,scale_block,dinov3_layers}.py`
- `revis/modeling/{matcher,flash_attention,warmup_poly_schedule}.py`
- `revis/data_video/**`（数据集注册与官方 VIS/VPS/VSS evaluator）
- `revis/utils/{misc,memory}.py`
- `configs/ytvis21/revis/vit-large/revis_online_ViTL_dinov2_hierarchical.yaml` 及其 `_BASE_` 链：  
  `revis_online_ViTL_dinov2_adaptive_pareto.yaml` → `revis_online_ViTL_dinov2.yaml` → `Base_R50.yaml` → `Base-YouTubeVIS-VideoInstanceSegmentation.yaml`
- 其它数据集的 **base + dinov2 yaml**（补全 hierarchical 后作为实验配置）
- `datasets/README.md` 与 `datasets/utils/*.py`
- 评测：`utils/eval_vpq_vspw.py`，`eval_stq_vspw.py`，`eval_miou_vspw.py`，`eval_vc_vspw.py`，`yt2022_evaluate.py`，`eval_hqvis_boundary.py`，`segmentation_and_tracking_quality.py`，`utils/hqvis_api/`
- `visualization/{video_demo,predictor,visualizer}.py`
- `revis/modeling/test_hierarchical_reflection.py`（覆盖风险约束选择）

---

## H. 建议删除或归档的文件

**删除前需你确认。** 下列按风险分组。

### H1. 明确不应随论文源码上传

| 路径 | 依据 |
|------|------|
| 全部 `__pycache__/` | 字节码 |
| `visualization/outputs/` | 本地可视化，目录名含内部实验标记 |
| `third_party/vmt/cocoapi_hq/PythonAPI/build/` | Linux 目标 `.o/.so` |
| `third_party/vmt/cocoapi_hq/PythonAPI/*.so` | 平台相关二进制 |
| `third_party/vmt/cocoapi_hq/MatlabAPI/private/*.mex*` | 二进制 |
| `third_party/vmt/.git/` | 嵌套 git |
| `scripts/local_env.sh` | 个人服务器 conda/数据集路径（或改为示例 `local_env.sh.example`） |

### H2. 建议归档（仍可能被旧实验引用，不要在未确认时删除）

| 路径 | 依据 |
|------|------|
| `configs/*/revis_online_ViTL_dinov2_adaptive_pareto.yaml` | 旧决策；但当前是多数数据集唯一“打开 suspicion”的 yaml |
| `configs/*/revis_online_ViTL_dinov3.yaml` | 论文未用 DINOv3 |
| `tools/preflight_official_finetune.py` | 针对 Pareto 官方微调，与论文 hierarchical 训练不对齐 |
| `revis/modeling/test_adaptive_pareto.py`，`test_query_state_reflector.py` | 测旧路径；若保留 Pareto 代码则应保留测试 |
| `tools/profiling/` | 性能探测，非复现必需 |
| `third_party/vmt/cocoapi_hq` 的 Matlab/Lua/notebook/fake results | HQ-VIS 评测实际走 `utils/hqvis_api` |

### H3. 不要删除（尽管名字像遗留）

- `adaptive_pareto.py`：论文时序预测与 suspicion 在此  
- `query_state_reflector.py`：观察与 occupancy  
- `hierarchical_reflection.py`：论文专家与风险决策  
- `utils/ytvis_api` 与 `revis/data_video/datasets/ytvis_api`：需先确认评测 import，再考虑去重  

---

## I. 推荐的最终项目目录结构

目标：外人只读论文 + 该树即可复现 Table II/III（DINOv2 ViT-L + 风险约束专家修订）。旧 Pareto/ALPD 若仍要复现消融，放入 `ablation/` 而非删除。

```
REVIS/
├── LICENSE                          # 统一后新增
├── README.md                        # 按论文重写（本轮未改）
├── REVIS.pdf
├── requirements.txt
├── train_net_video.py
├── .gitignore                       # pycache、outputs、checkpoints、.so
├── configs/
│   ├── ytvis19|ytvis21|ytvis22|ovis|VIPSeg|VSPW|hqvis/
│   │   └── revis/vit-large/
│   │       └── revis_online_ViTL_dinov2.yaml   # ENABLED + 论文超参
│   └── _base_/                      # 合并后的 PMT 底配置
├── revis/                           # 包名保持，减少 checkpoint 风险
│   ├── config.py                    # 对外只暴露论文超参；旧键可继续 merge 但文档标明 compat
│   ├── revis.py
│   ├── criterion_revis.py
│   ├── data_video/
│   └── modeling/
│       ├── experts.py               # 现 hierarchical_reflection.py 的最终方法（改名可选）
│       ├── temporal_evidence.py     # 现 adaptive_pareto.py 中式(1)–(4)
│       ├── decoder_online.py
│       └── backbone/
├── datasets/README.md               # 去掉个人路径，只保留 DETECTRON2_DATASETS
├── tools/                           # 评测与可视化启动，去掉 Pareto preflight 或移入 ablation
├── utils/                           # 仅保留 YT-22 / VSPW / VIPSeg / HQ-VIS 评测
├── visualization/                   # 无 outputs/
└── tests/                           # 现 revis/modeling/test_*.py
```

`ablation/`（可选，确认后迁移而非删除）：

- Pareto yaml 与 `test_adaptive_pareto.py`
- `DECISION_SELECT` / ALPD
- DINOv3 yaml
- `preflight_official_finetune.py`

---

## 审查结论（供确认）

1. **论文最终方法在代码中存在**，主实现是 `hierarchical_reflection.py` + decoder 在 track 之后调用 `assign_risk_constrained_gain_action` / `apply_tv_both_correction`。关键超参 β=0.2、ρ=0.5、k=0.1、τ_risk=0.15、τ_occ=0.5 与论文一致。  
2. **仓库当前默认实验配置仍是 Adaptive-Pareto**，只有 YT-21 hierarchical yaml 打开论文方法。按现成 OVIS/VIPSeg yaml 无法声称复现论文。  
3. **RPDS 不存在。Pareto 名称大量存在且部分仍被默认 yaml 执行，不能当垃圾删除。**  
4. **不适合直接公开**：无根 git、无 gitignore、个人路径、嵌套 git、编译产物、可视化输出、许可证混杂、model_zoo 仍是 PMT 数字。  
5. **算法核心不要在清理阶段改张量形状或权重加载**；优先补 yaml、去路径、去产物、统一命名文档。

本报告完成后停止，等待确认后再进行任何文件改动。
