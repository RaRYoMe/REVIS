# REVIS 代码清理报告

依据：`PROJECT_AUDIT.md` + `REVIS.pdf` 最终方法（Risk-Constrained Expert Revision）。

未改：核心决策公式、张量布局、τ_risk=0.15、τ_occ=0.5、ρ=0.5、k=0.1、β=0.2、动作整数 ID（0/1/2/3）、PMT query updater / memory write、训练损失权重数值。

---

## 批次 1：产物、忽略规则、个人路径

### 修改的文件
- `.gitignore`（新增）
- `scripts/local_env.sh`
- `datasets/README.md`
- `utils/eval_hqvis_boundary.py`
- `revis/data_video/datasets/builtin.py`

### 删除的文件 / 目录
- 全部 `__pycache__/`
- `visualization/outputs/`（本地可视化 dump）
- `third_party/vmt/cocoapi_hq` 下 Linux `.so/.o`、`PythonAPI/build/`、Matlab `.mex*`

### 原因
公开仓库不应夹带本机路径、字节码、演示掩码和平台二进制。HQ-VIS `--gt` 改为必填，不再默认 `/VIS/datasets/...`。

### 是否影响核心算法
否。评测脚本只改默认路径，调用时显式传 `--gt` 即可。

### 静态检查
AST 解析通过。`eval_hqvis_boundary.py` 语法 OK。

---

## 批次 2：动作命名 NONE / T / V / TV 与日志

### 修改的文件
- `revis/modeling/hierarchical_reflection.py`
- `revis/modeling/decoders/video_decoder_online.py`
- `train_net_video.py`

### 删除的文件
无。

### 原因
论文动作空间为 `{NONE, T, V, TV}`。整数 ID 保持 `0,1,2,3`，增加别名 `ACTION_T/V/TV`，保留 `ACTION_TEMP/BOTH/...` 以免测试和内部比较失败。修复推理直方图把 `pick==3` 记成 `OBJECT` 的计数错误（日志层，不改 argmax）。占用统计与决策门控对齐为 `occ >= 0.5`。

### 是否影响核心算法
否。`assign_risk_constrained_gain_action` / `apply_tv_both_correction` 的比较与加法未改。

### 静态检查
AST 解析通过。`test_proposed_query_strategy.py` 通过。`test_hierarchical_reflection.py` 当前环境缺 `torch`，未能运行。

---

## 批次 3：论文配置与去掉当前方法的 Pareto 描述

### 修改的文件
- `configs/*/revis/vit-large/revis_online_ViTL_dinov2_adaptive_pareto.yaml`（五份）
- `configs/ytvis21/.../revis_online_ViTL_dinov2_hierarchical.yaml`
- `README.md`
- `revis/config.py`（注释）
- `revis/modeling/adaptive_pareto.py`（模块说明）
- `revis/modeling/proposed_query_strategy.py`
- `tools/preflight_official_finetune.py`（文档字符串）

### 新增文件（未删旧配置）
- `configs/{ytvis19,ovis,VIPSeg,VSPW}/revis/vit-large/revis_online_ViTL_dinov2_hierarchical.yaml`
- `configs/ytvis21/.../revis_online_ViTL_dinov2_ablation_{temporal,visual,risk_010,risk_020}.yaml`

### 删除的文件
无。`*_adaptive_pareto.yaml` **保留**：仍是 hierarchical yaml 的 `_BASE_`，且 decoder 在 `HIERARCHICAL_REFLECTION.ENABLED=False` 时仍调用 `decide_correction_action`。删除会破坏引用。

### 原因
- 论文方法 yaml 覆盖 YT-19/21、OVIS、VIPSeg、VSPW。
- Table VI Temp/Vis-only、Table VIII τ=0.10/0.20 给出可复现配置。
- `WEIGHTS` 从 `/VIS/pmt-master/...` 改为占位 `checkpoints/pmt_init.pth`（训练时仍用 `MODEL.WEIGHTS` 覆盖）。
- 注释不再把官方 REVIS 写成 Adaptive-Pareto / RPDS（仓库中本无 RPDS 实现）。

### 是否影响核心算法
否。hierarchical 开关、阈值、损失权重与原 YT-21 hierarchical yaml 一致。未改 SOLVER 超参。

### 静态检查
YAML 为新增/注释/路径替换；Python 注释 AST OK。

---

## 批次 4：未使用 import 与重复 import

### 修改的文件
- `revis/revis.py`（去掉 logging/re/matplotlib/Boxes/Instances/resize）
- `revis/modeling/backbone/revis.py`（去掉未用 einops/ScaleBlock/F/math 及重复 import）

### 删除的文件
无。未删除 `query_state_reflector.py`、`adaptive_pareto.py` 决策函数、`CorrectionValueEstimator`、ALPD：它们仍被 decoder 构造或 fallback 引用，删了会改模块结构和权重键。

### 原因
质量清理。重复 meta-arch `revis` / `revis_online` 未合并，以免改推理入口。

### 是否影响核心算法
否。

### 静态检查
AST 解析通过。本机无 detectron2/torch，未能做 import 级检查。

---

## 明确未做（避免违反限制）

| 项 | 原因 |
|----|------|
| 删除 Pareto `decide_correction_action` / value head | 仍被 `video_decoder_online.py` else 分支与 `loss_value` 引用 |
| 重命名 `hierarchical_reflection.py` / 配置节点 | checkpoint 与 yaml 键依赖 |
| 删除 DINOv3 yaml / `dinov3_layers.py` | 骨干代码仍被 dinov3 配置使用 |
| 删除 MetaDecisionExpert | 论文 yaml `META_DECISION: True`，训练仍有 decision/strength loss |
| 改 LLRD / 优化器 | 禁止改训练超参 |
| 改版权头为苏大 | 文件改编自 PMT/EoMT/MinVIS，保留原许可声明 |

---

## 推荐复现入口

```
configs/ytvis21/revis/vit-large/revis_online_ViTL_dinov2_hierarchical.yaml
```

其它数据集同名 hierarchical yaml。初始化权重通过命令行 `MODEL.WEIGHTS` 指向本机 PMT checkpoint。
