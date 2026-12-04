# REVIS 目录结构

公开复现入口均从仓库根目录执行。Detectron2 训练脚本保留在根目录，未拆分 `revis/modeling` 核心模块。

## 最终目录树

```
REVIS/
├── train_net_video.py          # 训练 / 官方推理评估（--eval-only）
├── REVIS.pdf
├── requirements.txt
├── .gitignore
├── configs/
│   ├── paper/                  # 论文主表配置入口
│   │   ├── ytvis19.yaml
│   │   ├── ytvis21.yaml
│   │   ├── ovis.yaml
│   │   ├── vipseg.yaml
│   │   └── vspw.yaml
│   ├── ablation/               # 论文 Table VI / VIII
│   └── {ytvis19,ytvis21,ovis,VIPSeg,VSPW}/   # PMT 底配置 + 继承链
├── revis/                      # Python 包
│   ├── revis.py                # meta-arch（PMT 在线分割器）
│   ├── config.py
│   ├── criterion_revis.py
│   ├── data_video/             # 数据与内置 VIS/VPS/VSS evaluator
│   ├── modeling/
│   │   ├── backbone/           # PMT：冻结 ViT + REVIS 注册
│   │   ├── decoders/           # PMT online decoder + REVIS 调用点
│   │   ├── hierarchical_reflection.py  # REVIS 专家 / Gain Head / Risk Head / 动作选择
│   │   ├── adaptive_pareto.py          # REVIS 时序预测与 suspicion 证据
│   │   ├── query_state_reflector.py    # REVIS 观察 / occupancy
│   │   └── proposed_query_strategy.py
│   └── utils/
├── tools/
│   ├── demo/                   # 可视化推理
│   ├── eval/                   # 数据集离线评测
│   ├── profiling/
│   ├── preflight_official_finetune.py
│   ├── summarize_ytvis_per_video.py
│   └── local_env.sh
├── tests/
├── datasets/
├── model_zoo/
└── third_party/vmt/cocoapi_hq/ # HQ-VIS 上游源码（评测实际用 tools/eval/hqvis_api）
```

## PMT 与 REVIS 边界

未把 decoder/backbone 拆成新包，避免改 import 与权重键。

| 层级 | 路径 |
|------|------|
| PMT 基础 | `revis/modeling/backbone/{vit,scale_block,dinov3_layers}.py`，`decoders/video_decoder_online.py`，`matcher.py`，`flash_attention.py`，`warmup_poly_schedule.py`，`revis/revis.py`，`data_video/` |
| REVIS 新增 | `hierarchical_reflection.py`，`adaptive_pareto.py`（证据函数），`query_state_reflector.py`，`proposed_query_strategy.py`，`criterion_revis.py` 中的 hier 损失 |

说明写在 `revis/modeling/__init__.py`。

## 文件移动记录

| 原路径 | 新路径 |
|--------|--------|
| `utils/eval_*.py`，`yt2021_eval.py`，`yt2022_evaluate.py`，`gen_VIPSeg_test_json.py`，`segmentation_and_tracking_quality.py` | `tools/eval/` |
| `utils/hqvis_api/` | `tools/eval/hqvis_api/` |
| `visualization/{video_demo,predictor,visualizer}.py` | `tools/demo/` |
| `revis/modeling/test_*.py` | `tests/` |
| `scripts/local_env.sh` | `tools/local_env.sh` |

删除：

- `utils/ytvis_api/`（与 `revis/data_video/datasets/ytvis_api` 重复；评测改为后者）
- 空目录 `utils/`、`visualization/`、`scripts/`
- `third_party/vmt` 的 Matlab/Lua/notebook/fake results/`.travis.yml`/`eval_hqvis.py`/嵌套 `.git`

新增（仅索引 yaml，不改超参）：

- `configs/paper/*.yaml` → `_BASE_` 到各数据集 hierarchical yaml
- `configs/ablation/*.yaml` → `_BASE_` 到 YT-21 消融 yaml

## 入口（仓库根目录）

训练：

```bash
python train_net_video.py --num-gpus 4 --config-file configs/paper/ytvis21.yaml MODEL.WEIGHTS /path/to/pmt.pth
```

推理评估：

```bash
python train_net_video.py --num-gpus 1 --config-file configs/paper/ytvis21.yaml --eval-only MODEL.WEIGHTS /path/to/revis.pth
```

可视化：

```bash
python tools/demo/video_demo.py --config-file configs/paper/ytvis21.yaml --input ... --output ... --opts MODEL.WEIGHTS ...
```

离线评测：`python tools/eval/yt2022_evaluate.py ...` 等（见 `model_zoo/evaluation.md`）。

YT-21 离线 AP：`python tools/eval/yt2021_eval.py <gt.json> <dir_with_results.json>`（去掉原硬编码 GT 路径）。

## 检查

- 核心算法文件本轮未改：`hierarchical_reflection.py`、`adaptive_pareto.py`、`query_state_reflector.py`、`video_decoder_online.py`、`train_net_video.py`、`criterion_revis.py`
- Python AST：`tools/`、`tests/`、`train_net_video.py` 通过
- `tests/test_proposed_query_strategy.py` 通过
- 缺 torch/detectron2，未跑完整模型测试
