# REVIS 开源发布检查清单

- 审查日期：2026-12-04
- 工作区：当前磁盘目录（**尚未初始化 Git**）
- 方法权威：`REVIS.pdf`
- 运行权威：仓库源码与 `README.md`
- 本文件只做审查结论，**未提交、未推送、未上传**
- 本环境 **没有** PyTorch / Detectron2 / 数据集 / REVIS 权重。静态语法通过 **不等于** 项目可训练或可复现。

总体结论：**尚不建议作为 GitHub 公开发布。** 官方 README 的方法叙述与论文一致，论文五套主实验 yaml 仍在，但公开文档仍混有 PMT/Pareto 历史描述，许可证未统一，内部审查文件含本机路径，运行时链路未在本机验证。

---

## 用户指定检查项

### 1. 不存在未清理的 RPDS、Pareto 等历史方法描述

**FAIL**

| 子项 | 状态 | 说明 |
| ---- | ---- | ---- |
| RPDS | PASS | 全仓库无 RPDS 实现或对外描述。 |
| 官方 README 是否把 REVIS 写成 Pareto / agent | PASS | `README.md` 使用 Temporal/Visual、Gain/Risk、NONE/T/V/TV。 |
| 公开文档是否仍用历史方法冒充 REVIS | FAIL | `model_zoo/dinov2.md`、`model_zoo/dinov3.md` 表格标题为 REVIS-L，数值与下载链是 **PMT**（如 YT-19 AP 68.8、YT-21 63.8）。`model_zoo/evaluation.md` 仍写 “evaluate a pre-trained VidEoMT model”。 |
| 配置文件名 | FAIL（对读者） | 论文配置 `_BASE_` 仍指向 `revis_online_ViTL_dinov2_adaptive_pareto.yaml`。该文件是继承层，不是论文决策；文件名会误导。 |
| 代码中的 Pareto 路径 | 有意保留，非“已清理” | `adaptive_pareto.py` 的 `select_pareto_action`、decoder `_run_adaptive_pareto_frame` / `_segmenter_adaptive_pareto`、`HIERARCHICAL_REFLECTION.ENABLED=False` 时的 `{NONE,VIS,HIST,BOTH}` 仍可执行。`config.py` 仍把 ALPD / Pareto 写成可开关路径。 |

论文最终方法在 `HIERARCHICAL_REFLECTION.ENABLED=True` 的 yaml 中。历史决策代码按先前约束未删除（避免改权重键与 fallback）。对外发布前应把 **用户可见文档** 与论文方法对齐，或明确标注 “legacy / not paper”。

---

### 2. 项目命名、模块命名、配置命名统一

**FAIL**

已统一：包名 `revis`，论文入口 `configs/paper/*.yaml`，动作常量 `ACTION_T/V/TV` 与 `ACTION_NAMES = (NONE, T, V, TV)`。

仍不统一（会阻碍阅读，但不等于算法错误）：

- 模块文件 `hierarchical_reflection.py`、配置节点 `HIERARCHICAL_REFLECTION`（论文名是 Risk-Constrained Expert Revision）。
- 证据模块文件 `adaptive_pareto.py`、decoder 函数名仍带 `pareto`。
- 兼容别名 `ACTION_TEMP` / `ACTION_VIS` / `ACTION_BOTH` 仍存在。
- `QUERY_STRATEGY` 别名 `adaptive_pareto` 仍映射为 `revis`。
- `tools/demo/video_demo.py` 默认配置路径是不存在的 MaskFormer 旧路径。
- 版权头仍写 TU/e Mobile Perception Systems Lab，而论文作者单位是 Soochow University。

---

### 3. README 与论文方法完全一致

**PASS**（方法叙述）；**有缺口**（发布材料）

一致：无条件 correction 的危害、选择性修正、保留 PMT query propagation 与 `query_updater(Q_seg)+q.weight`、Temporal/Visual/Gain/Risk、四种动作、τ_risk=0.15、ViT-L DINOv2、Tables II–IV 数值。

缺口（不构成方法错误，但复现体验不完整）：

- `assets/overview.png` 不存在；README 只留占位。
- 论文写 two-stage training、layer-wise LR decay 0.8；README 未写 two-stage；代码中 LLRD 是否真正作用于优化器 **未在本审查中改代码核实为已接线**（审计阶段记为配置存在、优化器未用）。
- YouTube-VIS 2022 / HQ-YTVIS 无 `configs/paper/` 专用 yaml，README 已说明用 2021 配置覆盖 `DATASETS.TEST`。

---

### 4. README 中的命令均经过代码核实

**PASS**（命令与入口匹配；**未实际跑通**）

已核对：

| README 命令 | 代码 |
| ----------- | ---- |
| `python train_net_video.py --config-file configs/paper/*.yaml --eval-only MODEL.WEIGHTS ...` | `train_net_video.py` + Detectron2 `default_argument_parser` |
| `DATASETS.TEST '("ytvis_2022_val",)'` | `builtin.py` 注册名 `ytvis_2022_val` |
| `tools/demo/video_demo.py --config-file --input --output --opts` | argparse 字段存在 |
| `tools/eval/yt2021_eval.py <gt.json> <dir>` | `sys.argv` 长度 3，读取 `results.json` |
| `tools/eval/yt2022_evaluate.py <truth_dir> <pred_dir>` | `sys.argv[1]`/`[2]`，读 `results.json` |
| `eval_hqvis_boundary.py --gt --pred --out` | required `--gt/--pred` |
| `eval_vpq_vspw.py` / `eval_stq_vspw.py` `--submit_dir --truth_dir --pan_gt_json_file` | 与 argparse 一致 |
| `eval_miou_vspw.py` / `eval_vc_vspw.py` 两个位置参数 | 读 `val.txt` |

已知陷阱（README 已部分写出，发布前仍建议加粗）：

- `yt2022_evaluate.py` 在 `truth_dir` 下找 `gt.json` / `test_gt.json`，而注册文件是 `YT-22/valid/instances.json` + `gt_short.json` / `gt_long.json`。按 builtin 原样放置时脚本会找不到 `gt.json`。
- `video_demo.py` 若不传 `--config-file`，默认路径 `configs/youtubevis_2019/video_maskformer2_R50_bs32_8ep_frame.yaml` **不存在**。
- `MODEL.BACKBONE.TEST.WINDOW_*` 在各 `Base_R50*.yaml` 中已为 True / 1，命令行重复指定合法。
- `pip install -r requirements.txt` **不会**安装 torch / detectron2。

---

### 5. 所有核心模块都有清晰的功能说明

**FAIL**

| 模块 | 说明质量 |
| ---- | -------- |
| `hierarchical_reflection.py` | PASS。文件头写明专家、Gain/Risk、四动作。 |
| `proposed_query_strategy.py` | PASS。 |
| `modeling/__init__.py` | PASS。短注释区分 PMT / REVIS。 |
| `adaptive_pareto.py` | 部分。头注释区分论文证据 vs legacy catalog，但函数/类仍大量 Pareto 词汇。 |
| `query_state_reflector.py` | FAIL（对外）。约 4000 行，文件头仍描述旧 residual/ALPD 路径，与论文阅读顺序不一致。 |
| `criterion_revis.py` | FAIL。无模块级 REVIS 损失说明，版权指向 CAVIS。 |
| `video_decoder_online.py` | 部分。官方路径函数名仍是 `_run_adaptive_pareto_frame`。 |

研究人员无法仅靠文件名判断“该读哪一段”。建议在 `revis/modeling/` 增加极短的 `README`（本审查未写）。

---

### 6. 论文最终实验配置完整保留

**PASS**（主表五基准 + YT-21 消融）；**缺口**（七基准中的两套评测配置）

存在且 `_BASE_` 链完整（44 个 yaml，缺失 base = 0）：

- `configs/paper/{ytvis19,ytvis21,ovis,vipseg,vspw}.yaml` → `*_hierarchical.yaml` → `HIERARCHICAL_REFLECTION.ENABLED: True`，`RISK_THRESHOLD: 0.15`
- `configs/ablation/ytvis21_{temporal,visual,risk_010,risk_020}.yaml`

不存在、但数据集已注册：YouTube-VIS 2022、HQ-YTVIS 的 paper yaml。DINOv3 yaml 仍在树中，**不是**论文最终方法，README 未宣传（好），但 `model_zoo/dinov3.md` 仍会误导。

---

### 7. 训练、推理和评估入口明确

**PASS**（以 `README.md` 为准）

- 训练 / 官方推理：`train_net_video.py`
- 可视化：`tools/demo/video_demo.py`
- 评估：内置 `YTVISEvaluator` / `VPSEvaluator` / `VSSEvaluator` + `tools/eval/*`

旁路入口不要当官方：`tools/preflight_official_finetune.py` 仍接受 `flow=adaptive_pareto`；`model_zoo/evaluation.md` 命令有断行、且 YT-22 路径写成 `ytvis_2022`（与 `builtin.py` 的 `YT-22/` 不一致）。

---

### 8. 不存在个人服务器路径和本地绝对路径

**FAIL**（若将当前目录原样公开）

已清理（代码/配置）：yaml 权重为占位 `checkpoints/pmt_init.pth`；`tools/local_env.sh` 仅为 `./datasets` 模板；`eval_hqvis_boundary.py` 的 `--gt` 必填。

仍含本机/历史绝对路径的 **文档**：

- `PROJECT_AUDIT.md`：`c:\Users\MSI-PC\Desktop\REVIS\REVIS`，以及审查时记录的 `/VIS/...`、`/public/home/jqfan/...`
- `CLEANUP_REPORT.md`：`/VIS/...` 作为已修复记录

`datasets/README.md` 目录树仍写 `ytvis_2019/`、`ytvis_2022/`、`ovis/`，与 `builtin.py` 的 `YT-19/`、`YT-22/`、`OVIS/` **不一致**。这不是个人路径，但是错误路径。

---

### 9. 不存在个人账号、Token、密码、私有数据路径等敏感信息

**FAIL**（低危，仍需处理）

未发现 Hugging Face / WandB / GitHub token、`.env`、私钥。

仍不适合原样公开：

- `datasets/README.md` 含百度网盘链接与密码 `dvis`（来自 DVIS 第三方盘，不是本项目密钥，但属于分享口令）。
- `PROJECT_AUDIT.md` 含用户名 `jqfan` 与本机用户目录 `MSI-PC`。
- 无根级 `.env` 被跟踪（当前也无 Git）。

---

### 10. `.gitignore` 配置合理

**PASS**（基本够用）；建议补强

已覆盖：`__pycache__`、`outputs/`、`checkpoints/`、`*.pth/*.pt/*.ckpt/*.pkl`、`*.log`、`wandb/`、`.env`、`.hf_home/`、第三方 `.so/.o`。

建议补：`*.egg-info/`、`third_party/**/*.egg-info/`、`.pytest_cache/`、`datasets/**` 中的图像（若有人把数据放进仓）、内部文件若决定不公开则加入忽略或移出发布树。

---

### 11. 不包含无关 checkpoint、临时日志和大型缓存

**PASS**（当前工作区扫描）

- 未发现 `*.pth / *.pt / *.ckpt / *.pkl / *.log / *.pyc`
- 未发现可视化输出图

残留构建垃圾（应不进 Git）：

- `third_party/vmt/cocoapi_hq/PythonAPI/pycocotools.egg-info/`
- `third_party/vmt/cocoapi_hq/PythonAPI/pycocotools/_mask.c`（Cython 生成源，体积小）

论文 PDF `REVIS.pdf` 若随仓发布需确认版权；不是缓存。

---

### 12. 不存在失效 import 和配置路径

**FAIL**（已证实的失效默认路径）；其余 **NOT TESTED**（无 Detectron2）

已证实：

- 全部 44 个 yaml 的 `_BASE_` 目标文件存在。
- `configs/paper/*.yaml` 指向的 hierarchical 文件存在。
- `tools/demo/video_demo.py` 默认 `--config-file` **失效**。
- `revis/__init__.py` 在 import 时加载 `detectron2`；无 Detectron2 则整个包无法 import。
- `datasets/README.md` 与 `builtin.py` 根目录名不一致（见第 8 项）。

未跑 Detectron2 `get_cfg().merge_from_file`，因此 **不能**声称配置可解析、模型可构建。

---

### 13. 许可证及 PMT 原始代码的引用与许可证兼容性

**FAIL**

- **仓库根目录没有 `LICENSE`。**
- PMT 衍生文件（`train_net_video.py`、`revis/modeling/backbone/*.py`、decoder）头为 **MIT**，版权仍标 TU/e。
- MinVIS / Detectron2 video 衍生文件（`revis/__init__.py`、`revis/config.py`、`revis/data_video/*`、`tools/demo/video_demo.py`）头为 **Nvidia Source Code License-NC**（非商业）。
- HQ-YTVIS cocoapi：BSD-2（`third_party/vmt/cocoapi_hq/license.txt`）。
- DVIS++ 评测脚本：MIT。
- `criterion_revis.py`：CAVIS MIT。

**兼容性：** 只要仓内仍含 Nvidia NC 文件，整体不能简单标成 MIT 或 Apache-2.0 商业友好许可。公开发布必须提供 **组合许可证说明**（MIT + NC + BSD），并在 README 指向 PMT 论文/代码。当前 README Acknowledgements 引用了 PMT 论文，**未**给出 PMT 仓库 URL，也未解释 NC 限制。

版权主体（Soochow vs TU/e vs NVIDIA）未统一。

---

### 14. Git 仓库中是否包含不应公开的文件

**NOT TESTED**（本目录 **不是** Git 仓库：`fatal: not a git repository`）

若把 **当前工作区全部文件** 初始化后推送，下列内容 **不应**作为科研 GitHub 默认可见（或应先改写）：

| 路径 | 原因 |
| ---- | ---- |
| `PROJECT_AUDIT.md` | 内部审查、本机路径、用户名 |
| `CLEANUP_REPORT.md` | 内部清理记录 |
| `LAYOUT.md` | 中文内部布局笔记 |
| `RELEASE_CHECKLIST.md` | 本检查单含本机环境结论；可留作内部 |
| `model_zoo/dinov2.md` / `dinov3.md` | 把 PMT 权重标成 REVIS |
| `third_party/.../egg-info/` | 安装产物 |
| `datasets/README.md` 百度口令 | 第三方盘密码 |

建议发布树：源码 + `README.md` + `LICENSE` + `configs/` + `requirements.txt` + 精简 `datasets/README.md` + 论文 PDF（若允许）+ 评测脚本。审查 markdown 默认不进公开仓。

---

## 运行检查

| 检查 | 状态 | 证据 |
| ---- | ---- | ---- |
| Python 静态语法（`ast.parse` 75 个 `.py`） | **PASS** | 0 失败 |
| `python -m compileall` | **PASS** | exit 0 |
| 核心模块 import（`import revis` / torch） | **FAIL** | `No module named 'torch'`；`detectron2` 同样缺失。`revis/__init__.py` 强依赖 Detectron2。 |
| 配置文件 Detectron2 解析 | **NOT TESTED** | 无 Detectron2。仅核对 yaml `_BASE_` 文件存在。 |
| 模型初始化 | **NOT TESTED** | 无 torch / 无权重 |
| 最小化推理 | **NOT TESTED** | 无权重、无 `DETECTRON2_DATASETS` 数据、无 GPU 环境确认 |

额外运行风险（未测，来自代码阅读）：

- `train_net_video.py` 使用 `wandb.Settings(start_method="fork")`，在 Windows 上通常不合适。
- 论文声称单卡 RTX 4090；本机能否复现 **未知**。

---

## 分项总表

| # | 检查项 | 结果 |
| - | ------ | ---- |
| 1 | 无 RPDS / 未清理 Pareto 等历史方法描述 | **FAIL** |
| 2 | 命名统一 | **FAIL** |
| 3 | README 与论文方法一致 | **PASS**（有材料缺口） |
| 4 | README 命令经代码核实 | **PASS**（未执行） |
| 5 | 核心模块功能说明 | **FAIL** |
| 6 | 论文最终实验配置 | **PASS**（YT-22 / HQ 无 paper yaml） |
| 7 | 训练 / 推理 / 评估入口 | **PASS** |
| 8 | 无个人 / 绝对路径 | **FAIL** |
| 9 | 无账号 Token 密码 | **FAIL**（百度口令 + 审计文档） |
| 10 | `.gitignore` | **PASS** |
| 11 | 无无关 checkpoint / 日志 / 缓存 | **PASS** |
| 12 | 无失效 import / 配置路径 | **FAIL** |
| 13 | 许可证与 PMT 引用兼容 | **FAIL** |
| 14 | Git 中不应公开的文件 | **NOT TESTED**（无 Git） |
| R1 | 静态语法 | **PASS** |
| R2 | 核心 import | **FAIL**（环境） |
| R3 | 配置解析 | **NOT TESTED** |
| R4 | 模型初始化 | **NOT TESTED** |
| R5 | 最小推理 | **NOT TESTED** |

---

## 发布前建议（未执行）

1. 增加根目录 `LICENSE` 与第三方许可说明（MIT + Nvidia NC + BSD），并写明非商业限制覆盖哪些文件。
2. 删除或改写 `model_zoo/*`：不要把 PMT 数字和权重标成 REVIS；或明确标题为 “PMT initialization checkpoints”。
3. 公开仓不要包含 `PROJECT_AUDIT.md`、`CLEANUP_REPORT.md`、本机路径。
4. 对齐 `datasets/README.md` 与 `builtin.py`；去掉百度盘口令或改为官方数据集链接。
5. 修正 `video_demo.py` 默认配置路径；考虑将 `adaptive_pareto.yaml` 仅作为内部 base，在 README 只推荐 `configs/paper/`。
6. 在安装了 PyTorch + Detectron2 + 任一数据集与权重的机器上，至少跑通：配置 merge、随机初始化前向（可 CPU）、以及一条 `--eval-only`。
7. 补 `assets/overview.png`（论文 Fig. 2），不要手绘未出现模块。
8. 初始化 Git 后再做一次 `git ls-files` 敏感扫描。

等待用户确认后再进行提交、远程创建或任何上传。
