# 3DHandsForAll · 多视角 MANO 手部标注修正工具

本项目基于 [AlextheEngineer/3DHandsForAll](https://github.com/AlextheEngineer/3DHandsForAll) 改造，专注于**六视角手部序列中 MANO 拟合结果的人工校对与精细修正**。

编辑器读取同步 RGB 图像、相机标定和统一格式的预拟合 MANO 参数，提供多视角投影叠加、独立三维预览、逐帧精细调节与异常处理能力，最终输出整段 `mano.npz` 标注结果。本工具不执行图像去畸变、自动估计或重新拟合。

## 核心功能

- **六视角与专注视图**：2×3 平铺同步浏览六个相机视角，支持双击放大至单视角专注模式、滚轮缩放与拖动平移，以及完整显示/铺满切换。
- **网格与 21 点骨架叠加**：在所有视角中互斥切换 **MANO 网格** 或 **OpenPose 21 点骨架** 叠加，支持透明度调节与一键隐藏叠加查看原图。
- **独立 3D 预览窗口**：内置基于 Qt WebEngine（PySide6）的三维视图，实时同步当前帧有效双手的相对空间位置，支持旋转、缩放、平移、线框切换及左右手独立显隐，无需联网或外部浏览器。
- **精细参数调节**：按「整体、手指、手型、精确」分组调节 MANO 参数；**手型（betas）整段共享**，姿态与平移按帧独立，支持沿选中相机方向键盘微调。
- **序列导航与异常修复**：
  - 顶部可拖动时间轴、上一帧/下一帧与帧号跳转，支持进入缺少有效预测的帧。
  - **标记无手**：明确记录偶发误检（与原始漏检区分）。
  - **从参考帧修复**：从其他同侧有效帧预览并复制姿态与位姿到当前帧，便于快速修复漏检或严重错位。
- **显式保存与安全写入**：仅在点击「保存」或按 `Ctrl+S` 时以原子替换方式写入整段结果，带并发冲突检测；直接关闭窗口将丢弃未保存修改。

## 环境要求与安装

- **包管理**：[uv](https://docs.astral.sh/uv/) `>= 0.9.16` 和 `git`
- **Python 与依赖**：由 `uv` 自动管理 Python 3.10、CPU 版 PyTorch、PySide6 等依赖（配置见 [pyproject.toml](pyproject.toml) 与 [uv.lock](uv.lock)），无需 CUDA 或 PyTorch3D
- **桌面环境**：需要可用的图形显示环境（Tk 与 Qt 系统依赖；Linux 若提示缺少 `libGL.so.1` 请通过系统包管理器安装）
- **MANO 模型资产**：需自行从官方获取授权的 MANO v1.2 模型文件（包含 `MANO_LEFT.pkl` 和 `MANO_RIGHT.pkl`），默认读取路径为 `~/models/mano`，也可通过 `--mano-root` 指定

```bash
uv sync --locked
uv run python pose_annotator.py --help
```

> 若终端配置了自定义 PyPI 镜像环境变量，严格复现锁文件时可传入 `--default-index https://pypi.org/simple`。更多环境迁移与排查细节见 [MULTIVIEW.md](MULTIVIEW.md)。

## 数据目录结构

编辑器支持**固定数据集目录**快捷启动（推荐）以及**自定义路径**启动，详细字段与坐标约定见 [MANO_INPUT.md](MANO_INPUT.md)。

```text
<dataset_root>/
└── hand_annotations/
    ├── inputs/
    │   └── manifest.json       # 图像相对路径、帧顺序与六相机标定（只读）
    ├── predictions/
    │   ├── mano.npz            # 预拟合的统一 MANO 参数（只读）
    │   └── metadata.json
    └── final/
        ├── mano.npz            # 人工修正后的整段输出（保存后生成）
        └── metadata.json
```

## 快速启动

### 1. 固定数据集目录（推荐）

只需传入数据集根目录，所有路径均会自动解析默认值：
- `--project`：`<dataset_root>/hand_annotations/inputs/manifest.json`
- `--output`：`<dataset_root>/hand_annotations/final`
- `--input`：若 `final/mano.npz` 已存在则**自动恢复**已有修正，否则读取 `predictions/mano.npz`
- `--mano-root`：默认 `~/models/mano`

```bash
uv run python pose_annotator.py /path/to/dataset
```

如果 MANO 模型不在默认目录 `~/models/mano`，再额外传入 `--mano-root /path/to/mano/models` 即可。

### 2. 自定义路径启动

当清单、预测文件或输出目录不按上述默认结构存放时，可显式指定各路径：

```bash
uv run python pose_annotator.py \
  --project /path/to/project/inputs/manifest.json \
  --input /path/to/project/predictions/model_v1/mano.npz \
  --mano-root /path/to/mano/models \
  --output /path/to/project/final
```

常用可选参数：
- `--hand-side {left,right}`：初始编辑手（默认 `right`）
- `--frame-id <ID>`：打开清单中的指定帧（默认第一帧）
- `--input <PATH>`：显式指定初始 `mano.npz`（优先级高于自动恢复；继续已有修正时**不要**传入旧预测）

> 如需从 HO-Cap 导出包转换为本工具格式，仓库内提供了独立适配器示例 [hocap_adapter.py](hocap_adapter.py)，用法见 [MULTIVIEW.md](MULTIVIEW.md#独立-ho-cap-转换示例)。

## 常用操作与快捷键

| 操作 / 快捷键 | 说明 |
| --- | --- |
| `Ctrl+S` | 保存整段标注到 `final/mano.npz`（与 `metadata.json`） |
| `Ctrl+Z` / `Ctrl+Y` | 当前帧内撤销 / 重做（连续拖动或按住微调会合并为单条记录） |
| 单击相机视图 | 选中当前参考相机 |
| 双击相机视图 / `Esc` | 进入单视角专注视图 / 返回六视角视图 |
| 滚轮 / 左键拖动（视图内） | 缩放 / 平移画面 |
| 方向键 / `PgUp` / `PgDn` | 沿选中相机视角平面移动手部 / 调整深度（按住 `Shift` 为 1/10 步长） |
| 顶部时间轴 | 拖动快速浏览整段序列（切帧仅保留内存修改，不写盘） |
| 点击「三维视图」 | 打开内置 3D 预览窗口（左键旋转、滚轮缩放、右键平移） |

> **保存说明**：切帧和切换左右手都会在内存中保留未保存修改，但**直接关闭软件不会弹窗确认也不会自动保存**，请留意状态栏的未保存提示并及时按 `Ctrl+S`。

## 测试与验证

仓库在 `tests/` 下提供了覆盖格式契约、稀疏帧对齐、手部修复、时间轴、手动保存与并发冲突、3D 预览及 Tk 交互的单元测试：

```bash
uv run python -m unittest discover -s tests -v
```

> 缺少本地 MANO 模型、示例数据或桌面显示环境时，对应的集成测试会自动跳过。

## 相关文档

- [MULTIVIEW.md](MULTIVIEW.md)：多视角模式详细安装、HO-Cap 转换示例、编辑细节与能力边界
- [MANO_INPUT.md](MANO_INPUT.md)：`manifest.json`、`mano.npz` 与 `metadata.json` 输入输出规范

## 原项目与引用

本仓库基于 [AlextheEngineer/3DHandsForAll](https://github.com/AlextheEngineer/3DHandsForAll) 开发。**无参数启动**（`pose_annotator.py`）仍保留原项目的单视角编辑器入口；单视角模式的安装方法、预训练权重及使用说明请查阅[上游 README](https://github.com/AlextheEngineer/3DHandsForAll/blob/main/README.md)。

