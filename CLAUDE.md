# CLAUDE.md — Claude Code 协作规范

本项目由 Claude Code 协助开发。本文件约定后续迭代（修订、扩展）时的开发规范，使 AI 助手输出保持一致。

## 1. 项目定位

- **类型**：学术计算机视觉作业（实验6 行人检测）
- **核心技术**：HOG 特征 + 线性 SVM（Dalal-Triggs 2005 CVPR 路线）
- **交付**：代码（可运行）+ INRIA 数据集 + 学术报告（`Report.md`）+ ROC 曲线图
- **同系列**：本项目与 `E:/Claude_code/cv/detect_faces/`（实验5 人脸检测）同属"计算机视觉实验"系列，保持同一套视觉与工程规范。

## 2. 环境约定

| 项 | 值 |
|---|---|
| 操作系统 | Windows 11 |
| Shell | Git Bash（Unix 语法，如 `/dev/null`、正斜杠路径） |
| Python | ≥ 3.9 |
| 包管理 | `pip install -r requirements.txt` |
| 项目根 | `E:/Claude_code/cv/detect_people` |

## 3. 代码风格

- **语言**：源码注释与变量命名一律英文；面向用户的文档（Report.md / README.md / PRD.md）中文为主。
- **路径**：统一使用 `pathlib.Path` 或 `os.path.join`。**严禁硬编码反斜杠字符串**，如 `"dataset\\Train\\pos\\1.png"`。
- **Windows 中文路径**：图像读写必须用 `np.fromfile + cv2.imdecode` / `cv2.imencode + tofile`，禁止直接 `cv2.imread` / `cv2.imwrite`（遇到非 ASCII 路径会静默失败）。
- **日志**：`print` 输出 ASCII 英文（避免 Windows GBK 控制台乱码）；日志格式对齐、信息密度高；带进度条用 `tqdm`。
- **随机种子**：训练脚本统一 `np.random.seed(42)` + `random.seed(42)`，保证复现。
- **错误处理**：只在系统边界（网络下载、文件 IO、数据集解压）加容错；内部调用不做过度防御。
- **无多余抽象**：每个脚本 < 300 行，不要引入类/工厂/插件机制。
- **特征/模型落盘**：numpy → `.npy`；sklearn 模型 → `joblib.dump` 成 `.pkl`。

## 4. 运行命令

```bash
# 安装依赖
pip install -r requirements.txt

# Phase 2：准备 INRIA 数据集
python setup_dataset.py

# Phase 3：抽取 HOG 特征 + 训练 SVM
python extract_features.py
python train.py

# Phase 4：评估（ROC/AUC）+ 可视化推理
python evaluate.py
python detect.py

# Phase 5（可选）：超参调优
python tune.py
```

## 5. 修改守则

- **禁止引入深度学习框架**（PyTorch / TensorFlow / MMDetection / YOLO 系列）—— 作业明确要求 HOG + SVM 路线。
- **禁止使用** `cv2.HOGDescriptor().getDefaultPeopleDetector()` **一键调用官方预训练权重绕过训练** —— 必须在 INRIA 上训练自己的 SVM。但**允许**使用 `cv2.HOGDescriptor` / `skimage.feature.hog` 作为特征抽取器，以及 `cv2.HOGDescriptor.setSVMDetector(我们自己训练出的 svm.coef_)` 做多尺度推理。
- **数据集** `dataset/INRIADATA/`（≈ 970 MB 解压后）默认加入 `.gitignore`，不入仓。
- **新增文件**前检查是否可复用现有脚本；优先 **编辑** 而非新建。
- **可复用资产**（来自同系列 `detect_faces` 项目，推荐拷贝而非跨目录 import 以保持独立性）：
  - `detect_faces/detect.py:30-47` — `draw_corner_box()` 四角青绿色检测框。
  - `detect_faces/detect.py:108-114` — `np.fromfile + cv2.imdecode` 中文路径读图。
  - `detect_faces/setup_dataset.py:69-89` — `download()` 函数含 retry + size check + 自定义 UA。

## 6. 提交前自检清单

- [ ] `models/svm_inria.pkl` 已生成，大小 > 10 KB
- [ ] `docs/roc_curves/roc.png` 已生成，AUC ≥ 0.90
- [ ] `dataset/output/` ≥ 5 张带框结果图（来自 INRIA Test/pos）
- [ ] `reports/metrics.json` 记录 AUC / precision / recall / F1
- [ ] `Report.md` 覆盖 5 大章节：HOG 原理 / SVM 原理 / Hard Negative Mining / 滑窗 + NMS / ROC 解读
- [ ] `Report.md` 嵌入 ≥ 5 张结果截图（含 ROC 曲线 + 检测效果图）
- [ ] `README.md` Changelog 追加当次变更版本号与条目

## 7. 目录结构（权威版本）

```
detect_people/
├── CLAUDE.md                  # 本文件
├── README.md                  # 项目说明 + 更新日志
├── PRD.md                     # 产品需求文档
├── Report.md                  # 学术报告（提交物）
├── requirements.txt
├── .gitignore
│
├── setup_dataset.py           # INRIA 下载 + 解压
├── extract_features.py        # HOG 特征抽取 (64×128)
├── train.py                   # LinearSVC + Hard Negative Mining
├── detect.py                  # 多尺度滑窗 + NMS 推理
├── evaluate.py                # ROC / AUC / DET 曲线
├── tune.py                    # 超参网格搜索
│
├── dataset/
│   ├── INRIADATA/             # 原始数据（不入仓）
│   └── output/                # 带框结果图
├── models/                    # svm_inria.pkl
├── features/                  # X_train.npy / y_train.npy / X_test.npy / y_test.npy
├── docs/
│   ├── screenshots/           # Report 引用的精选截图
│   └── roc_curves/            # roc.png / det.png
└── reports/
    ├── metrics.json           # 评估指标
    └── tune_results.csv       # 调优日志
```

## 8. 视觉设计基线（检测框样式）

与同系列 `detect_faces` 项目保持一致：

- **颜色**：`#00A896`（BGR `(150, 168, 0)`）青绿 —— 高对比但不刺眼
- **线宽**：2 px
- **风格**：四角 corner markers（极简），不使用粗框 + 浓填充
- **标注**：左上角叠加 `N person(s)` 小标签（深灰底 + 浅灰字，与 `detect_faces` 一致）

## 9. HOG + SVM 关键参数基线（Dalal-Triggs 2005）

任何未特别说明的调优起点均应采用下述基线：

| 参数 | 值 |
|---|---|
| 检测窗口 | 64 × 128（行人） |
| `orientations` | 9 |
| `pixels_per_cell` | (8, 8) |
| `cells_per_block` | (2, 2) |
| block 归一化 | L2-Hys |
| gamma correction | True（sqrt） |
| SVM | `LinearSVC(C=0.01)` |
| Hard Negative Mining 轮次 | 1（首轮训练 → 扫负图误检 → 入训练集重训） |
| 推理滑窗 stride | 8 px |
| 推理金字塔 scale | 1.05 |
| NMS | `cv2.groupRectangles(groupThreshold=2, eps=0.2)` |

调优 `tune.py` 允许偏离基线做网格搜索，但 `train.py`/`detect.py` 的默认参数必须锁定在上表。
