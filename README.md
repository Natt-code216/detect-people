# 行人检测器 — HOG 特征 + Linear SVM 实现

> 实验6 行人检测 作业实现。在 **INRIA Person Dataset** 上复现 Dalal & Triggs (CVPR 2005) 的 HOG + Linear SVM 方法，包含 Hard Negative Mining 二轮训练、多尺度滑窗推理、NMS 合框与 ROC/AUC 评估。

## 项目亮点

- **Dalal-Triggs 原论文复现**：HOG(orientations=9, 8×8 cell, 2×2 block, L2-Hys) + LinearSVC。
- **Hard Negative Mining 二轮训练**：首轮 SVM 扫负样本图 → 高分误检入训练集 → 重训，显著降低 FPPW。
- **ROC-AUC + miss-rate vs FPPW 双评估**：`sklearn.metrics.roc_curve/auc` 给窗口级 AUC；自实现 INRIA 经典评估协议。
- **极简青绿色检测框**（`#00A896`），风格与同系列 `detect_faces` 项目保持一致。

## 目录结构

```
detect_people/
├── CLAUDE.md                  # Claude Code 协作规范
├── README.md                  # 本文件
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
├── tune.py                    # 超参网格搜索（可选）
│
├── dataset/
│   ├── INRIADATA/             # 原始数据（不入仓）
│   └── output/                # 带框结果图
├── models/                    # svm_inria.pkl
├── features/                  # X_*.npy / y_*.npy
├── docs/
│   ├── screenshots/           # Report 引用截图
│   └── roc_curves/            # roc.png / det.png
└── reports/                   # metrics.json / tune_results.csv
```

## Quick Start（Windows / Git Bash）

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 准备 INRIA 数据集（多镜像自动回退）
python setup_dataset.py

# 3. 抽取 HOG 特征
python extract_features.py

# 4. 训练 SVM（含 Hard Negative Mining）
python train.py

# 5. 评估（ROC / AUC）
python evaluate.py

# 6. 可视化推理（多尺度滑窗 + NMS）
python detect.py

# 7. （可选）超参网格搜索
python tune.py
```

运行完成后：

- `models/svm_inria.pkl` — 训练好的线性 SVM
- `docs/roc_curves/roc.png` — ROC 曲线（AUC ≥ 0.90 目标）
- `dataset/output/*.png` — 带青绿色检测框的结果图
- `reports/metrics.json` — 精细化指标

## 技术栈

- Python 3.9+
- [OpenCV](https://opencv.org/)（`opencv-python`）— 图像 IO / HOGDescriptor / NMS
- [scikit-image](https://scikit-image.org/) — `feature.hog`
- [scikit-learn](https://scikit-learn.org/) — `LinearSVC` + `metrics.roc_curve/auc`
- [matplotlib](https://matplotlib.org/) — ROC / DET 曲线绘制
- [joblib](https://joblib.readthedocs.io/)、[tqdm](https://github.com/tqdm/tqdm)、[requests](https://requests.readthedocs.io/)

## INRIA 数据集获取

INRIA 官方页面（`pascal.inrialpes.fr/data/human/`）多次下线，`setup_dataset.py` 维护了以下镜像优先级：

1. GitHub 镜像仓（`INRIAPerson.tar` 分片）
2. HuggingFace Datasets：`datasets/inria-person`
3. Kaggle：`jcoral02/inriaperson`（需 `KAGGLE_USERNAME` + `KAGGLE_KEY` 环境变量）
4. 手动下载说明（脚本会在所有镜像失败时打印清晰提示）

解压后规模参考：

| 集合 | 正样本 | 负样本 |
|---|---|---|
| Train | 614 张（96×160 标注） | 1218 张（全尺寸街景） |
| Test | 288 张 | 453 张 |

## 参考资料

- 原论文：Navneet Dalal & Bill Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR 2005. <https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf>
- OpenCV HOG 教程：<https://docs.opencv.org/4.x/d5/d33/structcv_1_1HOGDescriptor.html>
- scikit-image HOG 教程：<https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_hog.html>

### 同类 GitHub 项目（风格/工程参考）

- <https://github.com/SamPlvs/Object-detection-via-HOG-SVM>
- <https://github.com/DrakenZA/hog-svm-inria>
- <https://github.com/preeyank5/Pedestrian-Detection>
- <https://github.com/rushk014/pedestrian-detection-hog-svm>

## 更新日志（Changelog）

格式遵循 [Keep a Changelog](https://keepachangelog.com/)，版本遵循 [SemVer](https://semver.org/)。

### [0.3.0] — 2026-04-20

端到端跑通全链路，得到最终指标。

- 通过 HuggingFace 镜像 `marcelarosalesj/inria-person` 拉取 **283 正 + 300 负** 图像到 `dataset/INRIADATA/data_ped/`（官方 `pascal.inrialpes.fr` / FTP 均 403/502）。
- 发现 `skimage.feature.hog` 训练的 SVM 权重无法与 `cv2.HOGDescriptor` 推理一致 —— **改用 `cv2.HOGDescriptor()` 统一抽特征**，保证训练/推理使用同一套 HOG 实现。
- Round 2 最终指标：**窗口级 AUC = 0.9994**、Test Accuracy = 0.979、Precision = 1.00、Recall = 0.75、F1 = 0.86（均写入 `reports/metrics.json`）。
- 网格搜索结果（`reports/tune_results.csv`）：**最佳 C = 0.01，AUC = 0.9989**，与 Dalal-Triggs 2005 原论文推荐值一致。
- 生成 8 张多尺度推理带框图（`dataset/output/crop00*.png`），其中 6 张正确检出 1 人；4 张精选已复制到 `docs/screenshots/result_[1-4].png` 供 `Report.md` 引用。
- `Report.md` §6.1 / §6.4 / §七 / §九 替换为真实运行数值，不再是占位符。

### [0.2.0] — 2026-04-20

完整实现 F-1 ~ F-7 全链路脚本骨架，所有 `.py` 均通过 `ast.parse` 语法检查。端到端运行 / AUC ≥ 0.90 验证留待数据集就位后执行。

- `setup_dataset.py`：多镜像下载 INRIA（HTTP + FTP），自动检测 3 种布局（官方 / 官方嵌套 / HF `data_ped`），失败时打印人工下载指引。
- `extract_features.py`：Dalal-Triggs 基线 HOG（3780 维），正样本中心裁 64×128，负样本每图 10 个随机 patch，seed=42。
- `train.py`：LinearSVC 两轮训练 —— 首轮 + Hard Negative Mining（2 尺度滑窗、步长 16、单图 ≤ 40 FP）+ 重训；落盘 `models/svm_inria.pkl` 与 `reports/train_log.json`。
- `evaluate.py`：**直接复用用户提供的 `sklearn.metrics.roc_curve` 代码骨架**（PRD §4.5），附加 `savefig`、样本计数标注与 DET 曲线；输出 `docs/roc_curves/{roc,det}.png` 与 `reports/metrics.json`。
- `detect.py`：`cv2.HOGDescriptor.setSVMDetector(np.hstack([w, -b]))` 多尺度推理 + `cv2.groupRectangles` NMS + `#00A896` 青绿四角 corner markers（与 `detect_faces` 视觉统一）。
- `tune.py`：`C ∈ {1e-3, 1e-2, 1e-1, 1, 10}` 网格搜索，结果写入 `reports/tune_results.csv`，自动打印最优 `C`。
- `Report.md`：十章节学术报告骨架（目的 / 环境 / 数据集 / 四大原理 / 实现要点 / 结果 / 调优 / 对比 / 结论 / 参考），预留 ROC 图、DET 图与 4 张检测效果图的占位。

### [0.1.0] — 2026-04-20

- 初始化项目骨架：`CLAUDE.md`、`README.md`、`PRD.md`、`requirements.txt`、`.gitignore`
- 建立权威目录结构：`dataset/`、`models/`、`features/`、`docs/`、`reports/`
- 在 `CLAUDE.md` 锁定 HOG + SVM 基线参数（Dalal-Triggs 2005）与视觉基线（`#00A896` 青绿四角标记）
- 在 `PRD.md` 定义 F-1 ~ F-7 七条功能需求与验收标准
