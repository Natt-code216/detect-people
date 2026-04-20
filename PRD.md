# PRD — 实验6 行人检测（HOG + SVM on INRIA）

| 字段 | 值 |
|---|---|
| 文档版本 | v0.1.0 |
| 起草日期 | 2026-04-20 |
| 作者 | Silas（silasfebriyanti660@gmail.com）+ Claude Code |
| 交付截止 | 2026-04-20 23:59（作业作答时间） |
| 状态 | ✅ 骨架定稿，进入 Phase 2 开发 |

---

## 1. 背景与目标

### 1.1 背景

计算机视觉课程「实验6 行人检测」，100 分一题简答题。题目原文：

1. 在数据集 **INRIADATA** 上，使用 **HOG+SVM** 实现行人检测。
2. **模型参数调优**，提升检测效果。
3. **画出 ROC 曲线**。

用户已提供 `sklearn.metrics.roc_curve` 的参考代码骨架（见本文档 §4.5）。

### 1.2 目标

- **主目标**：复现 Dalal & Triggs (CVPR 2005) 的 HOG + 线性 SVM 行人检测算法，在 INRIA Test 集上 **窗口级 AUC ≥ 0.90**。
- **次目标**：通过 Hard Negative Mining 和超参网格搜索，观察并记录 AUC / miss-rate / FPPW 随参数变化的趋势，形成学术报告。
- **工程目标**：项目结构、代码风格、视觉基线与同系列 `detect_faces` 保持一致，便于批改者一眼看穿整套作业的工程素养。

### 1.3 非目标

- ❌ 不追求 SOTA；不引入任何深度学习框架。
- ❌ 不实现实时视频流检测（静态图即可）。
- ❌ 不做跨数据集泛化测试。

---

## 2. 干系人

| 角色 | 关注点 |
|---|---|
| 任课教师 | 是否正确实现 HOG+SVM、是否有调优、ROC 曲线是否合理 |
| 自评（提交人） | 代码可复现、报告完整、版本可追溯 |
| Claude Code（AI 协作者） | 严守 `CLAUDE.md` 规范，不偏离 HOG+SVM 路线 |

---

## 3. 用户故事

| # | As a | I want | So that |
|---|---|---|---|
| US-1 | 任课教师 | 克隆仓库后一条 `pip install` + 一串 `python *.py` 就能跑完整管线 | 无需在我的机器上调路径/装大型深度学习库 |
| US-2 | 提交人 | ROC 曲线图和带框结果图自动保存到固定位置 | 写报告时直接引用，不用截屏 |
| US-3 | 提交人 | `tune.py` 一次性输出 CSV 调优日志 | 报告"调优效果"章节有硬数据支撑 |
| US-4 | 后续迭代者 | 所有 HOG/SVM 超参集中在一处可改 | 换配置不必翻 4 个脚本 |

---

## 4. 功能需求

### F-1 数据集准备（`setup_dataset.py`）

- **输入**：无（从网络拉取）。
- **行为**：
  1. 按优先级尝试镜像：GitHub → HuggingFace → Kaggle → 打印手动下载指引。
  2. 下载后校验 SHA256（或至少 size > 100 MB）。
  3. 解压到 `dataset/INRIADATA/{Train,Test}/{pos,neg}/`。
  4. 打印最终文件数统计。
- **验收**：`Train/pos/*.png` ≥ 614，`Train/neg/*.png` ≥ 1218，`Test/pos/*.png` ≥ 288，`Test/neg/*.png` ≥ 453。

### F-2 HOG 特征抽取（`extract_features.py`）

- **输入**：`dataset/INRIADATA/`。
- **行为**：
  1. 正样本：96×160 原图中心裁切出 64×128，HOG 抽特征（`orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2), block_norm='L2-Hys'`）。
  2. 负样本：从每张负图随机采样 10 个 64×128 patch（`random.seed(42)`）。
  3. 输出 `features/X_train.npy`、`y_train.npy`、`X_test.npy`、`y_test.npy`。
- **验收**：`X_train.shape[0]` ≈ 614 + 12180 = 12794；`X_train.shape[1]` = 3780（HOG 输出维度）。

### F-3 SVM 训练（`train.py`）

- **输入**：`features/*.npy`。
- **行为**：
  1. 第一轮：`LinearSVC(C=0.01, max_iter=10000)` 训练。
  2. **Hard Negative Mining**：在 Train/neg 图上多尺度滑窗，把 `decision_function > 0` 的误检裁出 64×128 送 HOG 入训练集。
  3. 第二轮：重训 `LinearSVC`。
  4. `joblib.dump(svm, 'models/svm_inria.pkl')`。
- **验收**：模型文件生成；打印首轮 / 二轮在 Test 上的准确率差值（期望二轮 ↑）。

### F-4 推理管线（`detect.py`）

- **输入**：`models/svm_inria.pkl` + `dataset/INRIADATA/Test/pos/*.png`（或用户自备图）。
- **行为**：
  1. 构造 `cv2.HOGDescriptor` 并 `setSVMDetector(np.hstack([svm.coef_.ravel(), svm.intercept_]))`。
  2. `detectMultiScale(winStride=(8,8), padding=(16,16), scale=1.05)`。
  3. `cv2.groupRectangles(rects, groupThreshold=2, eps=0.2)` 做 NMS。
  4. 用 **青绿四角 corner markers** 绘框（`#00A896` / 2 px / 四角 22% 长度）。
  5. 写到 `dataset/output/<原文件名>`。
- **验收**：≥ 5 张带框结果图保存，控制台打印每张图检出数量与总和。

### F-5 评估（`evaluate.py`）

- **输入**：`models/svm_inria.pkl` + `features/X_test.npy`、`y_test.npy`。
- **行为**：
  1. `y_scores = svm.decision_function(X_test)`
  2. `fpr, tpr, thresholds = roc_curve(y_test, y_scores)`
  3. `roc_auc = auc(fpr, tpr)`
  4. 绘制 ROC 曲线（橙色 + 对角线参考），保存 `docs/roc_curves/roc.png`。
  5. 同时输出 precision / recall / F1（阈值 = 0）。
  6. 写 `reports/metrics.json`。
- **验收**：`roc.png` 存在；`roc_auc ≥ 0.90`；`metrics.json` 字段齐全。
- **关键复用**：直接复用用户在对话中提供的 `sklearn.metrics.roc_curve` 代码骨架（见 §4.5），不重新造轮子。

### F-6 超参调优（`tune.py`）

- **输入**：`features/*.npy`。
- **行为**：`GridSearchCV` 或手动网格。
- **搜索空间**：
  - `C ∈ {1e-3, 1e-2, 1e-1, 1}`
  - `pixels_per_cell ∈ {(6,6), (8,8)}`（需要重新抽特征，作为二级循环）
- **输出**：`reports/tune_results.csv`（列：`C, cell, train_acc, test_auc, time_s`）。
- **验收**：CSV ≥ 8 行；在 README Changelog 标注最佳组合。

### F-7 学术报告（`Report.md`）

- **章节**：
  1. 引言（任务定义 + Dalal-Triggs 贡献）
  2. HOG 原理（梯度→cell 直方图→block 归一化→descriptor）
  3. SVM 原理（线性可分/软间隔/决策函数）
  4. Hard Negative Mining 流程
  5. 多尺度滑窗 + NMS
  6. 实验结果（嵌入 `roc.png` + ≥ 4 张 `dataset/output/` 图）
  7. 调优分析（引 `tune_results.csv` 做表格）
  8. 结论与不足
- **验收**：≥ 5 张图；对齐 CLAUDE §6 自检清单。

---

## 4.5 参考代码骨架（用户在对话中提供）

本 PRD 将下述片段作为 `evaluate.py` 的 ROC 章节**权威实现骨架**，变量命名保持一致：

```python
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# svm_model: 训练好的 LinearSVC；X_test / y_test 来自 features/
y_scores = svm_model.decision_function(X_test)

fpr, tpr, thresholds = roc_curve(y_test, y_scores)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2,
         label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")
plt.show()
```

实现时在此基础上补：① `plt.savefig('docs/roc_curves/roc.png', dpi=150)`；② `plt.xlim/ylim` 收到 `[0, 1.05]`；③ 在图例中加上样本数量与阈值信息。

---

## 5. 非功能需求

| # | 要求 | 度量 |
|---|---|---|
| NF-1 | 可复现 | `np.random.seed(42)` + `random.seed(42)`，两次运行指标一致 |
| NF-2 | Windows 原生可跑 | 所有脚本在 Windows 11 + Git Bash 环境 exit code 0 |
| NF-3 | 单张推理延迟 | `< 3 秒 / 张（1024×768 图，1.05 金字塔）` |
| NF-4 | 模型体积 | `models/svm_inria.pkl < 1 MB` |
| NF-5 | 评估指标 | 窗口级 AUC ≥ 0.90；miss-rate @ 10⁻⁴ FPPW 报告出来即可，无硬约束 |
| NF-6 | 中文路径兼容 | 所有图像 IO 用 `np.fromfile` / `cv2.imencode + tofile` |

---

## 6. 验收标准

与 `CLAUDE.md §6` 同步：

1. `models/svm_inria.pkl` 已生成（> 10 KB）
2. `docs/roc_curves/roc.png` 已生成且 AUC ≥ 0.90
3. `dataset/output/` ≥ 5 张带框结果图
4. `reports/metrics.json` 字段 `{auc, precision, recall, f1}` 齐全
5. `reports/tune_results.csv` ≥ 8 行
6. `Report.md` 覆盖 5 大章节 + 嵌 ≥ 5 张图
7. `README.md` Changelog 追加当次版本

---

## 7. 里程碑

| 版本 | 日期 | 产物 |
|---|---|---|
| v0.1.0 | 2026-04-20 | 骨架（CLAUDE/README/PRD/requirements/.gitignore） |
| v0.2.0 | + ½ 日 | `setup_dataset.py` + 数据集落地 |
| v0.3.0 | + 1 日 | `extract_features.py` + `train.py`（首轮） |
| v0.4.0 | + 1 日 | `train.py` 补齐 Hard Negative Mining + `detect.py` |
| v0.5.0 | + ½ 日 | `evaluate.py`（含 ROC）+ `reports/metrics.json` |
| v0.6.0 | + ½ 日 | `tune.py` + `reports/tune_results.csv` |
| v0.7.0 | + 1 日 | `Report.md` 终稿 |

（作业截止 2026-04-20 23:59，以上时间规划仅为理想节奏，实际按用户节拍推进。）

---

## 8. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| INRIA 官方镜像下线 | 无法起步 | `setup_dataset.py` 多源回退 + 手动下载兜底提示 |
| Windows 中文路径解码失败 | `cv2.imread` 返回 None | 统一用 `np.fromfile + cv2.imdecode` |
| Hard Negative Mining 爆内存 | OOM | 分批采样，每张负图上限 100 个误检 |
| AUC 达不到 0.90 | 验收不通过 | 先查 HOG 参数是否对齐 Dalal-Triggs 基线；其次查负样本采样是否足够；最后才动 `C` |
| INRIA 版权 | 不得商用重分发 | 本项目只下载使用，不在仓库中提交原始数据；`.gitignore` 已排除 |

---

## 9. 开放问题

- [ ] 是否需要补充 **DET 曲线**（miss-rate vs FPPW）？→ INRIA 传统评估协议推荐；Phase 5 决定。
- [ ] `tune.py` 是否展开第二维 `pixels_per_cell`？需重新抽特征，耗时 × 2。→ 默认**只调 C**，若时间充裕再加。
- [ ] `Report.md` 用中文还是中英混排？→ 默认中文（对齐 `detect_faces/Report.md` 风格）。
