# Paper Replay Lab · 论文复现实验室

**[打开中文交互讲解](https://lishuaidong333.github.io/paper-replay-lab/)** · [研究项目索引](https://github.com/LIshuaiDong333)

从一个容易检查的问题开始：同一张专业软件截图，多看几个局部，能纠正多少次点击，又会让多少次原本正确的点击失分？这里的四个实验都提供同样的阅读路径：先看论文提出的问题，再看可执行的方法，最后核对实测数值和适用范围。

![MVP 多视角定位实验的交互讲解、命中率和改判记录。](preview.png)

| 论文 | 我们实际运行了什么 | 可核对的结果 |
| --- | --- | --- |
| [MVP · CVPR 2026](gui-grounding/README.md) | 用作者发布的 Qwen3-VL-8B 逐视角坐标独立重建聚类与投票，逐条对照最终点击。 | 1,584 条记录中，216 次由错变对，52 次由对变错。全图命中率 **54.67%**，融合后 **65.03%**。 |
| [DynaMath · ICLR 2025](reasoning-eval/README.md) | 从 14 个模型的 70,140 条逐变体判分，重算平均正确率、十个变体全对率及二者的比值。 | GPT-4o 平均正确率 **63.33%**，同一母题十种变体全对率 **34.73%**。 |
| [Differential Transformer · ICLR 2025](differential-attention/README.md) | 另写多头差分注意力，在 CPU 上与作者实现对照前向和梯度，再训练一个小型受控检索任务。 | 15 组 FP32 对照的前向最大绝对误差为 **4.47 × 10⁻⁷**。 |
| [SuperBPE · COLM 2025](superbpe/README.md) | 在同一批小说和技术文本上运行两套作者发布的 200k 基础词表，并逐段验证解码能还原原文。 | 同样的 **2,364,296 字节**，普通 BPE 用 **596,297** 个 token，SuperBPE 用 **417,530** 个，减少 **29.98%**。 |

## 两处值得追问的差异

MVP 的 1,584 个最终坐标和命中标签都能逐条重建；发布文件算出的 **65.03%** 与论文表 1 的 **65.3%** 仍有距离。按图片、指令和目标框去掉三条重复记录后得到 **65.09%**。去重解释不了全部差异。[逐条重建与分母说明](gui-grounding/README.md)

DynaMath 把 501 道母题各变换十次。如果同一模型常在难题的某些变体上失误，平均答对一道题的概率就会明显高于十个变体全部答对的概率。公开判分与论文三个汇总指标的 **42 个一位小数单元格中有 21 个一致**，其余最大差异为 **0.4 个百分点**。重算使用已发布的逐题判分，未重新生成模型答案。[按模型查看结果](reasoning-eval/README.md)

## 原创扩展 · 失败优先的变体抽查

如果每道母题最多抽查三个变体，先测其他模型容易错的变体，会不会更早发现问题？在 14 个模型与 501 道母题的配对记录中，完整十个变体确认了 5,856 个不稳定的“模型–母题”组合。发表顺序用 12,266 次目标判分检出 5,162 个。利用其余模型已有的同题判分排序，用 11,313 次检出 5,366 个。页面可以调整预算、选择模型，并展开检出提前或推迟的具体母题。[打开抽查实验](https://lishuaidong333.github.io/paper-replay-lab/#variant-audit) · [实验设计](reasoning-eval/README.md#variant-audit)

## 运行

在仓库根目录用 Python 3.10+ 运行。MVP 和 DynaMath 仅依赖标准库，首次运行需要联网获取固定版本的作者数据。每个命令生成独立报告并与仓库保存的 JSON 比较。

```sh
python replay.py mvp
python replay.py dynamath
python replay.py audit
```

在独立的 Python 环境中安装另外两个实验的依赖，即可运行全部四项。下载 CPU 版本的 PyTorch 足以运行本仓库的算子对照。

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r superbpe/requirements.txt
python replay.py all
```

新结果默认保存在 `replays/`。参数 `--out-dir` 可指定输出目录，`--cache` 可指定缓存位置。使用不同的 PyTorch 构建时，运行环境字段和浮点误差可能变化。各篇说明给出了数据版本、校验方法、测试和实验边界。网页直接读取四份实测 JSON；本地预览可运行 `python -m http.server 8000 --bind 127.0.0.1` 后打开 `http://127.0.0.1:8000/`。

## 原论文

- [MVP: Multiple View Prediction Improves GUI Grounding · CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_MVP_Multiple_View_Prediction_Improves_GUI_Grounding_CVPR_2026_paper.html)
- [DynaMath: A Dynamic Visual Benchmark for Evaluating Mathematical Reasoning Robustness of Vision Language Models · ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/78b248ea6f627431bba5029d92be8a3d-Abstract-Conference.html)
- [Differential Transformer · ICLR 2025](https://openreview.net/forum?id=OvoCm1gGhN)
- [SuperBPE: Space Travel for Language Models · COLM 2025](https://superbpe.github.io/)
