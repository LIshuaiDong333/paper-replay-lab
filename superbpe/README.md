# SuperBPE：一个 token 可以跨过几个英文单词？

Alisa Liu、Jonathan Hayase 等人在 COLM 2025 提出两阶段的分词训练方法。第一阶段让 BPE 在空格划定的边界内合并，学会常见子词；第二阶段放开空格边界，词表就能收下完整的高频词组。在本实验的例句里，普通 BPE 把 ` end of the day` 切成四个 token，SuperBPE 只用一个。两个分词器看到的原文完全相同。[论文 §2.3](https://arxiv.org/html/2503.13423v2#S2.SS3) · [作者项目页](https://superbpe.github.io/)

## 做了什么实验

直接运行作者公开的两份分词器。基础词表都含 200,000 项，SuperBPE 的阶段切换发生在 80,000 项。对三部英文小说和三篇 Python 教程原文逐段编码，以 UTF-8 字节统计篇幅。每段解码后都检查能否逐字还原，两个分词器使用相同的段落边界。普通 BPE 发布文件缺省的 ByteLevel 解码器仅在还原校验时补上。两组比较均未插入特殊标记，脚本还检查语料中实际使用的 ID 都落在 200,000 项基础词表内。[作者分词器](https://github.com/PythonNut/superbpe/tree/bbd09768fc28a875cef48e6bdd66e3a17454628e/tokenizer_json)

| 本次输入 | UTF-8 字节 | BPE token | SuperBPE token | 减少比例 |
| --- | ---: | ---: | ---: | ---: |
| 《爱玛》《爱丽丝漫游奇境》《白鲸》 | 2,274,456 | 571,866 | 398,976 | 30.23% |
| Python 教程的控制流、数据结构、异常三篇原始 RST | 89,840 | 24,431 | 18,554 | 24.06% |
| 合计 | 2,364,296 | 596,297 | 417,530 | **29.98%** |

减少比例为 `1 − SuperBPE token总数 / BPE token总数`。合并语料按 token 总数加权，每个 token 平均覆盖 **3.965 → 5.663** 个字节。小说占本次样本的大多数；只看 Python 教程，节省幅度比小说低约 6 个百分点。六份文档的独立计数和两句逐 token 示例保存在 [results.json](results.json) 中。

## 和论文的数字怎样对照

论文在 OLMo 预训练语料的留出集上，报告 200k 词表下普通 BPE 与 SuperBPE 的编码效率约为 **4.45 和 6.63 字节/token**。本实验用作者词表在另一组可下载文本上验证编码效率的变化方向。语域、格式与文本边界都会改变数值。语言模型的推理延迟、MMLU 成绩及预训练效果需要单独的模型实验。[论文图 1、图 2](https://arxiv.org/html/2503.13423v2#S2.SS3)

## 自己复现

在本目录用 Python 3.10+ 运行。首次运行下载固定版本的分词器和输入语料，后续可从校验通过的本地缓存离线重跑。

```sh
python -m pip install -r requirements.txt
python reproduce.py --out my-results.json
python -m unittest -v test_reproduce
```

每个输入的不可变版本地址和 SHA-256 位于 [assets.json](assets.json)。小说来自 NLTK 的 Gutenberg 语料包，教程来自 CPython 3.13.0 源码。仓库保存汇总值及本项目自拟的短例句。可用 `--cache DIRECTORY` 指定下载位置，或设置不同输出文件比较重复运行结果。
