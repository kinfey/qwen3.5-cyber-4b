# Qwen3.5-Cyber-4B

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kinfey/qwen3.5-cyber-4b/blob/main/qwen3_5_cyber_4b_a100.ipynb)

使用 [Kaggle AI Agent Cybersecurity Dataset 2026](https://www.kaggle.com/datasets/chuneeb/ai-agent-cybersecurity-dataset-2026/data)，在 Google Colab **A100 40GB / 80GB** 上对 `Qwen/Qwen3.5-4B` 做文本 BF16 LoRA SFT，导出 adapter 与完整合并文本模型 `qwen3.5-cyber-4b`。

**这是训练工程，不是已经训练好的模型。** 仓库不包含权重或虚构指标；你在 Colab 运行完成后，Notebook 会保存真实训练结果、重载测试和模型权重。

## Colab 使用

1. 点击上方按钮，在「运行时 → 更改运行时类型」选择 **A100 GPU**，建议高内存。支持 `NVIDIA A100-SXM4-40GB` 及 A100 80GB，检查至少 38 GiB 可见显存；A100 是否可用取决于 Google 账户、计划、区域及额度。
2. 顺序运行全部单元；授权 Google Drive 挂载。默认保存至 `MyDrive/cyber-models/qwen3.5-cyber-4b-a100-v1/`，建议至少预留 40 GB。安装依赖若遇到已加载旧版本，重启会话后从配置单元继续。
3. 训练后查看 `comparison.json`、`checkpoint_selection.json`、`export_report.json`；权重位于 `qwen3.5-cyber-4b/`，adapter 位于 `qwen3.5-cyber-4b-lora/`。只有合并模型重载校验通过，`merged_verified` 才为 `true`。

针对 A100 40GB，默认 2 epochs、**1536 tokens**、micro-batch 1、梯度累计 8、LoRA rank 16、学习率 1e-4，保留 BF16、梯度 checkpointing、SDPA + FLA 以控制显存。不需要 NF4/bitsandbytes，也不是全参数微调。1536 tokens 覆盖已检查的 v1 样本；超长样本整条丢弃并记录，不截断回答。实际 A100 训练显存和效果仍需在 Colab 执行验证。

请从上方新链接重新打开 Notebook，避免继续执行已缓存的旧 GPU 检查单元。旧文件名入口也已同步为 A100 配置，保留以兼容之前的 Colab 链接；新的运行目录不复用此前不同配置的 checkpoint。

断线后按同样配置从 Notebook 配置单元起重跑，自动恢复最新 checkpoint。数据、依赖或训练参数变化时必须更改 `RUN_NAME`。Google Drive 不保证写入过程不被断线打断。

公开 Kaggle v1 下载通常不需 key；失败会停止。可手动下载原始 v1 ZIP，上传为 `/content/cyber-data/kaggle-v1.zip` 后继续。严格校验 v1 SHA256。不要把 Kaggle key、HF token 或训练原文提交到仓库。

## 数据与测试边界

该数据集是多张 CSV，不是现成的 agent 对话集。使用提示注入分类、CISA KEV/NVD 记录及防御／事件响应资料，转换为 **防御型 JSON 分类和证据提取**。不训练攻击操作步骤，不执行数据中指令，不生成虚构工具调用。基座是多模态模型，但这里仅微调／导出文本解码器，不能宣称保留视觉能力。

规范化文本去重、冲突标签删除，以及 CVE／共享实体连通分组后固定 80/10/10 切分，避免同一实体跨集合；不保证消除语义近重复。排除 master 重复表、enriched CVE 中可疑的 AI 归因与成功率、攻击配方及缺少 TLP 共享标记的 OTX。NVD keyword 命中不等于 AI 相关性；响应始终说明事实仅来自所给记录。

先测基座，再按固定最多 256 条验证样本的 loss 选 checkpoint；保存并重载 adapter 后，在同一 held-out 测试子集上比较分类 accuracy/precision/recall/F1、JSON 合法率、证据字段准确率、assistant-token perplexity、生成 token 数。生成测试最多每类 100 条提示注入题及 32 条证据提取题，**不是全部测试集，也不是外部 cyber benchmark**。字段复制任务不能证明开放式推理、自主工具使用或渗透测试能力；`benign` 只代表未标注注入，不代表内容安全。中文开放式防御回答需人工审查。

## 参考及归属

- [DataCamp：Fine-Tuning Qwen3](https://www.datacamp.com/tutorial/fine-tuning-qwen3)：LoRA/SFT 工作流；不照搬旧 Transformers/TRL 接口。
- [remix3030303/cyber-qwen3-8b-agent-lora](https://huggingface.co/remix3030303/cyber-qwen3-8b-agent-lora)：assistant-only loss、证据校准和实体隔离理念；其 Qwen3-8B adapter 不适用于 Qwen3.5-4B。
- [Qwen 官方模型](https://huggingface.co/Qwen/Qwen3.5-4B)：Apache-2.0，固定 revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`。
- 数据聚合作者 **Uneeb Zulfiqar / chuneeb**，Kaggle 标记 **CC BY 4.0**；本项目对记录进行过滤、JSON 转换及重新分割。各上游数据的许可需单独核实：S-Labs 标记 MIT；deepset 卡存在 Apache-2.0/CC BY 4.0 不一致元数据；另含 CISA KEV、NVD 与聚合作者整理的防御记录。聚合许可不自动覆盖第三方权利。

默认仅 Google Drive 保存。可选 HF 上传使用 Colab Secrets 的 `HF_TOKEN`，默认私有仓库；公开或商业发布前请核实数据授权与模型表现。

## 本地复现

Notebook 自包含，打开即可运行；`build_notebook.py` 将可测试的两个 helper 模块嵌入 Notebook。

```bash
python3 cyber_data.py data/kaggle-v1.zip --output data/prepared
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m unittest discover -s tests -v
python3 build_notebook.py
.venv/bin/python -m ruff check .
```

本地 CPU 小模型验证不等同于真实 A100 全量微调。实际训练与测试必须在你的 Colab A100 会话执行。
