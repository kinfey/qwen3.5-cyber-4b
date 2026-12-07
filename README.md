# Qwen3.5-Cyber-4B

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kinfey/qwen3.5-cyber-4b/blob/main/qwen3_5_cyber_4b_t4.ipynb)

使用 [Kaggle AI Agent Cybersecurity Dataset 2026](https://www.kaggle.com/datasets/chuneeb/ai-agent-cybersecurity-dataset-2026/data)，在 Google Colab **T4 16GB** 上对 `Qwen/Qwen3.5-4B` 做文本 **NF4 4-bit QLoRA + FP32 计算**。默认保存 `qwen3.5-cyber-4b-lora` adapter；完整 `qwen3.5-cyber-4b` FP16 权重另在高内存 CPU 上可选合并。

**这是训练工程，不是已经训练好的模型。** 仓库不包含权重或虚构指标；你在 Colab 运行完成后，Notebook 会保存真实训练结果、重载测试和模型权重。

## Colab 使用

1. 点击上方 **T4 新链接**，先「断开连接并删除运行时」获得干净会话，再选择 **T4 GPU**。不要使用之前安装了 FLA 的 A100 会话；Notebook 会检查 T4 和至少 14 GiB 可见显存。
2. 顺序运行全部单元，**不挂载 Google Drive，不执行 Google 授权握手**。默认保存至 Colab 本地 `/content/cyber-models/qwen3.5-cyber-4b-t4-qlora-fp32-v2/`，建议预留至少 17 GB 本地磁盘。安装依赖若遇到已加载旧版本，重启会话后从配置单元继续。
3. 训练后查看 `comparison.json`、`checkpoint_selection.json`、`export_report.json`；adapter 位于 `qwen3.5-cyber-4b-lora/`，同目录生成 `qwen3.5-cyber-4b-lora.zip`，包含 adapter、tokenizer、模型卡和汇总报告。可从 Colab 左侧「文件」面板下载 ZIP。默认 `EXPORT_MERGED=False`，不会把 adapter 目录称为完整模型。

### 本地成果与续训

`STORAGE` 默认是 `/content/cyber-models`，可改为当前 Colab 运行时可写的本地路径。配置单元已移除 Drive 挂载，因此不再触发之前的 `credential propagation was unsuccessful` 授权流程。

**`/content` 不是电脑本地硬盘，也不是永久存储。** 删除、重新分配或回收 Colab 运行时会清空文件；请先下载 ZIP。ZIP 不包含原始训练记录、预测文本或 optimizer checkpoint，也不包含可选的完整合并模型。若需要跨运行时续训，必须另行下载并恢复整个 `checkpoints/` 目录和匹配的配置／数据文件。

针对 T4 16GB，使用 NF4 + double quant、**FP32 计算**、**512 tokens**、micro-batch 1、梯度累计 16、LoRA rank 8、学习率 1e-4 和梯度 checkpointing。冻结的线性权重仍为 4-bit，不是把全部权重展开成 FP32。禁用 FP16/BF16/TF32 和 autocast，不安装 FLA/FlashAttention/causal-conv1d；明确使用 SDPA 和 Transformers 原生 PyTorch DeltaNet。相较旧 FP16 配置会更慢、占用更多激活显存，实际 T4 显存、吞吐和训练效果仍需在 Colab 验证；运行后 `training_memory.json` 会记录真实训练显存峰值。

旧配置已观察到 loss 有限但 FP16 反向梯度出现 NaN/Inf，因此 v2 改用 FP32 量化计算与训练，不直接删掉检查或用 `nan_to_num` 掩盖失败。`smoke_gradients.json` 记录冒烟阶段非有限梯度的参数名，训练时每次更新前再次检查，失败写入 `failed_gradients.json` 并阻止更新。新的 `RUN_NAME` 不复用旧精度的 checkpoint。请重新打开 Notebook，从配置、数据和模型加载单元起顺序执行；不要只重跑报错的 LoRA 单元，避免重复包裹 adapter。

默认先按任务轮询选取最多 **2048 条短样本、训练 1 epoch**，每 25 optimizer steps 验证／保存。长于 512 tokens 的记录整条丢弃并按任务报告，不截断真实回答；不宣称使用完整原始数据。`MAX_TRAIN_EXAMPLES=None` 可训练所有保留样本，但需要更多时间；改变此选项必须更改 `RUN_NAME`。

默认验证最多 32 条，生成测试每标签最多 10 条提示注入题加 8 条证据提取题，以降低首次运行开销。完整合并需 `EXPORT_MERGED=True`、至少 **20 GiB 可用 CPU RAM** 和约 8 GB 权重存储加临时空间；重新加载未量化基座在 CPU 上合并，绝不在 T4 上直接合并 NF4 权重。合并模型仅做短探针一致性检查，前面的性能指标对应 NF4 adapter。

旧 [A100 Notebook](https://colab.research.google.com/github/kinfey/qwen3.5-cyber-4b/blob/main/qwen3_5_cyber_4b_a100.ipynb) 保留其原配置；T4 请使用上方新链接。旧会话的运行输出及本地 IDE 设置不被覆盖，新运行目录不复用此前不同配置的 checkpoint。

原运行时和文件仍存活时，可按同样配置从 Notebook 配置单元起重跑，自动恢复最新本地 checkpoint。数据、依赖或训练参数变化时必须更改 `RUN_NAME`；新运行时没有旧文件时不能直接续训。

公开 Kaggle v1 下载通常不需 key；失败会停止。可手动下载原始 v1 ZIP，上传为 `/content/cyber-data/kaggle-v1.zip` 后继续。严格校验 v1 SHA256。不要把 Kaggle key、HF token 或训练原文提交到仓库。

## 数据与测试边界

该数据集是多张 CSV，不是现成的 agent 对话集。使用提示注入分类、CISA KEV/NVD 记录及防御／事件响应资料，转换为 **防御型 JSON 分类和证据提取**。不训练攻击操作步骤，不执行数据中指令，不生成虚构工具调用。基座是多模态模型，但这里仅微调／导出文本解码器，不能宣称保留视觉能力。

规范化文本去重、冲突标签删除，以及 CVE／共享实体连通分组后固定 80/10/10 切分，避免同一实体跨集合；不保证消除语义近重复。排除 master 重复表、enriched CVE 中可疑的 AI 归因与成功率、攻击配方及缺少 TLP 共享标记的 OTX。NVD keyword 命中不等于 AI 相关性；响应始终说明事实仅来自所给记录。

先测 NF4 基座，再按固定最多 32 条验证样本的 loss 选 checkpoint；保存并重载 adapter 后，在同一 held-out 短样本子集上比较分类 accuracy/precision/recall/F1、JSON 合法率、证据字段准确率、assistant-token perplexity、生成 token 数。生成测试最多每类 10 条提示注入题及 8 条证据提取题，**不是全部测试集，也不是外部 cyber benchmark**。字段复制任务不能证明开放式推理、自主工具使用或渗透测试能力；`benign` 只代表未标注注入，不代表内容安全。中文开放式防御回答需人工审查。

## 参考及归属

- [DataCamp：Fine-Tuning Qwen3](https://www.datacamp.com/tutorial/fine-tuning-qwen3)：LoRA/SFT 工作流；不照搬旧 Transformers/TRL 接口。
- [remix3030303/cyber-qwen3-8b-agent-lora](https://huggingface.co/remix3030303/cyber-qwen3-8b-agent-lora)：assistant-only loss、证据校准和实体隔离理念；其 Qwen3-8B adapter 不适用于 Qwen3.5-4B。
- [Qwen 官方模型](https://huggingface.co/Qwen/Qwen3.5-4B)：Apache-2.0，固定 revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`。
- 数据聚合作者 **Uneeb Zulfiqar / chuneeb**，Kaggle 标记 **CC BY 4.0**；本项目对记录进行过滤、JSON 转换及重新分割。各上游数据的许可需单独核实：S-Labs 标记 MIT；deepset 卡存在 Apache-2.0/CC BY 4.0 不一致元数据；另含 CISA KEV、NVD 与聚合作者整理的防御记录。聚合许可不自动覆盖第三方权利。

默认仅本地保存并生成 adapter ZIP，不自动上传或下载。可选 HF 上传使用 Colab Secrets 的 `HF_TOKEN`，默认私有仓库；公开或商业发布前请核实数据授权与模型表现。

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

本地 CPU 小模型验证不等同于真实 T4 NF4 微调。实际量化加载、显存峰值及训练必须在你的 Colab T4 会话执行。
