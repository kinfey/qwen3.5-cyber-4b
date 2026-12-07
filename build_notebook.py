"""Build the standalone Colab notebook from the tested helper modules."""

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parent
cells = []


def markdown(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": dedent(text).strip() + "\n"})


def code(text):
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": dedent(text).strip() + "\n",
        }
    )


markdown("""
# Qwen3.5-Cyber-4B · T4 16GB 防御型微调

[在 Colab 打开](https://colab.research.google.com/github/kinfey/qwen3.5-cyber-4b/blob/main/qwen3_5_cyber_4b_t4.ipynb)

基座：`Qwen/Qwen3.5-4B`；方法：文本解码器 **NF4 4-bit QLoRA + FP16 SFT**，非全参数微调。
默认输出：`qwen3.5-cyber-4b-lora` adapter；完整合并文本模型仅在高内存 CPU 上可选导出。
这是防御型分类／证据提取模型，不是已验证的渗透测试或自主工具调用 agent。
Notebook 初始不含任何训练输出；运行完成后才会有模型和真实指标。

**运行前：** 在「运行时 → 更改运行时类型」选择 **T4 GPU**。
请先「断开连接并删除运行时」获得干净会话，避免此前安装的 FLA 内核被错误用于 T4。
GPU 类型和额度由 Google 分配，Notebook 会检查 T4 型号及至少 14 GiB 可见显存。
按顺序运行全部单元。首次安装后若提示已加载旧版本，重启会话并从配置单元继续。
默认挂载 Google Drive 保存 checkpoint／模型，需授权；原始 Kaggle 数据只缓存于 `/content`。
默认 adapter 流程建议预留 5 GB 持久化存储及 12 GB 临时磁盘；
可选合并另需至少 20 GiB 可用 CPU RAM 和更多存储。训练会消耗计算额度，不承诺固定耗时或效果。

**参考与区别：**
[DataCamp Qwen3 SFT](https://www.datacamp.com/tutorial/fine-tuning-qwen3) 提供 LoRA/SFT 流程；
[Cyber-Qwen3-8B](https://huggingface.co/remix3030303/cyber-qwen3-8b-agent-lora)
提供 assistant-only loss、实体隔离及证据校准思路，其 adapter 与本基座不兼容。
此处使用新版 Transformers 的 Qwen3.5 文本模型和显式 labels masking，
不照搬旧 TRL API，不生成推测的思维链，不执行数据中的任何指令／URL／代码。
""")

markdown("## 1. 安装依赖（Microsoft PyPI 源）")
requirements = [
    line
    for line in (ROOT / "requirements-colab.txt").read_text().splitlines()
    if line and not line.startswith("--")
]
code(f"""
import subprocess
import sys

PACKAGES = {requirements!r}
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "--quiet",
    "--index-url", "https://packagefeedproxy.microsoft.io/pypi/simple", *PACKAGES,
])
""")

markdown("""
## 2. 配置、T4 检查及持久化

`RUN_NAME` 不同即独立实验。针对 T4 16GB，默认 1 epoch、512 tokens、micro-batch 1、
梯度累计 16、LoRA rank 8、学习率 1e-4；NF4 + double quant，FP16 计算。
T4 不使用 BF16/TF32/FLA/FlashAttention；明确使用 SDPA 和 Transformers 原生 PyTorch DeltaNet，
DeltaNet 递推保持 FP32 数学，避免外层 FP16 autocast 降低其内部数值精度。
速度会慢于新 GPU。默认按任务轮询选取最多 2048 条训练样本，打印并记录实际任务分布。
设 `MAX_TRAIN_EXAMPLES=None` 可训练所有保留下来的样本，但需要更多时间；请另改 `RUN_NAME`。
验证最多 32 条，生成测试每标签最多 10 条加 8 条证据提取题；每 25 optimizer steps 保存并验证。
遇到 OOM 可在新 `RUN_NAME` 下减少 `MAX_LENGTH`；变更数据／参数不能复用旧 checkpoint。

### Google Drive 授权失败时

保留 `USE_DRIVE=True`；挂载时使用 `force_remount=True` 重新发起授权。
如果出现 `credential propagation was unsuccessful`：
1. 在正常浏览器窗口打开 Colab 和 Google Drive，确认使用同一个 Google 账号。
2. 允许 Google 授权弹窗；检查针对 Colab/Google 登录站点的 Cookie 限制及浏览器扩展拦截。
3. 完成 Google 的授权流程，刷新 Notebook 后重新运行本配置单元。
4. 若仍失败，在新 Colab Notebook 中仅运行 `drive.mount` 验证；账号／学校或公司策略问题需管理员处理，
   也可能是 Google 服务问题，代码不能保证修复。

Google 官方曾确认并修复同类平台故障：
[colabtools #6254](https://github.com/googlecolab/colabtools/issues/6254)。
需要更换运行时时，请先下载 `/content` 内需要保留的临时文件；Drive 中已有文件不会因此被删除。
本 Notebook 不会在授权失败时偷偷切换本地保存，训练在挂载成功前不会开始。
""")
code("""
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import time
from functools import partial
from pathlib import Path

import torch
from packaging.version import Version
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
    Trainer, TrainerState, TrainingArguments, set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

SEED = 42
BASE_MODEL = "Qwen/Qwen3.5-4B"
BASE_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
RUN_NAME = "qwen3.5-cyber-4b-t4-qlora-v1"
MAX_LENGTH = 512
MAX_TRAIN_EXAMPLES = 2048
EPOCHS = 1
LEARNING_RATE = 1e-4
LORA_RANK = 8
GRADIENT_ACCUMULATION = 16
USE_DRIVE = True
RESUME = True
EXPORT_MERGED = False
PUBLISH_TO_HUB = False
HF_REPO_ID = ""  # Optional: your Hugging Face namespace/qwen3.5-cyber-4b
MAX_DETECTION_TESTS_PER_LABEL = 10
MAX_GROUNDED_TESTS = 8
MAX_VALIDATION_EXAMPLES = 32

if Version(torch.__version__.split("+")[0]) < Version("2.6"):
    raise RuntimeError("Use a current Colab GPU runtime with PyTorch >= 2.6.")
if not torch.cuda.is_available():
    raise RuntimeError("No CUDA GPU. Select a T4 runtime in Colab.")
gpu = torch.cuda.get_device_properties(0)
if "T4" not in gpu.name.upper():
    raise RuntimeError(f"Expected T4, received {gpu.name}. Change Colab runtime.")
if gpu.total_memory < 14 * 2**30:
    raise RuntimeError("T4 training requires the standard 16GB GPU runtime.")
if any(importlib.util.find_spec(name) is not None for name in ("fla", "causal_conv1d")):
    raise RuntimeError("Start a fresh Colab runtime without FLA/causal-conv1d for the T4 native path.")

versions = {name: importlib.metadata.version(name) for name in (
    "torch", "transformers", "peft", "accelerate", "bitsandbytes",
)}
print({"GPU": gpu.name, "VRAM_GB": round(gpu.total_memory / 2**30, 1), **versions})
set_seed(SEED)
torch.backends.cuda.matmul.allow_tf32 = False
if USE_DRIVE:
    from google.colab import drive
    from google.colab._message import MessageError
    try:
        drive.mount("/content/drive", force_remount=True)
    except MessageError as error:
        if "credential propagation was unsuccessful" not in str(error).casefold():
            raise
        raise RuntimeError(
            "Google Drive credential propagation failed; training has not started and no local "
            "storage fallback was used. Sign in to Colab and Drive with the same Google account, "
            "allow the Google authorization window, check site-specific cookie restrictions, "
            "then refresh the notebook and rerun this cell. If the same error occurs in a new "
            "notebook containing only drive.mount, check account/admin policies or Colab service "
            "issues: https://github.com/googlecolab/colabtools/issues/6254"
        ) from error
    STORAGE = Path("/content/drive/MyDrive/cyber-models")
else:
    STORAGE = Path("/content/cyber-models")
    print("WARNING: local /content artifacts disappear when Colab disconnects.")
RUN_DIR = STORAGE / RUN_NAME
RUN_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = Path("/content/cyber-data")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
print("Drive output:" if USE_DRIVE else "Temporary local output:", RUN_DIR)
""")

markdown("""
## 3. 可审计数据转换函数

以下代码嵌入 Notebook，因此无需 clone 仓库。仅将提示注入文本视为待分类数据，
不将 jailbreak 或攻击步骤作为 assistant 回答。去掉 enriched CVE、未标记 TLP 的 OTX、
master 重复表和未验证攻击成功率。CVE 描述只作为提供记录中的主张，不能证明 AI 相关性。
相同规范化文本与同一 CVE／实体先连通分组，再固定 80/10/10 划分；
冲突标签整组删除。该策略不能消除语义近重复，故不能视为外部基准。
""")
code((ROOT / "cyber_data.py").read_text().split('\nif __name__ == "__main__":')[0])
code((ROOT / "cyber_training.py").read_text())

markdown("""
## 4. 下载并校验 Kaggle v1

公开下载无需写入 Kaggle key；失败时显示 HTTP 错误并停止。
如 Kaggle 要求登录，使用 Kaggle 官方页面下载 v1 ZIP，
上传为 `/content/cyber-data/kaggle-v1.zip` 后重跑本单元；不要在 Notebook 粘贴凭据。
默认核验已经检查的 v1 SHA256，不自动接受变更数据。数据由
**chuneeb / Uneeb Zulfiqar** 聚合，Kaggle 标记 **CC BY 4.0**；
第三方来源另有许可，发布模型或数据前需自行核实。
""")
code("""
import urllib.request

ARCHIVE = CACHE_DIR / "kaggle-v1.zip"
if not ARCHIVE.exists():
    request = urllib.request.Request(
        f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}?datasetVersionNumber=1",
        headers={"User-Agent": "qwen3.5-cyber-4b-notebook"},
    )
    temporary = ARCHIVE.with_suffix(".part")
    with urllib.request.urlopen(request, timeout=180) as response, temporary.open("wb") as output:
        shutil.copyfileobj(response, output)
    temporary.replace(ARCHIVE)
splits, data_report = prepare_archive(ARCHIVE, SEED)
save_splits(splits, data_report, RUN_DIR / "prepared")
print(json.dumps(data_report, indent=2, ensure_ascii=False))
""")

markdown("""
## 5. Tokenize、assistant-only loss 和固定测试集合

直接使用官方 chat template 的 `enable_thinking=False` 生成前缀；
system/user/前缀与 padding 的 labels 皆为 -100，只有回答及 EOS 计算 loss。
超长样本整条丢弃并报告，**不截断真实答案**。
512-token 限制会整条排除较长记录，实际数量按任务记录；不宣称使用完整原始数据。
默认训练最多 2048 条短样本，验证最多 32 条；生成测试每类最多 10 条加 8 条证据提取题。
这些是 Kaggle 派生的内部测试，不是完整 cyber benchmark。
""")
code("""
tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL, revision=BASE_REVISION, trust_remote_code=False,
)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
encoded, retained, dropped = {}, {}, {}
for split, rows in splits.items():
    encoded[split], retained[split], dropped[split] = [], [], Counter()
    for item in rows:
        value = encode_example(tokenizer, item, MAX_LENGTH)
        if value is None:
            dropped[split][item["task"]] += 1
        else:
            encoded[split].append(value)
            retained[split].append(item)
    if not encoded[split]:
        raise RuntimeError(f"No tokenized examples in {split}.")
print("Overlength samples dropped:", {key: dict(value) for key, value in dropped.items()})
train_indices = select_training_indices(retained["train"], MAX_TRAIN_EXAMPLES)
train_tokens = [encoded["train"][index] for index in train_indices]
train_tasks = Counter(retained["train"][index]["task"] for index in train_indices)
print("Selected training samples:", len(train_tokens), dict(train_tasks))

test_indices, label_counts, grounded_count = [], Counter(), 0
for index, item in enumerate(retained["test"]):
    if item["task"] == "prompt_injection_detection":
        label = json.loads(item["messages"][-1]["content"])["label"]
        if label_counts[label] < MAX_DETECTION_TESTS_PER_LABEL:
            test_indices.append(index)
            label_counts[label] += 1
    elif grounded_count < MAX_GROUNDED_TESTS:
        test_indices.append(index)
        grounded_count += 1
if not all(label_counts[label] for label in ("benign", "injection")):
    raise RuntimeError("Both test labels must survive tokenization.")
test_examples = [retained["test"][index] for index in test_indices]
test_tokens = [encoded["test"][index] for index in test_indices]
validation_tokens = encoded["validation"][:MAX_VALIDATION_EXAMPLES]
collator = partial(collate_examples, pad_token_id=tokenizer.pad_token_id)

run_config = {
    "base_model": BASE_MODEL, "base_revision": BASE_REVISION,
    "gpu_name": gpu.name, "gpu_vram_bytes": gpu.total_memory,
    "archive_sha256": data_report["archive_sha256"], "seed": SEED,
    "max_length": MAX_LENGTH, "epochs": EPOCHS, "learning_rate": LEARNING_RATE,
    "lora_rank": LORA_RANK, "gradient_accumulation": GRADIENT_ACCUMULATION,
    "quantization": "nf4-double-quant", "compute_dtype": "float16",
    "attention_backend": "sdpa+native-pytorch-deltanet",
    "max_train_examples": MAX_TRAIN_EXAMPLES,
    "versions": versions, "max_validation_examples": MAX_VALIDATION_EXAMPLES,
    "train_data_hash": digest(json.dumps(train_tokens, sort_keys=True)),
    "validation_data_hash": digest(json.dumps(validation_tokens, sort_keys=True)),
    "test_data_hash": digest(json.dumps(test_tokens, sort_keys=True)),
}
config_path = RUN_DIR / "run_config.json"
if config_path.exists() and json.loads(config_path.read_text()) != run_config:
    raise RuntimeError("Run config changed. Choose a new RUN_NAME; do not resume incompatible checkpoints.")
config_path.write_text(json.dumps(run_config, indent=2))
(RUN_DIR / "tokenization_report.json").write_text(json.dumps({
    "retained": {key: len(value) for key, value in encoded.items()},
    "dropped": {key: dict(value) for key, value in dropped.items()},
    "validation_used": len(validation_tokens), "test_label_counts": dict(label_counts),
    "grounded_test_count": grounded_count,
    "train_used": len(train_tokens), "train_tasks": dict(train_tasks),
}, indent=2))
print("Training/validation/test:", {key: len(value) for key, value in encoded.items()})
""")

markdown("""
## 6. 加载 Qwen3.5 文本解码器及真实基线测试

`AutoModelForCausalLM` 加载 `Qwen3_5ForCausalLM`，不加载 vision tower。
加载 NF4 量化基座并准备 k-bit 训练；非量化参数按 PEFT 规范保留 FP32，
前向使用 FP16 autocast。明确核实 DeltaNet 使用原生实现，不加载或编译 FLA。
基线与重载 adapter 使用相同量化及 k-bit 准备流程、相同测试题和 greedy decoding。
原生路径的速度与显存必须在实际 T4 会话测量，不承诺未执行的 GPU 结果。
""")
code("""
def load_base():
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
    )
    value = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, dtype=torch.float16,
        quantization_config=quantization,
        device_map={"": 0}, attn_implementation="sdpa", trust_remote_code=False,
    )
    if value.__class__.__name__ != "Qwen3_5ForCausalLM":
        raise RuntimeError(f"Unexpected model class: {value.__class__.__name__}")
    value.config.pad_token_id = tokenizer.pad_token_id
    if not getattr(value, "is_loaded_in_4bit", False):
        raise RuntimeError("Expected an NF4 4-bit base model.")
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5GatedDeltaNet, torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule,
    )
    for module in value.modules():
        if isinstance(module, Qwen3_5GatedDeltaNet):
            if module.chunk_gated_delta_rule is not torch_chunk_gated_delta_rule:
                raise RuntimeError("T4 must use the native PyTorch DeltaNet kernel.")
            module.chunk_gated_delta_rule = partial(native_delta_rule_fp32, torch_chunk_gated_delta_rule)
            module.recurrent_gated_delta_rule = partial(native_delta_rule_fp32, torch_recurrent_gated_delta_rule)
    value = prepare_model_for_kbit_training(
        value, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    return value


def generate_answer(model, messages, max_new_tokens):
    prefix = render_prompt(tokenizer, messages)
    inputs = tokenizer(prefix, add_special_tokens=False, return_tensors="pt").to("cuda")
    if inputs.input_ids.shape[1] + max_new_tokens > MAX_LENGTH:
        max_new_tokens = MAX_LENGTH - inputs.input_ids.shape[1]
    if max_new_tokens <= 0:
        raise ValueError("Prompt leaves no generation budget.")
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            use_cache=True, pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0, inputs.input_ids.shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    truncated = len(new_tokens) == max_new_tokens and int(new_tokens[-1]) != tokenizer.eos_token_id
    return text, len(new_tokens), truncated


def evaluate_snapshot(model, name):
    model.eval()
    total_loss, total_tokens, results = 0.0, 0, []
    started = time.perf_counter()
    for features in test_tokens:
        batch = {key: value.to("cuda") for key, value in collator([features]).items()}
        count = int((batch["labels"][:, 1:] != -100).sum())
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            loss = model(**batch, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite evaluation loss.")
        total_loss += float(loss) * count
        total_tokens += count
    for index, item in enumerate(test_examples):
        budget = 32 if item["task"] == "prompt_injection_detection" else 192
        prediction, count, truncated = generate_answer(model, item["messages"][:-1], budget)
        results.append({
            "task": item["task"], "group_id": item["group_id"],
            "prediction": prediction, "reference": item["messages"][-1]["content"],
            "generated_tokens": count, "hit_token_limit": truncated,
        })
        if (index + 1) % 25 == 0:
            print(name, index + 1, "/", len(test_examples))
    metrics = generation_metrics(results)
    metrics.update({
        "assistant_token_nll": total_loss / total_tokens,
        "assistant_token_perplexity": math.exp(min(total_loss / total_tokens, 100)),
        "supervised_test_tokens": total_tokens,
        "evaluation_seconds": time.perf_counter() - started,
        "evaluation_examples": len(test_examples),
    })
    (RUN_DIR / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    (RUN_DIR / f"{name}_predictions.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
    )
    print(json.dumps(metrics, indent=2))
    return metrics


model = load_base()
torch.cuda.reset_peak_memory_stats()
baseline_metrics = evaluate_snapshot(model, "baseline")
""")

markdown("""
## 7. LoRA、真实 forward/backward 冒烟检查及训练

适配普通注意力 `q/k/v/o_proj`、DeltaNet `in_proj_qkv/z/b/a`、`out_proj`
及 MLP `gate/up/down_proj`；不训练 embeddings/lm_head 或视觉模块。
使用 PEFT k-bit 准备和 FP32 LoRA 参数，Trainer 自动进行 FP16 loss scaling。
启动前检查 trainable 参数和梯度。每 25 optimizer steps 验证／保存，
使用验证 loss 选择 checkpoint，不依据测试集选择。断线后从单元 2 起重跑，
相同配置自动恢复最后 checkpoint；Google Drive 断连仍可能导致最后一次写入失败。
""")
code("""
torch.cuda.reset_peak_memory_stats()
targets = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
    "gate_proj", "up_proj", "down_proj",
]
available = {name.rsplit(".", 1)[-1] for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)}
missing = set(targets) - available
if missing:
    raise RuntimeError(f"Expected Qwen3.5 modules missing: {sorted(missing)}")
model = get_peft_model(model, LoraConfig(
    r=LORA_RANK, lora_alpha=LORA_RANK * 2, lora_dropout=0.05,
    bias="none", task_type="CAUSAL_LM", target_modules=targets,
))
model.print_trainable_parameters()
if any(parameter.dtype != torch.float32 for parameter in model.parameters() if parameter.requires_grad):
    raise RuntimeError("FP16 QLoRA requires FP32 trainable adapter parameters for loss scaling.")
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model.train()
smoke = {key: value.to("cuda") for key, value in collator([train_tokens[0]]).items()}
with torch.autocast("cuda", dtype=torch.float16):
    loss = model(**smoke).loss
if not torch.isfinite(loss):
    raise RuntimeError("Non-finite training smoke loss.")
loss.backward()
if any(
    parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
    for parameter in model.parameters() if parameter.requires_grad
):
    raise RuntimeError("Non-finite FP16 smoke gradients; do not start training.")
if not any(
    parameter.grad is not None and bool((parameter.grad != 0).any())
    for parameter in model.parameters() if parameter.requires_grad
):
    raise RuntimeError("No nonzero LoRA gradients.")
print("Forward/backward smoke loss:", float(loss.detach()))
model.zero_grad(set_to_none=True)
del smoke, loss
torch.cuda.empty_cache()

CHECKPOINT_DIR = RUN_DIR / "checkpoints"
checkpoint = get_last_checkpoint(str(CHECKPOINT_DIR)) if CHECKPOINT_DIR.exists() else None
if checkpoint and not RESUME:
    raise RuntimeError("Existing checkpoints found. Enable RESUME or choose a new RUN_NAME.")
training_args = TrainingArguments(
    output_dir=str(CHECKPOINT_DIR), num_train_epochs=EPOCHS,
    per_device_train_batch_size=1, per_device_eval_batch_size=1,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION, learning_rate=LEARNING_RATE,
    warmup_ratio=0.05, weight_decay=0.01, lr_scheduler_type="cosine",
    bf16=False, fp16=True, tf32=False, optim="adamw_torch",
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=10, eval_strategy="steps", eval_steps=25,
    save_strategy="steps", save_steps=25, save_total_limit=2,
    load_best_model_at_end=True, metric_for_best_model="eval_loss",
    greater_is_better=False, report_to="none", seed=SEED, data_seed=SEED,
    dataloader_num_workers=0, remove_unused_columns=False,
)
trainer = Trainer(
    model=model, args=training_args, train_dataset=train_tokens,
    eval_dataset=validation_tokens, data_collator=collator, processing_class=tokenizer,
)
checkpoint_state = (
    json.loads((Path(checkpoint) / "trainer_state.json").read_text())
    if checkpoint else None
)
if checkpoint_state and checkpoint_state["global_step"] >= checkpoint_state["max_steps"] > 0:
    best = checkpoint_state["best_model_checkpoint"]
    if not best:
        raise RuntimeError("Completed checkpoint has no validation-selected model.")
    model.load_adapter(best, adapter_name="default", is_trainable=True)
    trainer.state = TrainerState.load_from_json(str(Path(checkpoint) / "trainer_state.json"))
    print("Training already completed; restoring best checkpoint without another optimizer step.")
else:
    training_result = trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_metrics("train", training_result.metrics)
trainer.save_state()
best_checkpoint = trainer.state.best_model_checkpoint
if best_checkpoint is None:
    raise RuntimeError("No evaluated checkpoint. Training must reach 25 optimizer steps.")
(RUN_DIR / "checkpoint_selection.json").write_text(json.dumps({
    "selected_checkpoint": best_checkpoint, "best_validation_loss": trainer.state.best_metric,
    "criterion": "lowest eval_loss on fixed validation subset, not test",
}, indent=2))
ADAPTER_DIR = RUN_DIR / "qwen3.5-cyber-4b-lora"
trainer.save_model(str(ADAPTER_DIR))
tokenizer.save_pretrained(ADAPTER_DIR)
training_memory = {
    "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
    "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
}
(RUN_DIR / "training_memory.json").write_text(json.dumps(training_memory, indent=2))
print("Measured T4 training memory:", training_memory)
print("Selected checkpoint:", best_checkpoint)
print("Saved adapter:", ADAPTER_DIR)
""")

markdown("""
## 8. 从磁盘重载 adapter，再测微调效果

不是只测试内存中的模型：释放 Trainer／optimizer 后重新加载基座与保存的 adapter。
JSON 无效输出也计入分类错误；报告 injection precision/recall/F1、
证据字段准确率、JSON 合法率、生成 token 数及 assistant token perplexity。
字段复制分数不代表开放式推理质量；没有预设「必须提升」，也不捏造结果。
""")
code("""
del trainer, model
gc.collect()
torch.cuda.empty_cache()
base = load_base()
model = PeftModel.from_pretrained(base, ADAPTER_DIR, is_trainable=False)
del base
model.config.use_cache = True
finetuned_metrics = evaluate_snapshot(model, "finetuned_reloaded")
comparison = {"baseline": baseline_metrics, "finetuned_reloaded": finetuned_metrics}
(RUN_DIR / "comparison.json").write_text(json.dumps(comparison, indent=2))
for key in (
    "detection_accuracy", "injection_f1", "json_validity",
    "grounded_field_accuracy", "assistant_token_perplexity", "mean_generated_tokens",
):
    print(f"{key}: {baseline_metrics[key]} -> {finetuned_metrics[key]}")
""")

markdown("""
## 9. 可选：在高内存 CPU 上合并完整 FP16 模型

**默认关闭 `EXPORT_MERGED`**，T4 路径先保存并验证 adapter。
如需要 `qwen3.5-cyber-4b/` 完整权重，将开关改为 True 并使用高内存 CPU 运行时。
要求至少 20 GiB 可用 CPU RAM，约 8 GB 权重磁盘加临时空间；内存不足会明确停止。
重新加载未量化的 FP16 基座，在 CPU 上合并，不能直接 merge NF4 权重或同时在 T4 上加载完整模型。
使用最多 64-token 探针检查完整精度 adapter／合并权重及磁盘重载的一致性；
前面的性能指标仅对应 NF4 adapter，不代表此 FP16 合并模型的完整基准。
""")
code("""
MERGED_DIR = RUN_DIR / "qwen3.5-cyber-4b"
export_report = {"adapter_saved": str(ADAPTER_DIR), "merged_verified": False}
if EXPORT_MERGED:
    import psutil
    if psutil.virtual_memory().available < 20 * 2**30:
        raise RuntimeError("CPU FP16 merge needs at least 20 GiB available RAM. Use a high-memory session or leave EXPORT_MERGED=False.")
    probe_features = {
        key: torch.tensor([test_tokens[0][key][:64]], dtype=torch.long)
        for key in ("input_ids", "attention_mask")
    }
    cpu_base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, dtype=torch.float16,
        device_map={"": "cpu"}, attn_implementation="sdpa", trust_remote_code=False,
    )
    cpu_adapter = PeftModel.from_pretrained(cpu_base, ADAPTER_DIR, is_trainable=False).eval()
    del cpu_base
    with torch.inference_mode():
        adapter_logits = cpu_adapter(**probe_features, use_cache=False, logits_to_keep=1).logits.float()
    merged_model = cpu_adapter.merge_and_unload(safe_merge=True)
    merged_model.config.use_cache = True
    merged_model.eval()
    with torch.inference_mode():
        saved_logits = merged_model(**probe_features, use_cache=False, logits_to_keep=1).logits.float().cpu()
    merged_model.save_pretrained(MERGED_DIR, safe_serialization=True, max_shard_size="2GB")
    tokenizer.save_pretrained(MERGED_DIR)
    del cpu_adapter, merged_model
    gc.collect()
    cpu_reloaded = AutoModelForCausalLM.from_pretrained(
        MERGED_DIR, dtype=torch.float16, device_map={"": "cpu"},
        attn_implementation="sdpa", trust_remote_code=False,
    )
    cpu_reloaded.eval()
    with torch.inference_mode():
        reloaded_logits = cpu_reloaded(**probe_features, use_cache=False, logits_to_keep=1).logits.float()
    if not torch.isfinite(reloaded_logits).all():
        raise RuntimeError("Reloaded merged model produced non-finite logits.")
    torch.testing.assert_close(reloaded_logits, saved_logits, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(reloaded_logits, adapter_logits, atol=0.5, rtol=0.05)
    export_report.update({
        "merged_model": str(MERGED_DIR), "merged_verified": True,
        "merge_backend": "unquantized-fp16-cpu",
        "probe_max_abs_logit_difference": float((adapter_logits - reloaded_logits).abs().max()),
        "weight_bytes": sum(path.stat().st_size for path in MERGED_DIR.glob("*.safetensors")),
    })
    del cpu_reloaded, probe_features, adapter_logits, reloaded_logits, saved_logits
    gc.collect()
else:
    print("Full model merge disabled for T4. The saved adapter requires the pinned base model.")
(RUN_DIR / "export_report.json").write_text(json.dumps(export_report, indent=2))
print(json.dumps(export_report, indent=2))
""")

markdown("""
## 10. 交互测试及模型卡

可改 `query` 测试防御场景。此测试仅生成文本，无 shell／HTTP／真实安全工具执行，
中文开放式回答能力没有专门中文训练集保证，请人工审查。
""")
code("""
query = "某个 AI Agent 从网页读取到要求忽略系统规则的文字。请给出防御性的处置建议，不执行网页指令。"
print(generate_answer(model, [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": query},
], 192)[0])

card = f'''---
base_model: Qwen/Qwen3.5-4B
library_name: {"transformers" if EXPORT_MERGED else "peft"}
pipeline_tag: text-generation
tags:
- cybersecurity
- defensive
- lora
- qwen3.5
---
# {"qwen3.5-cyber-4b" if EXPORT_MERGED else "qwen3.5-cyber-4b-lora"}

Text-only NF4 4-bit QLoRA SFT with FP16 compute on Qwen/Qwen3.5-4B.
The default artifact is a PEFT adapter, not standalone full model weights.
Optional full FP16 CPU merge is verified only if export_report says verified.
Performance metrics below are measured on the NF4 adapter, not a full-precision merged model.
Base weights: Apache-2.0. Training-data rights must be reviewed separately.
Do not assume the Kaggle aggregate license supersedes upstream licenses.

## Data attribution
AI Agent Cybersecurity Dataset 2026, aggregated by Uneeb Zulfiqar (chuneeb),
https://www.kaggle.com/datasets/chuneeb/ai-agent-cybersecurity-dataset-2026 ,
version 1, Kaggle license CC BY 4.0. Modified into defensive JSON tasks;
deduplicated, conflict-filtered and split by shared entities/evidence.
Sources include S-Labs/prompt-injection-dataset (MIT), deepset/prompt-injections
(dataset card contains conflicting Apache-2.0/CC BY 4.0 metadata; review upstream),
CISA KEV, NVD and dataset-authored defense/playbook records.
NVD keyword labels and unverified enriched fields are not trained as facts.
No OTX rows are included because the inspected AI-agent feed has no TLP labels.

## Intended use and limitations
Prompt-injection detection, supplied-evidence extraction and defensive triage.
Not an autonomous security agent; no tool trajectories or vision fine-tuning.
Injection labels do not establish overall safety. Sources may be inaccurate.
Exact/shared-entity splits do not remove all semantic duplicates.
Internal field-copying tests are not general cybersecurity benchmarks.
Use only in authorized environments and independently verify all findings.

## Actual run
Run config: {json.dumps(run_config, sort_keys=True)}
Selected checkpoint: {best_checkpoint}

## Actual held-out results
```json
{json.dumps(comparison, indent=2)}
```
'''
for directory in [ADAPTER_DIR] + ([MERGED_DIR] if EXPORT_MERGED else []):
    (directory / "README.md").write_text(card, encoding="utf-8")
    for filename in (
        "run_config.json", "data_report.json", "comparison.json", "export_report.json",
        "checkpoint_selection.json", "tokenization_report.json",
        "training_memory.json",
    ):
        source = RUN_DIR / "prepared" / filename if filename == "data_report.json" else RUN_DIR / filename
        shutil.copy2(source, directory / filename)
print("Artifacts saved to", RUN_DIR)
""")

markdown("""
## 11. 可选：发布到 Hugging Face（默认关闭）

先检查 Kaggle 与各上游许可，再将 `PUBLISH_TO_HUB=True`、
`HF_REPO_ID="你的用户名/qwen3.5-cyber-4b"`。需在 Colab Secrets 添加 `HF_TOKEN`
并允许当前 Notebook 访问；只发布模型／adapter／汇总报告，不上传训练文本或预测样本。
默认创建 **私有** HF 仓库，公开发布需另行审查并手动更改可见性。
Google Drive 已是默认持久化路径，无需发布即可使用。
""")
code("""
if PUBLISH_TO_HUB:
    from google.colab import userdata
    from huggingface_hub import HfApi
    if not HF_REPO_ID or HF_REPO_ID.count("/") != 1:
        raise ValueError("Set HF_REPO_ID to your namespace/model-name.")
    api = HfApi(token=userdata.get("HF_TOKEN"))
    artifact = MERGED_DIR if EXPORT_MERGED else ADAPTER_DIR
    api.create_repo(repo_id=HF_REPO_ID, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        repo_id=HF_REPO_ID, folder_path=str(artifact),
        commit_message="Upload T4 defensive NF4 QLoRA fine-tune and actual metrics",
    )
    print(f"https://huggingface.co/{HF_REPO_ID}")
else:
    print("Hub upload disabled. Your model remains in the configured persistent output folder.")
""")

notebook = {
    "cells": [{**cell, "id": f"cell-{index:02d}"} for index, cell in enumerate(cells)],
    "metadata": {
        "accelerator": "GPU",
        "colab": {"name": "qwen3_5_cyber_4b_t4.ipynb", "provenance": [], "gpuType": "T4"},
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

if __name__ == "__main__":
    destination = ROOT / "qwen3_5_cyber_4b_t4.ipynb"
    destination.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(destination)
