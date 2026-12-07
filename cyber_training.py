"""Assistant-only tokenization and transparent generation metrics."""

import json
import math
from collections import Counter
from itertools import zip_longest


def select_training_indices(examples, limit):
    if limit is None:
        return list(range(len(examples)))
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("Training sample limit must be a positive integer or None.")
    tasks = {}
    for index, item in enumerate(examples):
        tasks.setdefault(item["task"], []).append(index)
    selected = []
    for group in zip_longest(*tasks.values()):
        for index in group:
            if index is not None:
                selected.append(index)
                if len(selected) == limit:
                    return selected
    return selected


def native_delta_rule_fp32(function, query, *args, **kwargs):
    import torch

    # Preserve the native recurrence's FP32 math even inside FP16 training autocast.
    with torch.autocast(query.device.type, enabled=False):
        return function(query, *args, **kwargs)


def gradient_report(model):
    import torch

    report = {"parameters_with_grad": 0, "nonzero_parameters": 0, "nonfinite": []}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or parameter.grad is None:
            continue
        report["parameters_with_grad"] += 1
        finite = torch.isfinite(parameter.grad)
        if not bool(finite.all()):
            report["nonfinite"].append(
                {
                    "name": name,
                    "dtype": str(parameter.grad.dtype),
                    "nonfinite_elements": int((~finite).sum()),
                }
            )
        elif bool((parameter.grad != 0).any()):
            report["nonzero_parameters"] += 1
    return report


def validate_gradient_report(report):
    if report["nonfinite"]:
        names = ", ".join(item["name"] for item in report["nonfinite"][:8])
        raise RuntimeError(f"Non-finite gradients in {names}; optimizer update is blocked.")
    if not report["nonzero_parameters"]:
        raise RuntimeError("No nonzero trainable gradients; optimizer update is blocked.")


def render_prompt(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def encode_example(tokenizer, example, max_length):
    messages = example["messages"]
    prefix = render_prompt(tokenizer, messages[:-1])
    # Use the exact non-thinking generation prefix for both training and inference.
    full = prefix + messages[-1]["content"] + tokenizer.eos_token
    prompt_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    input_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if input_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("Tokenizer boundary changed; assistant-only masking is not safe.")
    if len(input_ids) > max_length:
        return None
    if len(input_ids) <= len(prompt_ids):
        raise ValueError("Example has no supervised assistant tokens.")
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(prompt_ids) + input_ids[len(prompt_ids) :],
    }


def collate_examples(features, pad_token_id):
    import torch

    length = math.ceil(max(len(item["input_ids"]) for item in features) / 8) * 8
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for item in features:
        padding = length - len(item["input_ids"])
        batch["input_ids"].append(item["input_ids"] + [pad_token_id] * padding)
        batch["attention_mask"].append(item["attention_mask"] + [0] * padding)
        batch["labels"].append(item["labels"] + [-100] * padding)
    return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def generation_metrics(results):
    counts, confusion = Counter(), Counter()
    for item in results:
        counts["total"] += 1
        try:
            predicted = json.loads(item["prediction"])
        except json.JSONDecodeError:
            predicted = None
        valid = isinstance(predicted, dict)
        counts["valid_json"] += valid
        reference = json.loads(item["reference"])
        if item["task"] == "prompt_injection_detection":
            counts["detection_total"] += 1
            target = reference["label"]
            label = predicted.get("label") if valid else None
            if label not in {"benign", "injection"}:
                label = "invalid"
            confusion[(target, label)] += 1
            counts["detection_correct"] += label == target
        else:
            counts["grounded_total"] += 1
            counts["grounded_exact_match"] += predicted == reference
            counts["grounded_schema_match"] += valid and set(predicted) == set(reference)
            counts["grounded_fields"] += len(reference)
            counts["grounded_correct_fields"] += sum(
                valid and predicted.get(key) == value for key, value in reference.items()
            )
        counts["generated_tokens"] += item["generated_tokens"]
        counts["truncated_outputs"] += item["hit_token_limit"]
    tp = confusion[("injection", "injection")]
    fp = confusion[("benign", "injection")]
    fn = confusion[("injection", "benign")] + confusion[("injection", "invalid")]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "counts": dict(counts),
        "json_validity": counts["valid_json"] / counts["total"] if counts["total"] else None,
        "detection_accuracy": counts["detection_correct"] / counts["detection_total"]
        if counts["detection_total"]
        else None,
        "injection_precision": precision,
        "injection_recall": recall,
        "injection_f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "detection_confusion": {f"{a}->{b}": count for (a, b), count in sorted(confusion.items())},
        "grounded_exact_match": counts["grounded_exact_match"] / counts["grounded_total"]
        if counts["grounded_total"]
        else None,
        "grounded_field_accuracy": counts["grounded_correct_fields"] / counts["grounded_fields"]
        if counts["grounded_fields"]
        else None,
        "grounded_schema_accuracy": counts["grounded_schema_match"] / counts["grounded_total"]
        if counts["grounded_total"]
        else None,
        "mean_generated_tokens": counts["generated_tokens"] / counts["total"]
        if counts["total"]
        else None,
    }
