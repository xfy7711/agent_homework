import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL_PATH = "/root/autodl-tmp/models/Qwen/Qwen2.5-1.5B-Instruct"
MODEL_ROOT = "/root/autodl-tmp/models"


def find_model_path() -> str:
    env_path = os.getenv("MODEL_PATH")
    if env_path and Path(env_path, "config.json").exists():
        return env_path

    default_path = Path(DEFAULT_MODEL_PATH)
    if Path(default_path, "config.json").exists():
        return str(default_path)

    root = Path(MODEL_ROOT)
    if root.exists():
        matches = list(root.rglob("config.json"))
        if matches:
            return str(matches[0].parent)

    raise FileNotFoundError(
        "找不到模型目录。请先运行 python download_model.py，"
        "或用 MODEL_PATH=/真实模型路径 python test_local_model.py 指定路径。"
    )


def main() -> None:
    model_path = find_model_path()
    print("使用模型路径：", model_path)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    messages = [
        {"role": "system", "content": "你是一个学习助手，请用简洁中文回答。"},
        {"role": "user", "content": "什么是 Agent 工具调用？"},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        temperature=0.7,
        do_sample=True,
    )

    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[-1] :],
        skip_special_tokens=True,
    )
    print("\n模型回答：")
    print(response.strip())


if __name__ == "__main__":
    main()

