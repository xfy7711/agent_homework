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
        "或用 MODEL_PATH=/真实模型路径 python agent_tools_demo.py 指定路径。"
    )


class LocalQwen:
    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path or find_model_path()
        print("使用模型路径：", self.model_path)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        response = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[-1] :],
            skip_special_tokens=True,
        )
        return response.strip()

