from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path


MODEL_CONFIGS = {
    "llama3": {
        "pre_query_template": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n",
        "pre_query_template_with_system_prompt": (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        ),
        "user_prefix": "<|start_header_id|>user<|end_header_id|>\n\n",
        "query_suffix": "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        "assistant_suffix": "<|eot_id|>",
        "stop_tokens": ["<|eot_id|>", "<|start_header_id|>"],
        "stop_tokens_assistant": ["<|start_header_id|>assistant<|end_header_id|>"],
    },
    "qwen2.5": {
        "pre_query_template": "<|im_start|>user\n",
        "pre_query_template_with_system_prompt": (
            "<|im_start|>system\n{system_prompt}<|im_end|>\n"
            "<|im_start|>user\n"
        ),
        "user_prefix": "<|im_start|>user\n",
        "query_suffix": "<|im_end|>\n<|im_start|>assistant\n",
        "assistant_suffix": "<|im_end|>\n",
        "stop_tokens": ["<|im_end|>", "<|im_start|>"],
        "stop_tokens_assistant": ["<|im_start|>assistant"],
    },
    "deepseek-v4": {
        "pre_query_template": "<｜begin▁of▁sentence｜><｜User｜>",
        "pre_query_template_with_system_prompt": "<｜begin▁of▁sentence｜>{system_prompt}<｜User｜>",
        "user_prefix": "<｜User｜>",
        "query_suffix": "<｜Assistant｜></think>",
        "assistant_suffix": "<｜end▁of▁sentence｜>",
        "stop_tokens": ["<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"],
        "stop_tokens_assistant": ["<｜Assistant｜>"],
    },
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def build_pre_query_template(config: dict, use_system_prompt: bool, system_prompt: str) -> str:
    if use_system_prompt:
        return config["pre_query_template_with_system_prompt"].format(system_prompt=system_prompt)
    return config["pre_query_template"]


def build_instruction_stops(config: dict, early_stopping: bool) -> tuple[str, ...]:
    stop_tokens = list(config["stop_tokens"]) + list(config["stop_tokens_assistant"])
    if early_stopping and "\n\n" not in stop_tokens:
        stop_tokens.append("\n\n")
    return tuple(stop_tokens)


def build_response_stops(config: dict) -> tuple[str, ...]:
    return tuple(config["stop_tokens"])


@dataclass
class Sample:
    instruction: str
    response: str
    turns: list[dict[str, str]]


class HFBackend:
    def __init__(self, model_ref: str, temperature: float, max_new_tokens: int) -> None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Please `pip install transformers torch` first.") from exc
        self.tokenizer = AutoTokenizer.from_pretrained(model_ref)
        self.model = AutoModelForCausalLM.from_pretrained(model_ref, device_map="auto")
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def complete(self, prompt: str, stops: tuple[str, ...]) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        output = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=self.temperature > 0,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        text = self.tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False)
        return trim_at_stop(text, stops)


class VLLMBackend:
    def __init__(self, model_ref: str, temperature: float, max_new_tokens: int, seed: int) -> None:
        try:
            from vllm import LLM
        except ImportError as exc:
            raise RuntimeError("Please `pip install vllm` first.") from exc
        self.llm = LLM(model=model_ref, trust_remote_code=True)
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.seed = seed

    def complete(self, prompt: str, stops: tuple[str, ...]) -> str:
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_new_tokens,
            stop=list(stops),
            seed=self.seed,
        )
        outputs = self.llm.generate([prompt], params, use_tqdm=False)
        text = outputs[0].outputs[0].text
        return trim_at_stop(text, stops)


class OpenAICompatibleBackend:
    def __init__(
        self,
        model_name: str,
        api_base: str,
        api_key: str,
        temperature: float,
        max_new_tokens: int,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Please `pip install openai` first.") from exc
        self.client = OpenAI(base_url=api_base, api_key=api_key)
        self.model_name = model_name
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

    def complete(self, prompt: str, stops: tuple[str, ...]) -> str:
        response = self.client.completions.create(
            model=self.model_name,
            prompt=prompt,
            temperature=self.temperature,
            max_tokens=self.max_new_tokens,
            stop=list(stops) or None,
        )
        return trim_at_stop(response.choices[0].text, stops)


def trim_at_stop(text: str, stops: tuple[str, ...]) -> str:
    result = text
    for stop in stops:
        idx = result.find(stop)
        if idx >= 0:
            result = result[:idx]
    return result.strip()


def build_backend(
    name: str,
    model_name: str | None,
    model_path: str | None,
    seed: int,
    temperature: float,
    max_new_tokens: int,
    api_base: str | None,
    api_key: str | None,
):
    if name == "hf":
        if not model_path:
            raise ValueError("`--model-path` is required when `--backend hf`.")
        return HFBackend(model_path, temperature=temperature, max_new_tokens=max_new_tokens)
    if name == "vllm":
        if not model_path:
            raise ValueError("`--model-path` is required when `--backend vllm`.")
        return VLLMBackend(model_path, temperature=temperature, max_new_tokens=max_new_tokens, seed=seed)
    if name == "openai_compatible":
        if not model_name:
            raise ValueError("`--model-name` is required when `--backend openai_compatible`.")
        final_api_base = api_base or os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE")
        final_api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not final_api_base:
            raise ValueError("`--api-base` or `OPENAI_BASE_URL` is required for `openai_compatible`.")
        if not final_api_key:
            raise ValueError("`--api-key` or `OPENAI_API_KEY` is required for `openai_compatible`.")
        return OpenAICompatibleBackend(
            model_name=model_name,
            api_base=final_api_base,
            api_key=final_api_key,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
    raise ValueError("backend must be `hf`, `vllm`, or `openai_compatible`")


def generate(
    backend,
    template_name: str,
    use_system_prompt: bool = False,
    system_prompt: str = "",
    early_stopping: bool = False,
) -> Sample:
    config = MODEL_CONFIGS[template_name]
    pre_query_template = build_pre_query_template(config, use_system_prompt, system_prompt)
    instruction = backend.complete(
        pre_query_template,
        build_instruction_stops(config, early_stopping),
    ).strip()
    response = backend.complete(
        pre_query_template + instruction + config["query_suffix"],
        build_response_stops(config),
    ).strip()
    return Sample(
        instruction=instruction,
        response=response,
        turns=[
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": response},
        ],
    )


def render_history(config: dict, turns: list[dict[str, str]], pre_query_template: str = "") -> str:
    parts = [pre_query_template]
    for index, turn in enumerate(turns):
        if turn["role"] == "user":
            if index == 0:
                parts.append(turn["content"] + config["query_suffix"])
            else:
                parts.append(config["user_prefix"] + turn["content"] + config["query_suffix"])
        else:
            parts.append(turn["content"] + config["assistant_suffix"])
    return "".join(parts)


def generate_multi_turn(
    backend,
    template_name: str,
    num_turns: int,
    use_system_prompt: bool = False,
    system_prompt: str = "",
    early_stopping: bool = False,
) -> Sample:
    if num_turns < 1:
        raise ValueError("`--num-turns` must be at least 1.")

    config = MODEL_CONFIGS[template_name]
    pre_query_template = build_pre_query_template(config, use_system_prompt, system_prompt)
    first = generate(
        backend,
        template_name,
        use_system_prompt=use_system_prompt,
        system_prompt=system_prompt,
        early_stopping=early_stopping,
    )
    turns = list(first.turns)

    for _ in range(num_turns - 1):
        history = render_history(config, turns, pre_query_template=pre_query_template)
        next_user = backend.complete(
            history + config["user_prefix"],
            build_instruction_stops(config, early_stopping),
        ).strip()
        turns.append({"role": "user", "content": next_user})

        history = render_history(config, turns, pre_query_template=pre_query_template)
        next_assistant = backend.complete(
            history,
            build_response_stops(config),
        ).strip()
        turns.append({"role": "assistant", "content": next_assistant})

    return Sample(
        instruction=turns[0]["content"],
        response=turns[1]["content"],
        turns=turns,
    )


def write_jsonl(path: str, rows: list[dict]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Magpie")
    parser.add_argument("--backend", default="openai_compatible", choices=["hf", "vllm", "openai_compatible"])
    parser.add_argument("--model-name", default="deepseek-v4")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--template", default="deepseek-v4", choices=["llama3", "qwen2.5", "deepseek-v4"])
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--multi-turn", default=True, action="store_true")
    parser.add_argument("--num-turns", type=int, default=3)
    parser.add_argument("--output", default="magpie/outputs/magpie.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--early-stopping", default=True, action="store_true")
    parser.add_argument("--api-base", default="http://10.250.2.25:8004/v1")
    parser.add_argument("--api-key", default="sk-xxx")
    parser.add_argument("--use-system-prompt", default=False, action="store_true")
    parser.add_argument("--system-prompt", default="")
    args = parser.parse_args()

    backend = build_backend(
        args.backend,
        args.model_name,
        args.model_path,
        args.seed,
        args.temperature,
        args.max_new_tokens,
        args.api_base,
        args.api_key,
    )

    rows = [
        asdict(
            generate_multi_turn(
                backend,
                args.template,
                args.num_turns,
                use_system_prompt=args.use_system_prompt,
                system_prompt=args.system_prompt,
                early_stopping=args.early_stopping,
            )
        )
        if args.multi_turn
        else asdict(
            generate(
                backend,
                args.template,
                use_system_prompt=args.use_system_prompt,
                system_prompt=args.system_prompt,
                early_stopping=args.early_stopping,
            )
        )
        for _ in range(args.num_samples)
    ]
    write_jsonl(args.output, rows)
    print(f"Wrote {len(rows)} samples to {args.output}")


if __name__ == "__main__":
    main()
