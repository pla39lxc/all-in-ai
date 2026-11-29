import asyncio
import re
from slime.rollout.sglang_rollout import GenerateState
from slime.utils.http_utils import post
from slime.utils.types import Sample

from mathruler.grader import extract_boxed_content, grade_answer

CONFIG = {
    "max_turn": 3,
    "max_tool_response_length": 1000,
    "tool_response_truncate_side": "middle"
}


def normalize_token_ids(token_ids):
    if token_ids and isinstance(token_ids[0], list):
        assert len(token_ids) == 1, "token ids must be a flat list or a batch with size 1"
        return token_ids[0]
    return token_ids


def initialize_system_prompt(tokenizer):
    token1 = normalize_token_ids(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}],
            add_generation_prompt=False,
            tokenize=True
        )
    )
    token2 = normalize_token_ids(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}] * 2,
            add_generation_prompt=False,
            tokenize=True
        )
    )
    return token1[: -(len(token2) - len(token1))]


def apply_chat_template(tokenizer, messages, remove_system_prompt=False, **apply_chat_template_kwargs):

    prompt_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        **apply_chat_template_kwargs,
    )
   

    if remove_system_prompt:
        system_prompt = initialize_system_prompt(tokenizer)
        prompt_ids = prompt_ids[len(system_prompt) :]

    return prompt_ids


def code_exec(code):
    import requests
    
    url = 'http://10.250.2.24:8085/run_code'
    headers = {
        'Content-Type': 'application/json'
    }
    data = {
        'code': code,
        'language': 'python'
    }

    response = requests.post(url, json=data, headers=headers)
    stdout = response.json()['run_result']['stdout']
    stderr = response.json()['run_result']['stderr']
    
    response = stdout + stderr
    if not response:
        response = 'no output print'

    if len(response) > CONFIG["max_tool_response_length"]:
        if CONFIG["tool_response_truncate_side"] == "left":
            response = response[: CONFIG["max_tool_response_length"]] + "...(truncated)"
        elif CONFIG["tool_response_truncate_side"] == "right":
            response = "(truncated)..." + response[-CONFIG["max_tool_response_length"]:]
        else:
            length = CONFIG["max_tool_response_length"] // 2
            response = response[:length] + "...(truncated)..." + response[-length:]
    return response

def process_response(response):
    import re
        
    code_match = re.search(r"```python(.*?)```", response, re.DOTALL | re.IGNORECASE)
    
    answer = extract_boxed_content(response)
    if answer != 'None':
        next_obs = ""
        done = True
        
    elif code_match:
        code = code_match.group(1).strip()
        exec_result = code_exec(code)

        next_obs = f"\nCode execution result:\n{exec_result.strip()}\n"
        done = False
        
    else:
        next_obs = "\nYour previous action is invalid. If you want to exec code, you should put the code between ```python and ```. If you want to give the final answer, you should put the answer in \\boxed{}. Please try again.\n"
        done = False
    
    return next_obs, done


async def generate(args, sample: Sample, sampling_params) -> Sample:
    assert not args.partial_rollout, "Partial rollout is not supported for this function at the moment."

    state = GenerateState(args)

    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    # 如果参数里面应用了chat-template，prompt_text类似如下形式：
    # <|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n你是谁<|im_end|>\n<|im_start|>assistant\n
    prompt_text = sample.prompt
    print(f"prompt_text: {prompt_text}")
    prompt_tokens_ids = state.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    response = ""
    response_token_ids = []
    loss_mask = []
    rollout_log_probs = []

    for _ in range(CONFIG['max_turn']):

        current_token_ids = prompt_tokens_ids + response_token_ids
        payload = {
            "input_ids": current_token_ids,
            "sampling_params": sampling_params,
            "return_logprob": True
        }
        
        output = await post(url, payload)

        if output["meta_info"]["finish_reason"]["type"] == "abort":
            sample.status = Sample.Status.ABORTED
            return sample

        # 默认参数no_stop_trim=True，是会输出end标识的
        cur_response = output["text"]

        cur_response_token_ids = [item[1] for item in output["meta_info"]["output_token_logprobs"]]
        cur_response_log_probs = [item[0] for item in output["meta_info"]["output_token_logprobs"]]
        
        print(f"cur_response: {cur_response}")
        response += cur_response
        response_token_ids += cur_response_token_ids
        loss_mask += [1] * len(cur_response_token_ids)

        rollout_log_probs += cur_response_log_probs

        if output["meta_info"]["finish_reason"]["type"] == "length":
            break

        next_obs, done = process_response(cur_response)
        if done:
            break

        assert next_obs != "", "Next observation should not be empty."
        
        obs_tokens_ids = apply_chat_template(
            state.tokenizer,
            [{"role": "user", "content": next_obs}],
            remove_system_prompt=True)
        
        response += next_obs
        response_token_ids += obs_tokens_ids
        loss_mask += [0] * len(obs_tokens_ids)

        rollout_log_probs += [0.0] * len(obs_tokens_ids)
        assert len(response_token_ids) == len(
            rollout_log_probs
        ), f"Token/logp length mismatch: {len(response_token_ids)} tokens vs {len(rollout_log_probs)} logps"

    sample.tokens = prompt_tokens_ids + response_token_ids
    sample.response_length = len(response_token_ids)
    sample.response = response
    sample.loss_mask = loss_mask
    sample.prompt = prompt_text
    sample.rollout_log_probs = rollout_log_probs if rollout_log_probs else None

    match output["meta_info"]["finish_reason"]["type"]:
        case "length":
            sample.status = Sample.Status.TRUNCATED
        case "abort":
            sample.status = Sample.Status.ABORTED
        case "stop":
            sample.status = Sample.Status.COMPLETED

    return sample


async def reward_func(args, sample, **kwargs):
    
    if not isinstance(sample, Sample):
        raise TypeError("Sample must be an instance of Sample class.")
    
    ground_truth=sample.label
    solution_str=sample.response

    print(f"ground_truth: {ground_truth}")
    print(f"solution_str: {solution_str}")

    answer = extract_boxed_content(solution_str)
    print(f"pred: {answer}")
    if answer == 'None':
        score = 0
    else:
        correct = grade_answer(answer, ground_truth)
        if correct:
            score = 1
        else:
            score = 0
    print(f"score: {score}")
    return score
