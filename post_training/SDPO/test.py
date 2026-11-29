from transformers import AutoModelForCausalLM, AutoTokenizer
import json
from peft import PeftModel
model = AutoModelForCausalLM.from_pretrained("Qwen2.5-0.5B-Instruct", trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained("Qwen2.5-0.5B-Instruct", trust_remote_code=True)

lora_model_path = "outputs/checkpoint-100"
model = PeftModel.from_pretrained(model, lora_model_path)

PROMPT = r"""Please solve the following math problem.The final answer must be enclosed in \boxed{}.
Problem:
"""

with open('data/test.json', 'r', encoding='utf-8') as f:
    data = json.load(f)
    for item in data:
        question = item['text']
        input_ids = tokenizer.apply_chat_template([{"role": "user", "content": PROMPT + question}], tokenize=True, add_generation_prompt=True, return_tensors='pt')
        answer = item['label']
        output = model.generate(input_ids, max_length=1024, temperature=0.7, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        response_id = output[0][input_ids.shape[-1]:]
        generated_answer = tokenizer.decode(response_id, skip_special_tokens=True)
        print(f"question: {item['text']}")
        print(f"answer: {answer}")
        print(f"generated answer: {generated_answer}")