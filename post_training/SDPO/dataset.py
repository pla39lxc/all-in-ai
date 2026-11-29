from torch.utils.data import Dataset
import torch
import json


PROMPT = r"""Please solve the following math problem.The final answer must be enclosed in \boxed{}.
Problem:
"""

class SDPODataset(Dataset):
    def __init__(self, data_path, tokenizer):
        super().__init__()
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.padding_id = tokenizer.pad_token_id
        with open(self.data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
      
    def __len__(self):
        return len(self.data)    
    
    def __getitem__(self, index):
        line = self.data[index]
        question = line['text']
        answer = line['label']
        prompt = PROMPT + question

        # student_messages = [{'role': 'user', 'content': prompt}]
        # student_prompt = self.tokenizer.apply_chat_template(student_messages, tokenize=False, add_generation_prompt=True) 
        # student_input_ids = self.tokenizer.encode(student_prompt)
        # student_attention_mask = [1] * len(student_input_ids)


        # if len(student_input_ids) > self.max_prompt_length:
        #     student_input_ids = student_input_ids[-self.max_prompt_length:]
        #     student_attention_mask = student_attention_mask[-self.max_prompt_length:]

        # else:
        #     student_input_ids = [self.tokenizer.pad_token_id] * (self.max_prompt_length - len(student_input_ids)) + student_input_ids
        #     student_attention_mask = [0] * (self.max_prompt_length - len(student_attention_mask)) + student_attention_mask

        
        # return {'input_ids': torch.tensor(student_input_ids), 
        #         'attention_mask':torch.tensor(student_attention_mask),
        #         'answer': answer}

        return {"prompt": prompt, "answer": answer}
