from torch.utils.data import Dataset
import torch
import json


class OnPolicyDataset(Dataset):
    def __init__(self, data_path, tokenizer, args):
        super().__init__()
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.args = args
        self.padding_id = tokenizer.pad_token_id
        with open(self.data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
      
        self.max_prompt_length = self.args.max_prompt_length
            
    def __len__(self):
        return len(self.data)    
    
    def __getitem__(self, index):
        line = self.data[index]
        prompt = line['prompt']
        golden_response = '\n'.join(line['golden_response'])
        teacher_prompt = f"""
{prompt}

This is an example for a response to the question:
{golden_response}

Now answer with a response of your own, including the thinking process.
"""

        student_messages = [{'role': 'user', 'content': prompt}]
        student_prompt = self.tokenizer.apply_chat_template(student_messages, tokenize=False, add_generation_prompt=True) 
        student_input_ids = self.tokenizer.encode(student_prompt)
        student_attention_mask = [1] * len(student_input_ids)

        teacher_messages = [{'role': 'user', 'content': teacher_prompt}]
        teacher_prompt = self.tokenizer.apply_chat_template(teacher_messages, tokenize=False, add_generation_prompt=True) 
        teacher_input_ids = self.tokenizer.encode(teacher_prompt)
        teacher_attention_mask = [1] * len(teacher_input_ids)

        if len(student_input_ids) > self.max_prompt_length:
            student_input_ids = student_input_ids[-self.max_prompt_length:]
            student_attention_mask = student_attention_mask[-self.max_prompt_length:]

            
        else:
            student_input_ids = [self.tokenizer.pad_token_id] * (self.max_prompt_length - len(student_input_ids)) + student_input_ids
            student_attention_mask = [0] * (self.max_prompt_length - len(student_attention_mask)) + student_attention_mask

        

        if len(teacher_input_ids) > self.max_prompt_length:
            teacher_input_ids = teacher_input_ids[-self.max_prompt_length:]
            teacher_attention_mask = teacher_attention_mask[-self.max_prompt_length:]
        
        else:
            teacher_input_ids = [self.tokenizer.pad_token_id] * (self.max_prompt_length - len(teacher_input_ids)) + teacher_input_ids
            teacher_attention_mask = [0] * (self.max_prompt_length - len(teacher_attention_mask)) + teacher_attention_mask

        
        return {'input_ids': torch.tensor(student_input_ids), 
                'attention_mask':torch.tensor(student_attention_mask), 
                'teacher_input_ids': torch.tensor(teacher_input_ids), 
                'teacher_attention_mask':torch.tensor(teacher_attention_mask)}
