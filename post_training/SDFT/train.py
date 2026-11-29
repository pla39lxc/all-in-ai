from transformers import AutoModelForCausalLM, AutoTokenizer, DefaultDataCollator
from peft import LoraConfig, get_peft_model, TaskType
import torch
from transformers import Trainer, TrainingArguments
from dataset import OnPolicyDataset
from dataclasses import dataclass, field

# 计算反向kl散度
def compute_rkl(
        logits, 
        teacher_logits, 
        target, 
        padding_id,
        reduction="sum", 
        temp = 1.0
    ):
        logits = logits / temp
        teacher_logits = teacher_logits / temp

        probs = torch.softmax(logits, -1, dtype=torch.float32)
        log_probs = torch.log_softmax(logits, -1, dtype=torch.float32)
        teacher_log_probs = torch.log_softmax(teacher_logits, -1, dtype=torch.float32)
        kl = (probs * (log_probs - teacher_log_probs))
        kl = kl.sum(-1)
        
        pad_mask = target.eq(padding_id)
        kl = kl.masked_fill(pad_mask, 0.0)
        if reduction == "sum":
            kl = kl.sum(dim=1)
        elif reduction == "mean":
            kl = kl.sum(dim=1) / (~pad_mask).sum(dim=1)
        
        return kl


@dataclass
class KGTrainingArguments(TrainingArguments):

    max_prompt_length: int = field(default=1024)
    max_length: int = field(default=1536)



class KGTrainer(Trainer):
    
    def __init__(
        self,
        model = None,
        teacher_model = None,
        args = None,
        data_collator = None, 
        train_dataset = None,
        eval_dataset = None,
        processing_class = None,
        model_init = None, 
        compute_metrics = None, 
        callbacks = None,
        optimizers = (None, None), 
        preprocess_logits_for_metrics = None,
    ):
        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            model_init=model_init,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        )

        self.teacher_model = teacher_model
 
    @torch.no_grad()
    def generate_sequences(self, input_ids, attention_mask):
        
        self.model.eval()
        sequences = self.model.generate(input_ids=input_ids, 
                                      attention_mask=attention_mask,
                                      max_length=self.args.max_length,
                                      do_sample=True,
                                      temperature=1.0,
                                      pad_token_id=self.processing_class.pad_token_id,
                                      eos_token_id=self.processing_class.eos_token_id
                                      )
        
        
        
        self.model.train()
        return sequences
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        
        student_prompt_ids = inputs["input_ids"].to(self.model.device)
        student_prompt_mask = inputs["attention_mask"].to(self.model.device)

        teacher_prompt_ids = inputs["teacher_input_ids"].to(self.model.device)
        teacher_prompt_mask = inputs["teacher_attention_mask"].to(self.model.device)

        sequences = self.generate_sequences(student_prompt_ids, student_prompt_mask)
        attention_mask = (sequences != self.processing_class.pad_token_id).long()
        
        response_id = sequences[:, student_prompt_ids.shape[-1]:]
        response_mask = attention_mask[:, student_prompt_ids.shape[-1]:]
        teacher_sequences = torch.cat([teacher_prompt_ids, response_id], dim=1)
        teacher_attention_mask = torch.cat([teacher_prompt_mask, response_mask], dim=1)
        loss = None
        with torch.no_grad():
            teacher_outputs = self.teacher_model(teacher_sequences, attention_mask=teacher_attention_mask)
            teacher_logits = teacher_outputs.logits[:, teacher_prompt_ids.shape[-1]:].detach()
            del teacher_outputs

        student_outputs = model(sequences, attention_mask=attention_mask)
        logits = student_outputs.logits[:, student_prompt_ids.shape[-1]:]
        
        kl = compute_rkl(logits, teacher_logits, response_id, padding_id=self.processing_class.pad_token_id, reduction="mean")
        
        loss = kl.mean()
        
        return loss
        


if __name__ == '__main__':
    import os
    os.environ['CUDA_VISIBLE_DEVICES']='2'
    
    model = AutoModelForCausalLM.from_pretrained("Qwen2.5-3B-Instruct", trust_remote_code=True, torch_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained("Qwen2.5-3B-Instruct", trust_remote_code=True)
    
    lora_config = LoraConfig(
    r=8,  
    lora_alpha=256,  
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.1, 
    task_type=TaskType.CAUSAL_LM)
    # 使用lora方法训练
    model = get_peft_model(model, lora_config)
    model.cuda()
    print(model.print_trainable_parameters())
    

    teacher_model = AutoModelForCausalLM.from_pretrained("Qwen2.5-3B-Instruct", trust_remote_code=True, torch_dtype=torch.bfloat16)
    teacher_model.eval()
    teacher_model.cuda()

    args = KGTrainingArguments(output_dir='./outputs', 
                            num_train_epochs=1, 
                            do_train=True, 
                            per_device_train_batch_size=2,
                            gradient_accumulation_steps=4,
                            logging_steps=1,
                            report_to='tensorboard',
                            save_strategy='steps',
                            save_steps=100,
                            save_total_limit=10,
                            bf16=True,
                            learning_rate=0.00001,
                            lr_scheduler_type='cosine',
                            remove_unused_columns=False,
                            dataloader_num_workers=8,
                            dataloader_pin_memory=True)
    
    train_dataset = OnPolicyDataset('data/train_data.json', tokenizer, args)
    data_collator = DefaultDataCollator()
    
    trainer = KGTrainer(model=model,
                        teacher_model=teacher_model,
                        args=args, 
                        train_dataset=train_dataset, 
                        processing_class=tokenizer, 
                        data_collator=data_collator)
    
    trainer.train(resume_from_checkpoint=False)
    trainer.save_model('./saves')
    trainer.save_state()
    
    
      
    