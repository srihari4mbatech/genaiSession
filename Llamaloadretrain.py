import modal
from pathlib import Path

MODEL_ID = "NousResearch/Meta-Llama-3-8B"
VOL_MOUNT_PATH = Path("/vol")
MODEL_REVISION = "315b20096dc791d381d514deb5f8bd9c8d6d3061"

image = modal.Image.debian_slim().pip_install(
    "transformers==4.49.0", "accelerate==1.4.0", "peft", "datasets","trl","torch==2.6.0")
image.pip_install("pip",extra_options="--upgrade")
# image.pip_install(
#     "transformers==4.49.0", "accelerate==1.4.0", "peft", "datasets","trl")
output_vol = modal.Volume.from_name("finetune-volume", create_if_missing=True)

app = modal.App("example-base-Meta-Llama-3-1B", image=image)

GPU_CONFIG = "H100:2"

CACHE_DIR = "/cache"
cache_vol = modal.Volume.from_name("hf-hub-cache", create_if_missing=True)


@app.cls(
    gpu=GPU_CONFIG,
    volumes={CACHE_DIR: cache_vol},
    scaledown_window=60 * 10,
    timeout=60 * 60,
)
@modal.concurrent(max_inputs=15)
class Model:
    @modal.enter()
    def setup(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig

        from huggingface_hub import snapshot_download
        from datasets import load_dataset, DatasetDict

        # Download the model to the cache directory
        model_path = snapshot_download(repo_id=MODEL_ID, cache_dir=CACHE_DIR)

        print(f"Model downloaded to: {model_path}")

        # Specify cache directory if needed
        # model = AutoModelForCausalLM.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
        # # config_8bit = BitsAndBytesConfig(load_in_8bit=True)
        self.baseModal= AutoModelForCausalLM.from_pretrained(
                                                  MODEL_ID,
                                                #   type=torch.float16,
                                                #   quantization_config=config_8bit,
                                                  device_map= "auto",
                                                  torch_dtype=torch.bfloat16,
                                                  trust_remote_code =True
                                                  )

        dataset= load_dataset("MattCoddity/dockerNLcommands")
        train_val_split = dataset['train'].train_test_split(test_size=0.2, seed=42)
        fmtDataset= DatasetDict(
            {'train': train_val_split['train'],
             'validation': train_val_split['test']}
        )


        

        def to_chat_template(example):
            messages = [

                        {"role": 'system','content':example['instruction']},
                        {"role": 'user','content':example['input']},
                        {"role": 'assistant','content':example['output']}

                        ]
            return {'text':messages}
        
        # def apply_chat_temp(example,tokenizer_instance):
        #         new_text = tokenizer_instance.apply_chat_template(example['text'],tokenize=False)
        #         return {'text':new_text}
        
        # def tokenize_fn(example,tokenizer_instance):
        #     return tokenizer_instance(example['text'])
        tokenizer.chat_template = (
            "{% for m in text %}"
            "{% if m['role'] == 'system' %}System: {{ m['content'] }}\n"
            "{% elif m['role'] == 'user' %}User: {{ m['content'] }}\n"
            "{% elif m['role'] == 'assistant' %}Assistant: {{ m['content'] }}\n"
            "{% endif %}"
            "{% endfor %}"
        )

        fmtDataset = fmtDataset.map(to_chat_template)
        # print(fmtDataset['train']['text'][0])
        fmtDataset = fmtDataset.map(lambda x:{"text":tokenizer.apply_chat_template(x['text'], tokenize=False)})
        # print("Raw dataset columns:", fmtDataset["train"].column_names)
        self.fmtDatasetTokenized = fmtDataset.map( lambda x: tokenizer(x['text']),remove_columns=['input', 'output', 'instruction'])
        # fmtDataset= fmtDataset.map(apply_chat_temp,
        #                            fn_kwargs={"tokenizer_instance":tokenizer})
        # fmtDatasetTokenized=fmtDataset.map(tokenize_fn,
        #                                    fn_kwargs={"tokenizer_instance":tokenizer},
        #                                    batch=True,
        #                                    remove_columns=['input', 'output', 'instruction', 'text'])


        from transformers import DataCollatorForLanguageModeling
        self.data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False,return_tensors="pt")
        tokenizer.pad_token = tokenizer.eos_token
        self.tokenizer = tokenizer

        from torch.utils.data import DataLoader


        self.data_loader = DataLoader(
            self.fmtDatasetTokenized['train'],
            batch_size=2,
            collate_fn=self.data_collator
        )

    #     for step, batch in enumerate(data_loader):
    #         print(f"Batch {step}")
    #         print("input_ids.shape:", batch["input_ids"].shape)

    #         print("attention_mask.shape:", batch["attention_mask"].shape)


    # if step >= 3:
    #     break
        self.pipeline = pipeline(
            "text-generation",
            model=self.baseModal,
            tokenizer=self.tokenizer,
            model_kwargs={"torch_dtype": torch.bfloat16},
            device_map="auto",
        )
  
        

    @modal.method()
    def assignParameter(self):
        from peft import  LoraConfig, get_peft_model
        import copy
        self.baseModal_clone = copy.deepcopy(self.baseModal)
        self.lora_config = LoraConfig(
                         r= 64,
                         lora_alpha = 32,
                         target_modules = ["q_proj","v_proj"],
                         lora_dropout = 0.05,
                         bias = "none",
                         task_type = "CAUSAL_LM"
                        )
        
    
    @modal.method()
    def retrainModal(self):
        from peft import  LoraConfig, get_peft_model, PeftModel
        from trl import SFTTrainer
        # from peft import 
        from transformers import TrainingArguments
        self.baseModal_lora = get_peft_model(self.baseModal_clone,self.lora_config)
        self.training_args = TrainingArguments(
                                  output_dir = "./resutls",
                                  per_device_train_batch_size = 2,
                                  per_device_eval_batch_size = 2,
                                  eval_steps = 10,
                                  eval_strategy = "steps",
                                  save_steps = 20,
                                  save_strategy = "steps",
                                  # num_train_epochs = 1,
                                  max_steps = 60,
                                  learning_rate = 3e-5,
                                  weight_decay = 0.01,
                                  warmup_steps = 5,
                                  fp16 = True,
                                  gradient_accumulation_steps = 4,
                                  optim = "adamw_torch",
                                  logging_steps = 10,
                                  report_to = "none"
                                  )
        trainer = SFTTrainer(
                     model =self.baseModal_lora,
                     train_dataset =self.fmtDatasetTokenized['train'],
                     eval_dataset = self.fmtDatasetTokenized['validation'],
                     args = self.training_args,
                     data_collator= self.data_collator,
                    #  tokenizer = tokenizer
                    processing_class = self.tokenizer, # in tne new version 
                    )

        trainer.train()
        lora_path = "./lora_adapters"
        self.baseModal_lora.save_pretrained(lora_path)
        base_model =PeftModel.from_pretrained(self.baseModal,lora_path)
        self.base_model = base_model.merge_and_unload()
        self.base_model.save_pretrained(str(VOL_MOUNT_PATH / "model"))
        self.tokenizer.save_pretrained(str(VOL_MOUNT_PATH / "tokenizer"))
        print("✅ Training complete. Model saved to")
        return {"status": "success"}
        

    @modal.method()
    def generate(self, input: str):
        return self.pipeline(input)
    
    @modal.method()
    def generateRetrained(self, input: str):
        from transformers import pipeline
        import torch
        self.pipelinenew = pipeline(
            "text-generation",
            model=self.base_model,
            tokenizer=self.tokenizer,
            model_kwargs={"torch_dtype": torch.bfloat16},
            device_map="auto",
        )
        return self.pipelinenew(input)
    
    @modal.method()
    def training(self):
         pass


@app.cls(volumes={VOL_MOUNT_PATH: output_vol})
class Summarizer:
    @modal.enter()
    def load_model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        import torch

        # Load saved tokenizer and finetuned from training run
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID, cache_dir=VOL_MOUNT_PATH / "tokenizer/"
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, cache_dir=VOL_MOUNT_PATH / "model/"
        )

        self.pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            model_kwargs={"torch_dtype": torch.bfloat16},
            device_map="auto",
        )

    # @modal.method()
    # def generate(self, input: str) -> str:
    #     return self.summarizer(input)[0]["summary_text"]
    
    @modal.method()
    def generate(self, input: str):
        return self.pipeline(input)

# ## Run the model
@app.local_entrypoint()
def main(prompt: str = None):
    if prompt is None:
        prompt = "Please show me the Docker containers that have exited and are related to the mongo image."
        BaseModal=Model()
        BaseModal.assignParameter.remote()
        results=BaseModal.retrainModal.remote()
        print(results)
        print(BaseModal.generate.remote(prompt))
        BaseModalRetraing=Summarizer()
        print(BaseModalRetraing.generate.remote(prompt))
    # print(Model().generate.remote(prompt))
    # Model().assignParameter.remote()
    # results = Model().retrainModal.remote()
    # print(results)