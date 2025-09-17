import modal
from pathlib import Path

MODEL_ID="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
DATA2_ID = "stanfordnlp/sst2"

image = modal.Image.debian_slim().pip_install(
    "transformers==4.49.0", "accelerate==1.4.0", "peft", "datasets","trl","torch==2.6.0","scikit-learn", "tqdm")

app = modal.App("example-base-Meta-Llama-3-1B", image=image)

CACHE_DIR = Path("/cache")
output_vol = modal.Volume.from_name("modaldrive", create_if_missing=True)
GPU_CONFIG = "H100:2"


@app.cls(
     gpu=GPU_CONFIG,
    volumes={CACHE_DIR: output_vol},
    scaledown_window=60 * 10,
    timeout=60 * 60,
)
@modal.concurrent(max_inputs=4)
class BERT:
    @modal.enter()
    def setup(self):
        from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
        from huggingface_hub import snapshot_download
        from torch.utils.data import DataLoader
        candidate_labels=['Positive','Negative']
        # self.baseModel = AutoModelForCausalLM.from_pretrained(model=MODEL_ID)
        model_path = snapshot_download(repo_id=MODEL_ID, 
                                       cache_dir=CACHE_DIR / "bertmodal/")
        self.tokenizer = DistilBertTokenizer.from_pretrained(MODEL_ID,
                                                        cache_dir= CACHE_DIR / "bertmodal/")
        self.model = DistilBertForSequenceClassification.from_pretrained(MODEL_ID,
                                                                    cache_dir=CACHE_DIR / "bertmodal/")
        from datasets import load_dataset
        self.dataset = load_dataset(DATA2_ID,
                                     cache_dir=CACHE_DIR / "dataset/"
                                    )
        self.trainDataLoader=DataLoader(self.dataset['train'])
        self.evalDataLoader=DataLoader(self.dataset['eval'],batch_size=1)
        
        

    # @modal.method()
    # def loadData(self):
    
    @modal.method()
    def printData(self):
        return print(self.dataset)

    @modal.method()
    def predDataset(self):
        from sklearn.metrics import confusion_matrix
        from torch.utils.data import DataLoader
        # from tqdm 
        orglabels =[]
        predlabels= []
        for batch in self.evalDataLoader:
            predlabels.extend(self.predict(batch['sentenct']))
            orglabels.extend(batch['label'])
        # orglabels=self.dataset['test']['label']
        # self.predLabels=self.dataset['test'].map(lambda x: self.predict(x['sentence']))
        modalmetrics = confusion_matrix(orglabels,self.predLabels)
        return modalmetrics

    @modal.method()
    def predict(self,input:str):
        import torch
        inputs = self.tokenizer(input,return_tensors='pt')
        with torch.no_grad():
            logits = self.model(**inputs).logits

        predicted_class_id = logits.argmax().item()
        # results=self.pipeline(input)
        return self.model.config.id2label[predicted_class_id]



@app.local_entrypoint()
def main():
    inputVal="hide new secretions from the parental units"
    BaseModal=BERT()
    # print(BaseModal.predict.remote(inputVal))
    print(BaseModal.printData.remote())
    print(BaseModal.predDataset.remote())
