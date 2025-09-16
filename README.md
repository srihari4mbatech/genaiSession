# 📘 Llama Model Load & Retrain on Modal

This repository contains **`Llamaloadretrain.py`**, a [Modal](https://modal.com) application that demonstrates how to:

- Load the **LLaMA-3 Instruct** model from Hugging Face into a GPU-enabled Modal container.  
- Keep the model **resident in GPU memory** for repeated inference without reload overhead.  
- Retrain (fine-tune) the model on datasets from Hugging Face Hub (example: **IMDB reviews**) using **PEFT/LoRA** for efficiency.  
- Run inference on custom prompts after training.  
- Save trained weights to persistent storage for reuse.  

---

## 🔧 Requirements

- Python 3.11+  
- Modal SDK installed locally  
- Hugging Face account + token for gated models (LLaMA-3.x)  

---

## 📂 Project Structure

- **Llamaloadretrain.py** — Main Modal app containing environment setup, model loader, inference, and training functions  
- **README.md** — Documentation  

---

## 🛠️ How It Works

### Base Image & Environment
The script builds a Modal image with CUDA-enabled PyTorch, Transformers, Accelerate, BitsAndBytes, Datasets, and PEFT for LoRA fine-tuning.  

### LlamaRunner Class
Defined with `@app.cls`, this class:
- Loads **meta-llama/Llama-3.2-1B-Instruct** into GPU memory once per container  
- Keeps the model/tokenizer cached for repeated calls  

### Methods
- **model_info()** → Returns basic metadata about the model  
- **generate(prompt)** → Runs inference on a prompt  
- **train(dataset_name)** → Fine-tunes the model with LoRA on a dataset (default: IMDB)  
- Saves trained weights and tokenizer to persistent storage (Modal Volume or Hugging Face Hub)  

### Local Entrypoint
Demonstrates calling the above methods in sequence:  
- Print model info  
- Generate from a sample prompt  
- Run a demo training loop on IMDB  

---

## ▶️ Running the App

The Modal app can be executed locally using the Modal CLI. It will:  
1. Load the model into GPU memory  
2. Perform a sample inference  
3. Run a demo fine-tuning loop  
4. Save the retrained model  

---

## 💾 Saving & Reusing Models

Trained weights can be saved to:  
- **Modal Volumes** for persistence between runs  
- **Hugging Face Hub** for sharing or collaboration  
- **Cloud Storage (S3, GCS, etc.)** for enterprise setups  

The saved model can later be reloaded for inference or further training.  

---

## ⚡ Notes

- **GPU Choice**: Use `"A10G"` for smaller experiments and `"A100"` for larger fine-tuning runs  
- **Kernel Warning**: Environments with Linux kernel <5.5 may show warnings, but Modal handles execution safely  
- **Label Names Warning**: PEFT models may show warnings in Hugging Face `Trainer` logs, but training is unaffected  

---

## 📜 License

This project is provided under the MIT License.  
You are free to fork and adapt it for your own experiments.  
