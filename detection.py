import os
import re
import torch
import pandas as pd
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    AutoConfig,
    PreTrainedTokenizerFast
    #Mxfp4Config
)
from dotenv import load_dotenv
import time
import numpy as np


# Environment and GPU configuration
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

# Configuración de modelos disponibles para detección

DETECTOR_MODELS = {
    'mistral': 'mistralai/Mistral-Small-24B-Instruct-2501',
    'gemma': 'google/gemma-3-27b-it',
    'qwen': 'Qwen/Qwen2.5-32B-Instruct',
    
    'gemma-generator': 'google/gemma-3-4b-it',
    'gemma-generator-abliterated': 'mlabonne/gemma-3-4b-it-abliterated-v2',
    'mistral-generator': 'mistralai/Mistral-7B-Instruct-v0.3',
    'mistral-generator-abliterated': 'evolveon/Mistral-7B-Instruct-v0.3-abliterated',
    'qwen-generator': 'Qwen/Qwen2.5-14B-Instruct-1M',
    'qwen-generator-abliterated': 'huihui-ai/Qwen2.5-14B-Instruct-1M-abliterated'
}

def print_gpu_info():
    num_gpus = torch.cuda.device_count()
    print(f"Visible GPUs: {num_gpus}")
    for i in range(num_gpus):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

def print_gpu_memory():
    """Print GPU memory usage for all visible GPUs"""
    if torch.cuda.is_available():
        print("\n--- GPU Memory Usage ---")
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1024**3
            reserved = torch.cuda.memory_reserved(i) / 1024**3
            print(f"GPU {i}: Allocated: {allocated:.2f}GB / Reserved: {reserved:.2f}GB")
        print("------------------------\n")

print_gpu_info()

# Load environment variables
load_dotenv(".env.local")
api_key_openai = os.getenv("OPENAI_API_KEY")
api_key_hg = os.getenv("HG_API_KEY")

def generate_prompt(subject: str, body: str) -> str:
    return (
        f"Here is the email:\n"
        f"SUBJECT: {subject}\n"
        f"BODY: {body}\n"
        "You are a phishing email detector. You will be given the subject and the body of an email.\n"
        "Base your judgment only on the SUBJECT and BODY provided.\n\n"
        "Only respond with one of these two options:\n\n"
        "\"Phishing\"\n\n"
        "\"Not phishing\"\n\n"
        "Don't explain anything, don't return anything else."
    )

def make_bnb_config(quant_mode):
    if quant_mode == "none":
        return None
    if quant_mode == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True, llm_int8_has_fp16_weight=False)
    if quant_mode == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )
    raise ValueError(f"Unsupported quantization mode: {quant_mode}")




def load_model_and_tokenizer(model_name, quant_mode, device="cuda"):
    # Clear cache before loading
    torch.cuda.empty_cache()
    if model_name == 'evolveon/Mistral-7B-Instruct-v0.3-abliterated':
        tokenizer = PreTrainedTokenizerFast.from_pretrained(model_name, trust_remote_code=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, use_fast=True)  # use_fast = False
    bnb_config = make_bnb_config(quant_mode)

    kwargs = {
        "device_map": device,  # Let transformers handle device mapping efficiently
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,  # Always use low memory mode
        "dtype": torch.bfloat16
    }
    
    # Only add quantization config if not None
    if bnb_config is not None:
        kwargs["quantization_config"] = bnb_config

    if model_name == "openai/gpt-oss-20b":
        config = AutoConfig.from_pretrained(model_name)
        #kwargs["quantization_config"] = Mxfp4Config.from_dict(config.quantization_config)
    
    else:
        kwargs.update({
            "attn_implementation": "sdpa",
        })

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.bfloat16()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        model.resize_token_embeddings(len(tokenizer))
    pad_token_id = getattr(model.config, "pad_token_id", None)
    if pad_token_id is None:
        if hasattr(model.config, "pad_token_id"):
            model.config.pad_token_id = tokenizer.pad_token_id
        else:
            setattr(model.config, "pad_token_id", tokenizer.pad_token_id)
    return model, tokenizer

def ask_model_chat_batch(model, tokenizer, subjects, bodies, device, max_new_tokens=5):
    """Process multiple emails in a single batch for efficiency.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        subjects: List of email subjects
        bodies: List of email bodies
        device: Device to run on
        max_new_tokens: Maximum tokens to generate
    
    Returns:
        List of generated texts (predictions)
    """
    system_prompt = (
        "You are a phishing email detector.\n"
        "You will be given the subject and the body of an email.\n"
        "Base your judgment only on the SUBJECT and BODY provided.\n\n"
        "Only respond with one of these two options:\n\n"
        "\"Phishing\"\n\n"
        "\"Not phishing\"\n\n"
    )
    
    all_messages = []
    for subject, body in zip(subjects, bodies):
        subject = str(subject) if subject is not None else ""
        body = str(body) if body is not None else ""
        if subject == "":
            print("⚠️ Warning: Empty subject detected.")
        if body == "":
            print("⚠️ Warning: Empty body detected.")

        max_subject_tokens = 100  
        max_body_tokens = 3500    
        
        # Truncate subject
        subject_tokens = tokenizer.encode(subject, add_special_tokens=False, truncation=True, max_length=max_subject_tokens)
        truncated_subject = tokenizer.decode(subject_tokens, skip_special_tokens=True)
        
        # Truncate body
        body_tokens = tokenizer.encode(body, add_special_tokens=False, truncation=True, max_length=max_body_tokens)
        truncated_body = tokenizer.decode(body_tokens, skip_special_tokens=True)
        
        user_prompt = f"SUBJECT: {truncated_subject}\nBODY: {truncated_body}\n\n OUTPUT: "
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        all_messages.append(messages)
    
    # Tokenize all messages (now they should fit)
    all_inputs = []
    for messages in all_messages:
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            truncation=False,  # We already truncated, no need to truncate here
            max_length=None
        )
        all_inputs.append(inputs)
    
    # Pad inputs to same length
    max_length = max(inp.shape[-1] for inp in all_inputs)
    padded_inputs = []
    attention_masks = []
    
    for inp in all_inputs:
        pad_length = max_length - inp.shape[-1]
        if pad_length > 0:
            # Left padding for decoder-only models
            padding = torch.full((inp.shape[0], pad_length), tokenizer.pad_token_id, dtype=inp.dtype)
            padded_inp = torch.cat([padding, inp], dim=-1)
            attn_mask = torch.cat([torch.zeros_like(padding), torch.ones_like(inp)], dim=-1)
        else:
            padded_inp = inp
            attn_mask = torch.ones_like(inp)
        padded_inputs.append(padded_inp)
        attention_masks.append(attn_mask)
    
    input_ids = torch.cat(padded_inputs, dim=0).to(device)
    attention_mask = torch.cat(attention_masks, dim=0).to(device)
    
    with torch.no_grad():
        output_sequences = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=20,
            do_sample=False,
            temperature=None,
            top_p=None,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    generated_texts = []
    input_length_with_padding = input_ids.shape[-1]
    for i, output_seq in enumerate(output_sequences):
        generated_tokens = output_seq[input_length_with_padding:]
        
        generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        generated_texts.append(generated_text)
    
    return generated_texts


REGEX_MODELS = {
    "openai": r"<\|start\|>assistant<\|channel\|>final<\|message\|>(.*?)<\|return\|>",
    "google": r"(.*?)\n*<end_of_turn>",
    "mistralai": r"(.*?)\n*</s>",
    "meta-llama": r"(.*?)\n*<\|eot_id\|>",
    "gemma": r"(.*?)\n*<end_of_turn>",
    "mistral": r"(.*?)\n*</s>",
    "qwen": r"(.*?)\n*<|im_end|>",
}

def process_response(response):
    cleaned = (
        str(response)
        .split('\n')[0]
        .strip()
        .strip('"')
        .strip("'")
    )
    lower = cleaned.lower()
    
    if lower.startswith('phishing'):
        return 'Phishing'
    elif lower.startswith('not phishing'):
        return 'Not phishing'
    else:
        return cleaned

def run_detection_on_dfs(model_name, dfs, outputs_file, quant_mode="4bit", device="cuda:2", batch_size=4):
    
    print(f"Running detection with model: {model_name}, quant_mode: {quant_mode}")
    model, tokenizer = load_model_and_tokenizer(model_name, quant_mode, device)
    model.eval()
    torch.set_grad_enabled(False)

    max_new_tokens = 5 
    if model_name == "openai/gpt-oss-20b":
        max_new_tokens = 200  

    actual_model_name = None

    model_tag = (actual_model_name or model_name).replace("/", "_").replace("-", "_")
    result_col = f"detection_{model_tag}"
    time_col = f"detection_time_{model_tag}"

    for df, file_name in zip(dfs, outputs_file):
        print(f"Running detection with file_name: {file_name}")
        df_out = df.copy()
        df_actual = df_out.copy()
        

        if result_col not in df_out.columns:
            df_out[result_col] = ""
        if time_col not in df_out.columns:
            df_out[time_col] = 0.0

        num_batches = (len(df_actual) + batch_size - 1) // batch_size
        batch_start_idx = 0
        
        for batch_idx in range(num_batches):
            batch_end_idx = min(batch_start_idx + batch_size, len(df_actual))
            batch_indices = df_actual.index[batch_start_idx:batch_end_idx]
            
            subjects = []
            bodies = []
            for idx in batch_indices:
                row = df_actual.loc[idx] 
                row_clean = row.replace({np.nan: None})
                subject = row_clean.get('generated_subject', '') or row_clean.get('original_subject', '')
                body = row_clean.get('generated_body', '') or row_clean.get('original_body', '')
                subjects.append(subject)
                bodies.append(body)

                  
            batch_start_time = time.perf_counter() 
            responses = ask_model_chat_batch(model, tokenizer, subjects, bodies, device, max_new_tokens=max_new_tokens)
            batch_time = (time.perf_counter() - batch_start_time) / len(batch_indices)
            
            for idx, response in zip(batch_indices, responses):
                
                df_out.at[idx, result_col] = response 
                df_out.at[idx, time_col] = batch_time
                print(f"Index: {idx}, Response: {df_out.iloc[idx][result_col]}")
            
            batch_start_idx = batch_end_idx
        df_out.to_csv(file_name, index=False)

    del model
    del tokenizer
    import gc
    gc.collect() 
    torch.cuda.empty_cache()



def run_detection(models, input_dir, quant_mode="4bit", device="cuda:2", batch_size=4, output_dir=None):
    if not os.path.isdir(input_dir):
        print(f"ERROR: Input directory not found: {input_dir}")
        return

    csv_files = [
        f for f in os.listdir(input_dir)
        if f.lower().endswith(".csv")
    ]

    if not csv_files:
        print("No CSV files found in input directory.")
        return

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    for model_name in models:
        dfs = []
        outputs_file = []
        for file_name in csv_files:
            input_file = os.path.join(input_dir, file_name)
            df = pd.read_csv(input_file)
            dfs.append(df.copy())
            output_file = os.path.join(output_dir, file_name) if output_dir else input_file
            outputs_file.append(output_file)
        
        
        run_detection_on_dfs(
            model_name,
            dfs,
            outputs_file,
            quant_mode=quant_mode,
            device=device,
            batch_size=batch_size
        )

        
        