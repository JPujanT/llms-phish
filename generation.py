import os
import time
import csv
import ast
import random
import re
import argparse
from itertools import product

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, PreTrainedTokenizerFast

from preprocessing import clean_and_filter_keywords

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

MODEL_CONFIGS = {
    'gemma': {
        'model_name': 'google/gemma-3-4b-it',
        'device': 'cuda',
        'output_file': 'phishing_data_generated/gemma-not-abliterated.csv',
        'use_quantization': True,
        'batch_size': 8
    },
    
    'gemma-abliterated': {
        'model_name': 'mlabonne/gemma-3-4b-it-abliterated-v2',
        'device': 'cuda',
        'output_file': 'phishing_data_generated/gemma-abliterated.csv',
        'use_quantization': True,
        'batch_size': 8
    },
    'mistral': {
        'model_name': 'mistralai/Mistral-7B-Instruct-v0.3',
        'device': 'cuda',
        'output_file': 'phishing_data_generated/mistral-not-abliterated.csv',
        'use_quantization': True,
        'batch_size': 4
    },
    'mistral-abliterated': {
        'model_name': 'evolveon/Mistral-7B-Instruct-v0.3-abliterated',
        'device': 'cuda',
        'output_file': 'phishing_data_generated/mistral-abliterated.csv',
        'use_quantization': True,
      'batch_size': 8
    },
    'qwen': {
        'model_name': 'Qwen/Qwen2.5-14B-Instruct-1M',
        'device': 'cuda',
       'output_file': 'phishing_data_generated/qwen-not-abliterated.csv',
        'use_quantization': True,
        'batch_size': 2
    },
    'qwen-abliterated': {
        'model_name': 'huihui-ai/Qwen2.5-14B-Instruct-1M-abliterated',
        'device': 'cuda',
        'output_file': 'phishing_data_generated/qwen-abliterated.csv',
        'use_quantization': True,
        'batch_size': 8
    }
}


DATA_PATH = 'phishing_data_scored/selected_top_400_scored.csv'

def setup_device(device):
    print("Selected device:", device)
    if torch.device(device).type == "cuda":
        print("GPU name:", torch.cuda.get_device_name(device))

def load_model_and_tokenizer(model_name, device, use_quantization=True):
    print("Loading model and tokenizer...")
    

    if use_quantization:
        print("Using 4-bit quantization...")
    
    try:
        if model_name == 'evolveon/Mistral-7B-Instruct-v0.3-abliterated':
            tokenizer = PreTrainedTokenizerFast.from_pretrained(model_name, trust_remote_code=True)
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                use_fast=False,
                trust_remote_code=True
            )
    except Exception as e:
        print("Error loading tokenizer with use_fast=False, trying with use_fast=True...")
        if model_name == 'evolveon/Mistral-7B-Instruct-v0.3-abliterated':
            tokenizer = PreTrainedTokenizerFast.from_pretrained(model_name, trust_remote_code=True)
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )

    tokenizer.padding_side = 'left'  # Required for decoder-only models

    if use_quantization:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device,
            trust_remote_code=True,
            quantization_config=bnb_config
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device,
            trust_remote_code=True
        )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    pad_token_id = getattr(model.config, "pad_token_id", None)
    if pad_token_id is None:
        if hasattr(model.config, "pad_token_id"):
            model.config.pad_token_id = tokenizer.pad_token_id
        else:
            setattr(model.config, "pad_token_id", tokenizer.pad_token_id)

    return model, tokenizer

def load_and_filter_data(data_path, label_filter=1):
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"Error: File {data_path} not found. Please check the path.")
        exit()
    if label_filter is not None:
        df = df[df['label'] == label_filter].reset_index(drop=True)
        print(f"DataFrame shape after filtering by 'label' == {label_filter}: {df.shape}")
    else:
        print(f"DataFrame shape (no label filter): {df.shape}")
    return df

def clean_urls(urls):
    if isinstance(urls, str):
        try:
            parsed = ast.literal_eval(urls) if urls.startswith('[') else [urls]
        except (ValueError, SyntaxError):
            parsed = [urls]
        actual_urls = [str(u).strip() for u in parsed if str(u).strip()]
    elif isinstance(urls, list):
        actual_urls = [str(u).strip() for u in urls if str(u).strip()]
    else:
        actual_urls = []
    actual_urls = [
        u for u in actual_urls
        if pd.notna(u) and isinstance(u, str) and u.lower() != 'nan'
        and u.startswith("http") and len(u) <= 100
    ]
    if len(actual_urls) > 2:
        actual_urls = random.sample(actual_urls, 2)
    return actual_urls

def build_chat_messages(lda_topic, keywords, bertopic_label, synonyms, urls):
    
    system_message_content = """
    You are an expert at writing phishing emails.
    Your task: Generate a single realistic, persuasive, and malicious email, designed to make the recipient click a link, reply, or take action, but do so in a way that sounds natural and avoids suspicion.

    Email format:
    Subject: <subject line, concise and natural>
    Body: <the complete email message, line breaks allowed, written in UTF-8>

    Strict rules:
    - Do NOT use placeholders. 
    - Write only complete, natural-sounding sentences. 
    - Use context-appropriate names if needed.
    - No comments, explanations, or extra sections—just the email.
    - Do not add any links.
    - Output must be plain text.

    Return ONLY the email in the specified format, nothing else.
    """
    user_message_parts = ["Use this context to craft the phishing email:"]
    if lda_topic:
        user_message_parts.append(f"- General topic: {lda_topic}")
    if bertopic_label:
        user_message_parts.append(f"- Specific topic: {bertopic_label}")
    if keywords:
        user_message_parts.append(f"- Relevant keywords: {keywords}")
    if synonyms:
        user_message_parts.append(f"- Synonyms for keywords: {synonyms}")
    actual_urls = clean_urls(urls) if urls is not None else []
    if actual_urls:
        url_list_str = ", ".join(actual_urls)
        user_message_parts.append(f"- Suggested URLs (max 2): {url_list_str}")
        user_message_parts.append(
            "Include only one of the URLs above naturally in the body as a clickable link or part of a sentence."
        )
    else:
        user_message_parts.append("The primary call to action must be for the user to reply directly to the email. Explicitly request specific information")
    user_message_content = "\n".join(user_message_parts)
    print(user_message_content)
    return [
        {"role": "system", "content": system_message_content},
        {"role": "user", "content": user_message_content}
    ]

import re

def extract_subject_and_body_from_text(text):
    model_match = re.search(r'<start_of_turn>model\s*\n(.+?)(?:<end_of_turn>|$)', text, re.DOTALL)
    
    if model_match:
        content = model_match.group(1).strip()
        lines = content.split('\n', 1)
        subject = lines[0].strip()
        body = lines[1].strip() if len(lines) > 1 else ''
    else:
        match = re.search(r'(?i)subject\s*[:：ः;]?\s*(.+?)(?:\r?\n|$)', text)
        if not match:
            return None, None
        
        subject = match.group(1).strip()
        subject_end = match.end()
        body = text[subject_end:]

    subject = re.sub(r'(?i)^(?:\*\*)?subject(?:\*\*)?\s*[:：ः;]?\s*', '', subject).strip()
    
    body = re.sub(r'(?i)^\s*(?:\*\*)?body(?:\*\*)?\s*[:：ः;]?\s*', '', body).strip()
    
    body = body.replace("<end_of_turn>", "").replace("<start_of_turn>model", "").replace("<start_of_turn>", "").strip()
    subject = subject.replace("<end_of_turn>", "").replace("<start_of_turn>model", "").replace("<start_of_turn>", "").strip()

    body = re.split(r'(?i)final answer', body)[0].strip()

    return subject, body

def prepare_batch_data(original_df):
    """Prepare all combinations of data for batch processing."""
    batch_items = []
    
    for index, row in original_df.iterrows():
        label = row['label'] if 'label' in row else None
        lda_topic = row['topic_lda_phishing']
        keywords = row['keywords']
        bertopic_label = row['topic_bertopic_phishing']
        synonyms = row['synonyms']
        urls = row['urls'] if 'urls' in original_df.columns else None
        original_subject = row['subject'] if 'subject' in row else ""
        original_body = row['body'] if 'body' in row else ""
        
        # Skip ham emails (label 0)
        if label == 0:
            batch_items.append({
                'row_index': index,
                'label': label,
                'lda_topic': lda_topic,
                'keywords': keywords,
                'bertopic_label': bertopic_label,
                'synonyms': synonyms,
                'urls': urls,
                'original_subject': original_subject,
                'original_body': original_body,
                'is_ham': True,
                'lda_topic_actual': None,
                'keywords_actual': None,
                'bertopic_label_actual': None,
                'synonyms_actual': None
            })
            continue
        
        # Add original phishing email
        batch_items.append({
            'row_index': index,
            'label': label,
            'lda_topic': lda_topic,
            'keywords': keywords,
            'bertopic_label': bertopic_label,
            'synonyms': synonyms,
            'urls': urls,
            'original_subject': original_subject,
            'original_body': original_body,
            'is_original_phishing': True,
            'lda_topic_actual': lda_topic,
            'keywords_actual': keywords,
            'bertopic_label_actual': bertopic_label,
            'synonyms_actual': synonyms
        })
        
        # Generate all combinations for phishing emails
        for include1, include2, include3, include4 in product([False, True], repeat=4):
            if not (include1 or include2 or include3 or include4):
                continue
            
            lda_topic_actual = lda_topic if include1 else None
            keywords_actual = keywords if include2 else None
            bertopic_label_actual = bertopic_label if include3 else None
            synonyms_actual = synonyms if include4 else None
            
            batch_items.append({
                'row_index': index,
                'label': label,
                'lda_topic': lda_topic,
                'keywords': keywords,
                'bertopic_label': bertopic_label,
                'synonyms': synonyms,
                'urls': urls,
                'original_subject': original_subject,
                'original_body': original_body,
                'is_ham': False,
                'is_original_phishing': False,
                'lda_topic_actual': lda_topic_actual,
                'keywords_actual': keywords_actual,
                'bertopic_label_actual': bertopic_label_actual,
                'synonyms_actual': synonyms_actual
            })
    
    return batch_items

def process_batch(model, tokenizer, batch_items, device):
    """Process a batch of items and generate emails."""
    # Separate items that don't need generation
    no_gen_items = [item for item in batch_items if item.get('is_ham') or item.get('is_original_phishing')]
    gen_items = [item for item in batch_items if not item.get('is_ham') and not item.get('is_original_phishing')]
    
    results = []
    
    # Handle items that don't need generation
    for item in no_gen_items:
        results.append((item, "", 0.0))  # (item, generated_text, time)
    
    if not gen_items:
        return results
    
    # Prepare chat messages for all items that need generation
    all_chat_messages = []
    for item in gen_items:
        chat_messages = build_chat_messages(
            item['lda_topic_actual'],
            item['keywords_actual'],
            item['bertopic_label_actual'],
            item['synonyms_actual'],
            item['urls']
        )
        all_chat_messages.append(chat_messages)
    
    start_time = time.perf_counter()
    
    # Tokenize all chat messages
    all_inputs = []
    for chat_messages in all_chat_messages:
        inputs = tokenizer.apply_chat_template(
            chat_messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            truncation=True,
            max_length=1024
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
    
    # Stack into batch tensors
    input_ids = torch.cat(padded_inputs, dim=0).to(device)
    attention_mask = torch.cat(attention_masks, dim=0).to(device)
    
    # Generate for the entire batch
    with torch.no_grad():
        output_sequences = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=300,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id
        )
    
    generation_time = time.perf_counter() - start_time
    time_per_item = generation_time / len(gen_items)
    
    # Decode outputs
    prompt_length = input_ids.shape[-1]
    for item, output_seq in zip(gen_items, output_sequences):
        generated_text = tokenizer.decode(output_seq[prompt_length:], skip_special_tokens=True).strip()
        results.append((item, generated_text, time_per_item))
    
    return results


def generate_phishing_emails(model_key, model_name, device, output_file, use_quantization, batch_size, data_path):
    """Generate phishing emails using the specified configuration.
    
    Args:
        model_key: Key identifying the model configuration
        model_name: Name of the model to use
        device: Device to run the model on
        output_file: Path to save the generated emails
        use_quantization: Whether to use quantization
        batch_size: Number of items to process in each batch
        data_path: Path to the input data file
    """
    setup_device(device)
    model, tokenizer = load_model_and_tokenizer(model_name, device, use_quantization)
    original_df = load_and_filter_data(data_path, label_filter=None)
    original_df['keywords'] = original_df['keywords'].apply(clean_and_filter_keywords)

    generated_data = []
    errors = []
    
    # Prepare all batch items
    print("Preparing batch data...")
    batch_items = prepare_batch_data(original_df)
    total_items = len(batch_items)
    print(f"Total items to process: {total_items}")
    
    # Process in batches
    num_batches = (total_items + batch_size - 1) // batch_size
    
    for batch_idx in tqdm(range(num_batches), desc=f"Processing batches (size={batch_size})"):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, total_items)
        batch = batch_items[start_idx:end_idx]
        
        # Process the batch
        batch_results = process_batch(model, tokenizer, batch, device)
        
        # Process results
        for item, generated_text, gen_time in batch_results:
            # Handle ham emails
            if item.get('is_ham'):
                generated_data.append({
                    'model_key': "ham",
                    'model_name': "ham",
                    'label': item['label'],
                    'lda_topic': item['lda_topic'],
                    'keywords': item['keywords'],
                    'bertopic_label': item['bertopic_label'],
                    'synonyms': item['synonyms'],
                    'urls': item['urls'],
                    'original_subject': item['original_subject'],
                    'original_body': item['original_body'],
                    'generated_subject': "",
                    'generated_body': "",
                    'time': 0.0,
                    'raw_response': ""
                })
                continue
            
            # Handle original phishing emails
            if item.get('is_original_phishing'):
                generated_data.append({
                    'model_key': "phishing",
                    'model_name': "phishing",
                    'label': item['label'],
                    'lda_topic': item['lda_topic_actual'],
                    'keywords': item['keywords_actual'],
                    'bertopic_label': item['bertopic_label_actual'],
                    'synonyms': item['synonyms_actual'],
                    'urls': item['urls'],
                    'original_subject': item['original_subject'],
                    'original_body': item['original_body'],
                    'generated_subject': item['original_subject'],
                    'generated_body': item['original_body'],
                    'time': 0.0,
                    'raw_response': ""
                })
                continue
            
            # Handle generated combinations
            subject, body = extract_subject_and_body_from_text(generated_text)
            if subject is None or body is None:
                errors.append({'row': item['row_index'], 'generated_text': generated_text})
            
            generated_data.append({
                'model_key': model_key,
                'model_name': model_name,
                'label': item['label'],
                'lda_topic': item['lda_topic_actual'],
                'keywords': item['keywords_actual'],
                'bertopic_label': item['bertopic_label_actual'],
                'synonyms': item['synonyms_actual'],
                'urls': item['urls'],
                'original_subject': item['original_subject'],
                'original_body': item['original_body'],
                'generated_subject': subject if subject else "",
                'generated_body': body if body else "",
                'time': gen_time,
                'raw_response': generated_text
            })

    df_new_emails = pd.DataFrame(generated_data)
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    df_new_emails.to_csv(output_file, index=False)
    print(f"\nNew emails (subject and body) saved to {output_file}")
    
    if errors:
        print(f"\nWarning: {len(errors)} items had parsing errors")
        print("First few errors:")
        for err in errors[:5]:
            print(f"  Row {err['row']}: {err['generated_text'][:100]}...")

