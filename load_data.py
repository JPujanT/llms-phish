# ============================================================================
# IMPORTS
# ============================================================================
from pathlib import Path
import random
import numpy as np
import kagglehub
import email
from email.policy import default
from bs4 import BeautifulSoup
import urllib.request
import pandas as pd
import requests
import re
import tarfile
import tempfile
from typing import List, Tuple


# ============================================================================
# CONFIGURATION & CONSTANTS
# ============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Data directory setup
DATA_DIR = Path(__file__).resolve().parent / "phishing_data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

print(f"Using data directory: {DATA_DIR}")

# Kaggle datasets configuration
DATASETS = [
    {
        "kaggle_handle": "naserabdullahalam/phishing-email-dataset",
        "files": [
            ("CEAS_08.csv", "ceas_08.csv"),
            ("Enron.csv", "enron.csv"),
            ("Ling.csv", "ling.csv")
        ]
    },
    {
        "kaggle_handle": "imdeepmind/preprocessed-trec-2007-public-corpus-dataset",
        "files": [("processed_data.csv", "trec_2007.csv")]
    }
]


# ============================================================================
# COMPILED REGEX PATTERNS (Global for maximum speed)
# ============================================================================

# Pattern for cleaning technical MIME and boundary junk
PATTERN_TECHNICAL_JUNK = re.compile(
    # --- BLOCK 1: MIME technical junk and boundaries ---
    r'(?:This is a multi-part message in MIME format\.?)|'
    r'(?:[-]{2,}[A-Za-z0-9=_\.-]{15,})|'
    
    # --- BLOCK 2: Embedded configuration ---
    r'(?:Content-Type:[\s\S]*?Content-Transfer-Encoding:[\w-]+)|'
    r'(?:Content-Transfer-Encoding:\s*[\w-]+)|'

    # --- BLOCK 3: COMMON HEADERS (From, Date, Subject, etc.) ---
    r'(?:(?:From|Date|Subject|To|Cc|Bcc|Content-Type|MIME-Version|Return-Path|Received|Message-ID|X-[\w-]+):\s+'
    r'.*?'
    r'(?=\s(?:From|Date|Subject|To|Cc|Bcc|Content-Type|MIME-Version|Return-Path|Received|Message-ID|X-[\w-]+)|$))|'
    
    # --- BLOCK 4: Specific date with timezone case ---
    r'(?:Date:.*?[+-]\d{4})',
    
    flags=re.IGNORECASE | re.DOTALL | re.MULTILINE
)

# Pattern for reply headers like "On ... wrote:"
PATTERN_REPLY_HEADER = re.compile(r'^On\s.*wrote\s*:$', flags=re.IGNORECASE | re.MULTILINE)

# Pattern for detecting common header names indicating poor parsing
PATTERN_COMMON_HEADERS = re.compile(
    r'\b(?:From|To|Cc|Bcc|Subject|Date|Content-Type|MIME-Version|'
    r'Return-Path|Received|Message-ID|In-Reply-To|References|'
    r'Content-Transfer-Encoding|X-[\w-]+):\s*',
    flags=re.IGNORECASE
)


# ============================================================================
# HTML & TEXT CLEANING UTILITIES
# ============================================================================

def clean_html(html_content):
    """Cleans HTML content and returns plain text."""
    if not html_content: 
        return ""
    try:
        soup = BeautifulSoup(html_content, "html.parser")
        return soup.get_text(separator='\n', strip=True)
    except:
        return html_content


def clean_embedded_headers(text):
    """
    Optimized version that removes standard headers, MIME boundaries and encoding.
    Performs cleaning in single pass using compiled regex.
    """
    if not isinstance(text, str):
        return ""

    text = PATTERN_TECHNICAL_JUNK.sub(' ', text)
    text = PATTERN_REPLY_HEADER.sub(' ', text)
    text = text.replace('>', ' ')

    return " ".join(text.split())


def contains_poorly_parsed_headers(text):
    """
    Detects if text contains common header names,
    indicating poor email parsing.
    """
    if not isinstance(text, str) or len(text.strip()) == 0:
        return False
    
    return bool(PATTERN_COMMON_HEADERS.search(text))


# ============================================================================
# EMAIL PROCESSING UTILITIES
# ============================================================================

def get_priority_text(msg):
    """
    Extracts message body, prioritizing HTML over plain text.
    Handles Base64/Quoted-Printable decoding automatically.
    """
    body = ""
    
    if msg.is_multipart():
        html_candidate = None
        text_candidate = None

        for part in msg.walk():
            if part.get_content_maintype() == 'multipart':
                continue
            
            try:
                payload_bytes = part.get_payload(decode=True)
                if not payload_bytes: 
                    continue
                
                charset = part.get_content_charset() or 'utf-8'
                decoded_text = payload_bytes.decode(charset, errors='replace')
                
                content_type = part.get_content_type()
                
                if content_type == 'text/html':
                    html_candidate = decoded_text
                elif content_type == 'text/plain':
                    text_candidate = decoded_text
            except:
                continue

        if html_candidate:
            body = clean_html(html_candidate)
        elif text_candidate:
            body = text_candidate

    else:
        try:
            payload_bytes = msg.get_payload(decode=True)
            if payload_bytes:
                charset = msg.get_content_charset() or 'utf-8'
                content = payload_bytes.decode(charset, errors='replace')
                
                if msg.get_content_type() == 'text/html':
                    body = clean_html(content)
                else:
                    body = content
        except:
            pass

    return body.strip()


# ============================================================================
# MBOX FILE PROCESSING
# ============================================================================



def _separate_email_blocks_monkey(content: str) -> List[str]:

    blocks = []
    raw_blocks = content.split('\nFrom ')
    
    for i, block in enumerate(raw_blocks):
        if i == 0:
            blocks.append(block)
        else:
            blocks.append('From ' + block)
            
    return blocks

def _separate_email_blocks(lines: List[str]) -> List[str]:

    email_blocks = []
    current_email = []

    for line in lines:
        if line.startswith("From r") and len(current_email) > 0:
            email_blocks.append("".join(current_email))
            current_email = []
        current_email.append(line)
    
    if current_email:
        email_blocks.append("".join(current_email))
    
    return email_blocks


def _extract_email_from_block(raw_email: str, filename: str) -> dict:

    msg = email.message_from_string(raw_email, policy=default)
    x_uid = msg.get('X-UID')
    
    if not x_uid:
        return None
    
    subject = msg.get('Subject', '(No Subject)')
    body_accumulated = ""

    for part in msg.walk():
        if part.get_content_maintype() == 'multipart':
            continue

        content_type = part.get_content_type()
        content_disposition = str(part.get("Content-Disposition"))

        if "attachment" not in content_disposition:
            try:
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or 'latin-1'
                    text = payload.decode(charset, errors='replace')
                    
                    if content_type == 'text/html':
                        body_accumulated += clean_html(text) + "\n"
                    else:
                        body_accumulated += text + "\n"
            except Exception:
                continue

    return {
        "subject": str(subject),
        "body": body_accumulated.strip(),
        "year": filename.split('-')[-1],
        "label": 1, 
    }


def _extract_mbox_email(raw_email: str) -> dict:
    lines = raw_email.splitlines(keepends=True)
    
    header_section = []
    body_section = []
    found_blank = False
    
    for line in lines:
        if not found_blank:
            if line.strip() == "":
                found_blank = True
            else:
                header_section.append(line)
        else:
            body_section.append(line)
    
    subject = "(No Subject)"
    for line in header_section:
        if line.lower().startswith("subject:"):
            subject = line[8:].strip()
            break
    
    body = "".join(body_section).strip()
    if body:
        body = clean_embedded_headers(body)
    
    return {
        "subject": subject,
        "body": body
    } if body else None


def process_phishing_file(input_file_path, filename):
    """Processes phishing .txt file (mbox format) and returns list of emails."""
    processed_emails = []

    try:
        with open(input_file_path, 'r', encoding='latin-1') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Error: File not found {input_file_path}.")
        return []

    email_blocks = _separate_email_blocks(lines)
    print(f"  Processing {len(email_blocks)} emails...")

    for raw_email in email_blocks:
        email_data = _extract_email_from_block(raw_email, filename)
        if email_data:
            processed_emails.append(email_data)

    print(f"  Done! {len(processed_emails)} emails processed.")
    return processed_emails


# ============================================================================
# EXTERNAL SOURCE DOWNLOAD & PROCESSING
# ============================================================================

def download_and_process_phishing_monkey():
    """Downloads and processes phishing files from monkey.org, saves to CSV."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    base_url = "https://monkey.org/~jose/phishing/phishing-202"
    all_emails = []
    
    for x in range(5):
        url = f"{base_url}{x}"
        filename = f"phishing-202{x}"
        
        print(f"Downloading {url}...")
        try:
            with urllib.request.urlopen(url) as response:
                content = response.read().decode('latin-1', errors='replace')
            
            email_blocks = _separate_email_blocks_monkey(content)
            
            print(f"  Processing {len(email_blocks)} emails...")
            
            for raw_email in email_blocks:
                email_data = _extract_email_from_block(raw_email, filename)
                if email_data:
                    all_emails.append(email_data)
            
            print(f"  Done! {len(email_blocks)} emails processed.")
            
        except Exception as e:
            print(f"  ERROR downloading or processing {url}: {e}")
    
    if all_emails:
        df = pd.DataFrame(all_emails)
        csv_file = DATA_DIR / "nazario.csv"
        df.to_csv(csv_file, index=False, encoding='utf-8', errors='replace')
        print(f"\nDone! {len(all_emails)} emails saved to '{csv_file}'.")
    else:
        print(f"  ERROR saving nazario dataset: No emails extracted.")


def download_and_process_phishing_pot():
    """Downloads and processes phishing files from phishing_pot repository."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    base_url = "https://raw.githubusercontent.com/rf-peixoto/phishing_pot/main/email/sample-{}.eml"
    extracted_data = []
    discarded_count = 0
    
    i = 1
    print("Starting phishing_pot download...")
    
    while True:
        url = base_url.format(i)
        
        try:
            response = requests.get(url, timeout=10)
            
            if response.status_code == 404:
                print(f"[-] Sample-{i} not found. Ending phishing_pot process.")
                break
            
            if response.status_code != 200:
                print(f"[!] Error {response.status_code} in sample-{i}")
                i += 1
                continue

            raw_email_bytes = response.content
            msg = email.message_from_bytes(raw_email_bytes, policy=default)
            
            subject = msg.get('Subject', '').strip()
            body = get_priority_text(msg)
            
            if contains_poorly_parsed_headers(body):
                print(f"[!] Sample-{i} discarded (contains unprocessed headers)")
                discarded_count += 1
                i += 1
                continue
            
            extracted_data.append({
                "subject": subject,
                "body": body,
                "filename": f"sample-{i}.eml",
                "label": 1
            })
            
            print(f"[+] Processed sample-{i}.eml (Subject: {subject[:40] if subject else 'No subject'}...)")
            
        except Exception as e:
            print(f"[!] Error processing sample-{i}: {e}")
        
        i += 1

    if extracted_data:
        print(f"\nSaving {len(extracted_data)} records from phishing_pot...")
        print(f"(Discarded {discarded_count} emails with poor parsing)")
        
        df = pd.DataFrame(extracted_data)
        csv_file = DATA_DIR / "phishing_pot.csv"
        df.to_csv(csv_file, index=False, encoding='utf-8', errors='replace')
        
        print(f"Done! {len(extracted_data)} emails saved to '{csv_file}'.")
    else:
        print("No data extracted from phishing_pot.")


def download_and_process_spamassasin():
    """Downloads and processes SpamAssassin public corpus from Apache repository."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    base_url = "https://spamassassin.apache.org/old/publiccorpus/"
    
    # List of tar.bz2 files to download
    files_to_download = [
        "20021010_easy_ham.tar.bz2",
        "20021010_hard_ham.tar.bz2",
        "20021010_spam.tar.bz2",
        "20030228_easy_ham.tar.bz2",
        "20030228_easy_ham_2.tar.bz2",
        "20030228_hard_ham.tar.bz2",
        "20030228_spam.tar.bz2",
        "20030228_spam_2.tar.bz2",
        "20050311_spam_2.tar.bz2"
    ]
    
    all_emails = []
    
    for filename in files_to_download:
        url = base_url + filename
        label = 1 if "spam" in filename.lower() else 0

        print(f"Downloading {filename}...")
        
        try:
            with urllib.request.urlopen(url) as response:
                tar_data = response.read()
            
            print(f"  Extracting emails from {filename}...")
            
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_path = Path(temp_dir)
                
                tar_path = temp_path / filename
                with open(tar_path, 'wb') as f:
                    f.write(tar_data)
                
                with tarfile.open(tar_path, 'r:bz2') as tar:
                    tar.extractall(temp_path)
                
                for email_file in temp_path.glob('**/*'):
                    if email_file.is_dir() or email_file.name.endswith('.tar.bz2'):
                        continue
                    
                    try:
                        with open(email_file, 'r', encoding='latin-1', errors='replace') as f:
                            raw_email = f.read()
                        
                        msg = email.message_from_string(raw_email, policy=default)
                        subject = msg.get('Subject', '(No Subject)').strip()
                        body = get_priority_text(msg)
                        
                        all_emails.append({
                            "subject": subject,
                            "body": body,
                            "label": label
                        })
                        
                    except Exception as e:
                        print(f"    Error processing {email_file.name}: {e}")
            
            print(f"  Done! Processed emails from {filename}.")
            
        except Exception as e:
            print(f"  ERROR downloading or processing {url}: {e}")
    
    if all_emails:
        print(f"\nSaving {len(all_emails)} records from SpamAssassin corpus...")
        
        df = pd.DataFrame(all_emails)
        csv_file = DATA_DIR / "spamassasin.csv"
        df.to_csv(csv_file, index=False, encoding='utf-8', errors='replace')
        
        spam_count = (df['label'] == 1).sum()
        ham_count = (df['label'] == 0).sum()
        
        print(f"Done! {len(all_emails)} emails saved to '{csv_file}'.")
        print(f"  - Spam (label=1): {spam_count}")
        print(f"  - Ham (label=0): {ham_count}")
    else:
        print("No data extracted from SpamAssassin corpus.")


def download_and_process_nigerian_fraud():
    """Downloads and processes Nigerian fraud corpus from Kaggle."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataset_handle = "rtatman/fraudulent-email-corpus"
    txt_file = "fradulent_emails.txt"
    
    print(f"Downloading Nigerian Fraud  dataset from Kaggle...")
    
    try:
        dataset_path = kagglehub.dataset_download(dataset_handle)
        txt_path = Path(dataset_path) / txt_file
        
        if not txt_path.exists():
            print(f"Error: File {txt_file} not found in dataset.")
            return
        
        print(f"  Reading {txt_file}...")
        
        with open(txt_path, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()
        
        lines = content.splitlines(keepends=True)
        email_blocks = _separate_email_blocks(lines)
        
        print(f"  Processing {len(email_blocks)} emails...")
        
        all_emails = []
        
        for raw_email in email_blocks:
            email_data = _extract_mbox_email(raw_email)
            
            if email_data:
                email_data["label"] = 1
                all_emails.append(email_data)
        
        print(f"  Done! Processed {len(all_emails)} emails.")
        
        if all_emails:
            print(f"\nSaving {len(all_emails)} records from Nigerian Fraud ...")
            
            df = pd.DataFrame(all_emails)
            csv_file = DATA_DIR / "nigerian_fraud.csv"
            df.to_csv(csv_file, index=False, encoding='utf-8', errors='replace')
            
            print(f"Done! {len(all_emails)} emails saved to '{csv_file}'.")
        else:
            print("No emails extracted from Nigerian Fraud corpus.")
        
    except Exception as e:
        print(f"ERROR downloading or processing Nigerian Fraud  dataset: {e}")


def process_local_emails(input_file_path: str, output_name: str) -> None:
    """
    Processes local email file (mbox format or single emails) using the same
    extraction logic as SpamAssassin and phishing_pot.
    
    Args:
        input_file_path: Path to the local email file (mbox format)
        output_name: Name for the output CSV file (without .csv extension)
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    input_path = Path(input_file_path)
    
    if not input_path.exists():
        print(f"ERROR: File {input_path} not found.")
        return
    
    print(f"Reading {input_path}...")
    
    try:
        with open(input_path, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()
        
        lines = content.splitlines(keepends=True)
        email_blocks = _separate_email_blocks(lines)
        
        print(f"  Found {len(email_blocks)} potential email blocks")
        print(f"  Processing emails...")
        
        all_emails = []
        
        for idx, raw_email in enumerate(email_blocks):
            email_data = _extract_mbox_email(raw_email)
            
            if email_data:
                email_data["filename"] = input_path.name
                all_emails.append(email_data)
            else:
                try:
                    msg = email.message_from_string(raw_email, policy=default)
                    subject = msg.get('Subject', '(No Subject)').strip()
                    body = get_priority_text(msg)
                    
                    if body.strip() and not contains_poorly_parsed_headers(body):
                        all_emails.append({
                            "subject": subject,
                            "body": body,
                            "filename": input_path.name
                        })
                except:
                    pass
        
        print(f"  Done! Extracted {len(all_emails)} emails.")
        
        if all_emails:
            print(f"\nSaving {len(all_emails)} records...")
            
            df = pd.DataFrame(all_emails)
            csv_file = DATA_DIR / f"{output_name}.csv"
            df.to_csv(csv_file, index=False, encoding='utf-8', errors='replace')
            
            print(f"Done! {len(all_emails)} emails saved to '{csv_file}'.")
        else:
            print("No emails extracted from local file.")
        
    except Exception as e:
        print(f"ERROR processing local email file: {e}")


# ============================================================================
# KAGGLE DATASETS HANDLING
# ============================================================================

def load_and_save_dataset(kaggle_handle: str, files: List[Tuple[str, str]]) -> None:
    """Loads datasets from Kaggle and saves them locally as CSV files."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Processing Kaggle dataset: {kaggle_handle}\n")
    
    for kaggle_file, local_file_name in files:
        print(f"Processing '{kaggle_file}'...")
        local_save_path = DATA_DIR / local_file_name
        
        try:
            print(f"  Loading '{kaggle_file}' from Kaggle...")
            df = kagglehub.dataset_load(
                kagglehub.KaggleDatasetAdapter.PANDAS,
                kaggle_handle,
                kaggle_file
            )
            df.to_csv(local_save_path, index=False)
            print(f"  '{local_file_name}' saved successfully to '{DATA_DIR}'.\n")
                
        except Exception as e:
            print(f"  ERROR processing '{kaggle_file}': {e}\n")


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def list_files(directory: Path) -> None:
    """Lists all files in a directory."""
    print(f"\nFiles in {directory}:")
    for item in directory.iterdir():
        if item.is_file():
            print(f"  - {item.name}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print(f"Data directory: {DATA_DIR.resolve()}\n")
    
    for dataset in DATASETS:
        load_and_save_dataset(dataset["kaggle_handle"], dataset["files"])
    
    print("\nDownloading and processing phishing files from monkey.org...\n")
    download_and_process_phishing_monkey()
    
    print("\nDownloading and processing phishing files from phishing_pot...\n")
    download_and_process_phishing_pot()
    
    print("\nDownloading and processing SpamAssassin public corpus...\n")
    download_and_process_spamassasin()
    
    print("\nDownloading and processing Nigerian Fraud corpus...\n")
    download_and_process_nigerian_fraud()
    
    list_files(DATA_DIR)
    print("\nAll processes completed.")