import logging
import os
import pickle
import random
import re
from datetime import datetime

import nltk
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer
from nltk.corpus import wordnet as wn

from load_data import DATA_DIR

# =============================================================================
# GLOBAL CONFIGURATION
# =============================================================================

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def set_seed(seed_value: int = 42):
    """Set global seed for reproducibility."""
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# =============================================================================
# HELPER FUNCTIONS (FILES AND CLEANING)
# =============================================================================

def _get_csv_files(csv_files=None, exclude_scored: bool = False):
    """Get all CSV files from DATA_DIR, excluding temporary files."""
    if csv_files is None:
        csv_files = list(DATA_DIR.glob("*.csv"))
        exclude_patterns = ['_temp', '_backup']
        if exclude_scored:
            exclude_patterns.append('_scored')
        csv_files = [f for f in csv_files if not any(x in f.name for x in exclude_patterns)]
    return csv_files

def _find_body_column(df: pd.DataFrame):
    """Find the body/text column in a DataFrame."""
    if 'body' in df.columns:
        return 'body'
    return None

def _find_subject_column(df: pd.DataFrame):
    """Find the subject column in a DataFrame (optional)."""
    if 'subject' in df.columns:
        return 'subject'
    return None

def _clean_text(text: str) -> str:
    """
    Optimized cleaning for LLMs (Mistral):
    - Removes technical noise (HTML, headers).
    - Preserves grammatical punctuation and numbers (vital context).
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r'\S{25,}', '', text)
    header_patterns = [
        r'^From:.*?$', r'^To:.*?$', r'^Subject:.*?$', r'^Date:.*?$',
        r'^Cc:.*?$', r'^Bcc:.*?$', r'^Reply-To:.*?$', r'^X-.*?:.*?$',
        r'^Content-Type:.*?$', r'^MIME-Version:.*?$', r'^Received:.*?$',
        r'^Message-ID:.*?$', r'^Return-Path:.*?$'
    ]
    for pattern in header_patterns:
        text = re.sub(pattern, '', text, flags=re.MULTILINE | re.IGNORECASE)
    
    text = re.sub(r'<[^>]+>', ' ', text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r'&[a-z0-9#]+;', ' ', text)
    text = re.sub(r'(charset|encoding|base64|quoted-printable)[\s=:]+\S+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'boundary[\s=:]+["\']?\S+["\']?', '', text, flags=re.IGNORECASE)

    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'([!?.])\1+', r'\1', text) 
    text = re.sub(r"[^a-zA-Z0-9\s.,!?:;'\-]", ' ', text)
    text = re.sub(r'(.)\1{3,}', r'\1', text)
    
    text = re.sub(r'\s+([.,!?:;])\s+', r'\1 ', text) 
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()

# =============================================================================
# DATASET
# =============================================================================

class EmailDataset(Dataset):
    """Custom dataset to load emails efficiently."""

    def __init__(self, dataframe, start_idx=0, body_col='body', subject_col='subject'):
        self.df = dataframe.iloc[start_idx:].reset_index(drop=True)
        self.original_indices = dataframe.iloc[start_idx:].index.tolist()
        self.body_col = body_col
        self.subject_col = subject_col

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return {
            'index': self.original_indices[idx],
            'body': str(row[self.body_col]) if pd.notna(row[self.body_col]) else "",
            'subject': str(row[self.subject_col]) if self.subject_col in row and pd.notna(row[self.subject_col]) else "",
        }

# =============================================================================
# KEYWORD EXTRACTOR (MAIN CLASS)
# =============================================================================

class KeywordExtractor:

    def __init__(self, df, checkpoint_file='keyword_extraction_checkpoint.pkl', results_file='keyword_results_temp.csv'):
        self.df = df.copy()
        self.checkpoint_file = checkpoint_file
        self.results_file = results_file
        self.model = None
        self.tokenizer = None # Important for counting tokens
        self.generator = None
        self.kw_model = None
        self.batch_size = 32

        if 'keywords' not in self.df.columns:
            self.df['keywords'] = None

    def setup_model(self):
        """Configure DECOUPLED models (KeyBERT embeddings only, separate LLM)."""
        logger.info("Configuring Mistral-7B and KeyBERT...")

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            "mistralai/Mistral-7B-Instruct-v0.1",
            device_map="auto",
            quantization_config=quantization_config,
        )
        
        self.tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.1")
        self.tokenizer.pad_token_id = self.model.config.eos_token_id
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.generator = pipeline(
            model=self.model,
            tokenizer=self.tokenizer,
            task="text-generation",
            max_new_tokens=5, 
            repetition_penalty=1.1,
            pad_token_id=self.tokenizer.eos_token_id,
            do_sample=True,
            batch_size=self.batch_size,
            temperature=0.1,
        )

        
        embedding_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
        self.kw_model = KeyBERT(model=embedding_model)

        self._ensure_wordnet()

        logger.info("Models loaded. Dynamic hybrid strategy activated.")

    # --- HELPERS FOR SYNONYMS ---
    
    def _ensure_wordnet(self):
        try:
            wn.synsets("test")
        except LookupError:
            nltk.download('wordnet', quiet=True)

    def _get_wordnet_synonym(self, word):
        """Get a deterministic real synonym from WordNet."""
        clean_word = word.lower().strip()
        synsets = wn.synsets(clean_word)
        if not synsets:
            return None
        
        for syn in synsets:
            for lemma in syn.lemmas():
                candidate = lemma.name().replace("_", " ").lower()
                if candidate != clean_word:
                    return candidate
        return None

    def _get_llm_synonym_fallback(self, word):
        """Technical fallback: Mistral provides terms WordNet may not know."""
        prompt = f"""<s>[INST] 
            You are an intelligent dictionary.
            I need a synonym for the term "{word}" found in an email.

            Return ONLY the synonym, nothing else , no explanations, no comments. If you don't know a synonym, just return the original word. The synonym of {word} is :
            [/INST]"""
        try:
            output = self.generator(
                prompt, max_new_tokens=5, return_full_text=False, temperature=0.1
            )[0]['generated_text']
            cleaned = output.strip().split('\n')[0].replace('"', '').replace('.', '')
            return cleaned if cleaned else word
        except:
            return word


    def _filter_overlapping_keywords(self, candidates):
        selected_candidates = []
        seen_tokens = set()

        for phrase, score in candidates:
            phrase_tokens = set(phrase.lower().split())

            if not phrase_tokens.intersection(seen_tokens):
                selected_candidates.append((phrase, score))
            
                seen_tokens.update(phrase_tokens)

        return selected_candidates


    def enrich_keywords_with_synonyms(self, keywords_list_str):
        if not keywords_list_str:
            return ""

        individual_keywords = [k.strip() for k in keywords_list_str.split(',') if k.strip()]
        
        results_map = {}
        words_needing_llm = []

        for kw in individual_keywords:
            synonym = self._get_wordnet_synonym(kw)
            if synonym:
                results_map[kw] = synonym
            elif len(kw) > 3:
                words_needing_llm.append(kw)
            else:
                results_map[kw] = None

        if words_needing_llm:
            unique_needs = list(set(words_needing_llm))
            prompts = [
                f"<s>[INST] You are an intelligent dictionary. I need a synonym for the term '{w}' found in an email. Return ONLY the synonym, nothing else, no explanations, no comments. If you don't know a synonym, just return the original word. The synonym of {w} is : [/INST]"
                for w in unique_needs
            ]
            
            outputs = self.generator(
                prompts, 
                batch_size=len(prompts), 
                max_new_tokens=5, 
                return_full_text=False, 
                temperature=0.1
            )
            
            for word, out in zip(unique_needs, outputs):
                raw_output = out[0]['generated_text']
                cleaned = raw_output.strip().split('\n')[0].replace('"', '').replace('.', '')
                results_map[word] = cleaned if cleaned and cleaned.lower() != word.lower() else None

        enriched_parts = []
        for kw in individual_keywords:
            syn = results_map.get(kw)
            if syn:
                enriched_parts.append(f"{kw} ({syn})")
            else:
                enriched_parts.append(kw)

        return ", ".join(enriched_parts)

    # --- HELPERS FOR PROMPTS ---
    def _create_prompt(self, document, candidates):
        """Builds a dynamic prompt."""
        candidates_str = ", ".join([c[0] for c in candidates])
        return f"""<s>[INST] 
            You are an expert in email analysis. 
            I have the following email document:
            "{document}"

            KeyBERT has identified these candidate keywords:
            [{candidates_str}]

            Please select the top 5 most relevant keywords from the candidates that best summarize the email.
            Return ONLY the keywords separated by commas. No comments, no explanations, just the keywords.
            [/INST]"""

    # --- CHECKPOINTING ---
    def load_checkpoint(self):
        if os.path.exists(self.checkpoint_file):
            try:
                with open(self.checkpoint_file, 'rb') as f:
                    checkpoint = pickle.load(f)
                processed_indices = checkpoint.get('processed_indices', set())
                if os.path.exists(self.results_file):
                    temp_results = pd.read_csv(self.results_file)
                    for _, row in temp_results.iterrows():
                        if row['index'] in self.df.index:
                            self.df.loc[row['index'], 'keywords_and_synonyms'] = row['keywords_and_synonyms']
                logger.info(f"Checkpoint cargado: {len(processed_indices)} emails ya procesados")
                return processed_indices
            except Exception as e:
                logger.warning(f"Error cargando checkpoint: {e}")
                return set()
        return set()

    def save_checkpoint(self, processed_indices):
        try:
            checkpoint = {
                'processed_indices': processed_indices,
                'timestamp': datetime.now().isoformat(),
                'total_processed': len(processed_indices),
            }
            with open(self.checkpoint_file, 'wb') as f:
                pickle.dump(checkpoint, f)
            
            processed_df = self.df[self.df['keywords_and_synonyms'].notna()].copy()
            processed_df = processed_df.reset_index()
            processed_df[['index', 'keywords_and_synonyms']].to_csv(self.results_file, index=False)
            logger.info(f"Checkpoint guardado: {len(processed_indices)} emails procesados")
        except Exception as e:
            logger.error(f"Error guardando checkpoint: {e}")

    # --- MAIN EXTRACTION ---
    def extract_keywords_batch(self, texts):
        if not texts:
            return [""] * len(texts)

        try:
            valid_texts = []
            valid_indices = []
            final_results_map = {} 
            for i, text in enumerate(texts):
                cleaned = _clean_text(text)
                if cleaned:
                    valid_texts.append(cleaned)
                    valid_indices.append(i)
            
            if not valid_texts:
                return [""] * len(texts)

            candidates_batch = self.kw_model.extract_keywords(
                valid_texts,
                keyphrase_ngram_range=(1, 2),
                stop_words='english',
                use_mmr=True,
                diversity=0.5,
                top_n=15 
            )


            for idx_in_batch, (doc_text, candidates) in enumerate(zip(valid_texts, candidates_batch)):
                original_idx = valid_indices[idx_in_batch]
                
                if not candidates:
                    final_results_map[original_idx] = ""
                    continue
                candidates = self._filter_overlapping_keywords(candidates)
  
                raw_keywords = ", ".join([c[0] for c in candidates[:5]])

                final_keywords = self.enrich_keywords_with_synonyms(raw_keywords)
                final_results_map[original_idx] = final_keywords

            return [final_results_map.get(i, "") for i in range(len(texts))]

        except Exception as e:
            logger.error(f"Critical error in batch: {e}")
            import traceback
            traceback.print_exc()
            return [""] * len(texts)

    def process_emails(self, batch_size=32, save_every=10, body_col='body', subject_col='subject'):
        """Process emails with a checkpointing system."""
        processed_indices = self.load_checkpoint()
        remaining_df = self.df[~self.df.index.isin(processed_indices)]

        if len(remaining_df) == 0:
            logger.info("All the emails have already been processed")
            return self.df

        logger.info(f"Processing {len(remaining_df)} remaining emails")
        dataset = EmailDataset(remaining_df, body_col=body_col, subject_col=subject_col)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        with tqdm(total=len(dataset), desc="Extracting keywords") as pbar:
            batch_count = 0
            for batch in dataloader:
                batch_texts = []
                batch_indices = []

                for i in range(len(batch['index'])):
                    idx = batch['index'][i].item()
                    body = batch['body'][i]
                    full_text = f"{body}".strip()
                    batch_texts.append(full_text)
                    batch_indices.append(idx)

                try:
                    batch_keywords = self.extract_keywords_batch(batch_texts)
                    for idx, keywords in zip(batch_indices, batch_keywords):
                        self.df.loc[idx, 'keywords_and_synonyms'] = keywords
                        processed_indices.add(idx)
                    
                    pbar.update(len(batch_indices))
                    non_empty = [k for k in batch_keywords if k]
                    pbar.set_postfix({'With keywords': f"{len(non_empty)}/{len(batch_keywords)}"})

                except Exception as e:
                    logger.error(f"Error batch {batch_indices}: {e}")
                    for idx in batch_indices:
                        self.df.loc[idx, 'keywords_and_synonyms'] = ""
                        processed_indices.add(idx)
                    pbar.update(len(batch_indices))

                batch_count += 1
                if batch_count % save_every == 0:
                    self.save_checkpoint(processed_indices)

        self.save_checkpoint(processed_indices)
        logger.info(f"Processing completed.")
        return self.df

    def cleanup_temp_files(self):
        try:
            if os.path.exists(self.checkpoint_file): os.remove(self.checkpoint_file)
            if os.path.exists(self.results_file): os.remove(self.results_file)
            logger.info("Temporary files removed")
        except Exception as e:
            logger.warning(f"Error removing files: {e}")

# =============================================================================
# INPUT FUNCTIONS
# =============================================================================

def extract_keywords_synonyms_from_dataframe(
    df,
    checkpoint_file='keyword_extraction_checkpoint.pkl',
    results_file='keyword_results_temp.csv',
    batch_size=32,
    save_every=10,
    cleanup_after=True,
    body_col='body',
    subject_col='subject',
):
    extractor = KeywordExtractor(df, checkpoint_file, results_file)
    extractor.setup_model()
    result_df = extractor.process_emails(
        batch_size=batch_size,
        save_every=save_every,
        body_col=body_col,
        subject_col=subject_col,
    )
    if cleanup_after:
        extractor.cleanup_temp_files()
    return result_df

def separate_keywords_and_synonyms(df: pd.DataFrame, source_col: str = 'keywords_and_synonyms') -> pd.DataFrame:
    """
    Splits the 'keyword (synonym)' combined format into two separate columns:
    'keywords_clean' and 'keywords_synonyms'.
    """
    if source_col not in df.columns:
        return df

    def _parse_row(text):
        if not isinstance(text, str) or not text.strip():
            return "", ""

        clean_keys = []
        clean_syns = []
        
        items = [item.strip() for item in text.split(',')]

        for item in items:
            match = re.match(r"^(.*?)\s*\((.*?)\)$", item)
            
            if match:
                clean_keys.append(match.group(1).strip())
                clean_syns.append(match.group(2).strip())
            else:
                clean_keys.append(item)
                clean_syns.append(item)

        return ", ".join(clean_keys), ", ".join(clean_syns)

    df['keywords'] = ""
    df['synonyms'] = ""
    
    mask = df[source_col].notna()
    
    if mask.any():
        results = df.loc[mask, source_col].apply(_parse_row)
        
        keys, syns = zip(*results)
        df.loc[mask, 'keywords'] = keys
        df.loc[mask, 'synonyms'] = syns

    return df


def apply_keywords_and_synonyms_extraction_to_datasets(
    csv_files=None,
    batch_size=32,
    save_every=10,
    cleanup_after=False,
    seed=42
):
    """Apply extraction to all found CSV files."""
    set_seed(seed)
    csv_files = _get_csv_files(csv_files, exclude_scored=True)

    if not csv_files:
        print("⚠️  No CSV files found.")
        return

    print("\n" + "=" * 70)
    print("KEYWORD EXTRACTION")
    print("=" * 70)

    for csv_file in csv_files:
        filename = csv_file.name
        print(f"\n📧 Processing: {filename}")
        try:
            df = pd.read_csv(csv_file)
            print(f"   Loaded {len(df)} emails")

            body_col = _find_body_column(df)
            if not body_col:
                print("   ⚠️  No body column found, skipping")
                continue

            subject_col = _find_subject_column(df) or 'subject'
            if subject_col not in df.columns:
                df['subject'] = ""

            checkpoint = csv_file.with_suffix(".keywords_checkpoint.pkl")
            results = csv_file.with_suffix(".keywords_temp.csv")

            result_df = extract_keywords_synonyms_from_dataframe(
                df,
                checkpoint_file=str(checkpoint),
                results_file=str(results),
                batch_size=batch_size,
                save_every=save_every,
                cleanup_after=cleanup_after,
                body_col=body_col,
                subject_col=subject_col,
            )
            result_df = separate_keywords_and_synonyms(result_df, source_col='keywords_and_synonyms')

            result_df = result_df[~((result_df['label'] == 1) & (result_df['keywords'].isna() | result_df['synonyms'].isna()))]

            result_df.to_csv(csv_file, index=False)
            print(f"   ✅ Processed & Saved: {filename}")

        except Exception as e:
            print(f"   ❌ Error processing {filename}: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 70)
    print("✅ COMPLETE!")
    print("=" * 70)