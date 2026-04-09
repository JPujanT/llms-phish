from pathlib import Path
import random
import re
import ast
import quopri
import base64
import codecs
from typing import Optional, Union
import logging
import unicodedata
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from langdetect import detect


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
# ============================
# Configuration
# ============================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

PathLike = Union[str, Path]

# ============================
# Precompiled Regex Patterns
# ============================
RE_BOUNDARY = re.compile(r'boundary\s*=\s*("?)([^"\s;]+)\1', re.IGNORECASE)
RE_TEXT_PLAIN = re.compile(r"Content-Type:\s*text/plain\b", re.IGNORECASE)
RE_TEXT_HTML = re.compile(r"Content-Type:\s*text/html\b", re.IGNORECASE)
RE_CTE = re.compile(r"Content-Transfer-Encoding:\s*([A-Za-z0-9_-]+)", re.IGNORECASE)
RE_CHARSET = re.compile(r'charset\s*=\s*"?([^"\s;]+)"?', re.IGNORECASE)
RE_NEXT_PART = re.compile(r"\n\s*\n\s*Content-Type\s*:", re.IGNORECASE)
RE_URL = re.compile(r'(?:https?://|ftp://|www\.)\S+', re.IGNORECASE)


# ============================
# Helper Functions (charset)
# ============================


def _normalize_charset(cs: Optional[str]) -> Optional[str]:
    """Normalizes charset name."""
    if not cs:
        return None
    cs = cs.strip().strip('"').strip("'").lower().replace("_", "-")
    cs = cs.split(";")[0].strip()
    aliases = {
        "windows-1251": "cp1251",
        "windows-1252": "cp1252",
        "utf8": "utf-8",
        "latin1": "latin-1",
    }
    cs = aliases.get(cs, cs)

    m = re.match(r"^iso8859-(\d+)$", cs)
    if m:
        cs = f"iso-8859-{m.group(1)}"

    m = re.match(r"^iso-\d{3,4}-(\d{1,2})$", cs)
    if m:
        cand = f"iso-8859-{m.group(1)}"
        try:
            codecs.lookup(cand)
            cs = cand
        except LookupError:
            pass
    return cs


def _safe_decode(b: bytes, charset: Optional[str]) -> str:
    """Decodes bytes with charset fallback."""
    candidates = []
    norm = _normalize_charset(charset)
    if norm:
        candidates.append(norm)
    candidates += ["utf-8", "cp1252", "latin-1"]

    for enc in candidates:
        try:
            codecs.lookup(enc)
            return b.decode(enc, errors="replace")
        except LookupError:
            continue
    return b.decode("latin-1", errors="replace")


# ============================
# MIME Extraction Function
# ============================


def extract_email_message(raw: Optional[str], prefer_plain: bool = True) -> Optional[str]:
    """
    Extracts the email body by cleaning MIME headers and decoding if necessary.

    Args:
        raw: Raw email content
        prefer_plain: If True, prefers text/plain over text/html

    Returns:
        Decoded email body
    """
    if not isinstance(raw, str) or not raw:
        return raw

    raw_original = raw

    if not re.search(r"(?i)content-type:|content-transfer-encoding:|mime-version:", raw):
        return raw_original

    raw_norm = raw
    if "\n" not in raw_norm and "\\n" in raw_norm:
        raw_norm = raw_norm.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\n")
    raw_norm = raw_norm.replace("\r\n", "\n").replace("\r", "\n")

    bm = RE_BOUNDARY.search(raw_norm)
    boundary = bm.group(2) if bm else None
    boundary_marker = f"\n--{boundary}" if boundary else None

    m = RE_TEXT_PLAIN.search(raw_norm) if prefer_plain else None
    if not m:
        m = RE_TEXT_HTML.search(raw_norm)
        if not m:
            return raw_original

    part = raw_norm[m.start() :]

    header_end = part.find("\n\n")
    if header_end == -1:
        cte_m_all = RE_CTE.search(part)
        if cte_m_all:
            headers = part[: cte_m_all.end()]
            body_and_rest = part[cte_m_all.end() :]
        else:
            return raw_original
    else:
        headers = part[:header_end]
        body_and_rest = part[header_end + 2 :]

    if boundary_marker:
        nxt = body_and_rest.find(boundary_marker)
        if nxt != -1:
            body_and_rest = body_and_rest[:nxt]

    np = RE_NEXT_PART.search(body_and_rest)
    if np:
        body_and_rest = body_and_rest[: np.start()]

    body = body_and_rest.strip()

    cte_m = RE_CTE.search(headers)
    cte = cte_m.group(1).lower() if cte_m else ""
    cs_m = RE_CHARSET.search(headers)
    charset = cs_m.group(1) if cs_m else "utf-8"

    if not cte:
        return body

    if cte == "quoted-printable":
        decoded_bytes = quopri.decodestring(body.encode("utf-8", errors="replace"))
        return _safe_decode(decoded_bytes, charset).strip()

    if cte == "base64":
        try:
            decoded_bytes = base64.b64decode(body, validate=False)
            return _safe_decode(decoded_bytes, charset).strip()
        except Exception:
            return body

    return body


# ============================
# Data Cleaning Function
# ============================

def remove_similar(df, column="body", threshold=0.9):

    df_clean = df.copy()
    df_clean = df_clean.drop_duplicates(subset=[column]).reset_index(drop=True)
    
    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5))
    tfidf_matrix = vectorizer.fit_transform(df_clean[column].astype(str))
    
    sim_matrix = cosine_similarity(tfidf_matrix)
    
    indices_to_keep = []
    indices_to_drop = set()
    
    for i in range(len(df_clean)):
        if i in indices_to_drop:
            continue
            
        indices_to_keep.append(i)
        similar_indices = np.where(sim_matrix[i] >= threshold)[0]
        
        for idx in similar_indices:
            if idx != i:
                indices_to_drop.add(idx)
                
    print(f"\n{'='*30}")
    print(f"Process completed. Rows deleted: {len(indices_to_drop)}")            
    return df_clean.iloc[indices_to_keep].reset_index(drop=True)


def clean_data(df: pd.DataFrame, column: str = "body_parsed") -> pd.DataFrame:
    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    initial_len = len(df)
    df_clean = df.copy()

    # 1. Pre-filtering (NaNs and charset rows)
    df_clean = df_clean[df_clean[column].notna()]
    df_clean[column] = df_clean[column].astype(str)
    df_clean = df_clean[df_clean[column] != "nan"]
    df_clean = df_clean[~df_clean[column].str.contains(r"^charset=", case=False, regex=True)]

    # 2. Unicode & HTML
    df_clean[column] = df_clean[column].apply(lambda x: unicodedata.normalize("NFKC", x))
    df_clean[column] = df_clean[column].str.replace(r'<[^>]+>', ' ', regex=True)
    df_clean[column] = df_clean[column].str.replace(r'&[a-z0-9#]+;', ' ', regex=True)

    # 3. Remove Standard Headers (Optimized)
    header_patterns = [
        r'^From:.*?$', r'^To:.*?$', r'^Subject:.*?$', r'^Date:.*?$',
        r'^Cc:.*?$', r'^Bcc:.*?$', r'^Reply-To:.*?$', r'^X-.*?:.*?$',
        r'^Content-Type:.*?$', r'^MIME-Version:.*?$', r'^Received:.*?$',
        r'^Message-ID:.*?$', r'^Return-Path:.*?$', r'^content-length:.*?$'
    ]
    df_clean[column] = df_clean[column].str.replace(
        r"(?im)(" + "|".join(header_patterns) + ")", '', regex=True
    )

    df_clean[column] = df_clean[column].str.replace(r'\S+@\S+', '', regex=True)

    # 5. MIME artifacts & Encodings
    df_clean[column] = df_clean[column].str.replace("This message is in MIME format.", "", regex=False)
    df_clean[column] = df_clean[column].str.replace(
        r'(charset|encoding|base64|quoted-printable)[\s=:]+\S+', '', regex=True, flags=re.IGNORECASE
    )
    df_clean[column] = df_clean[column].str.replace(r'boundary[\s=:]+["\']?\S+["\']?', '', regex=True, flags=re.IGNORECASE)
    
    # Hex, Quoted-printable, Invisible chars
    df_clean[column] = df_clean[column].str.replace(r"=\n|=[0-9A-Fa-f]{2}|\ufffd", "", regex=True)
    df_clean[column] = df_clean[column].str.replace(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\ufeff]", "", regex=True)

    # 6. Formatting & Noise
    df_clean[column] = df_clean[column].str.replace(r'[_—–‐]', ' ', regex=True)
    df_clean[column] = df_clean[column].str.replace(r"(.)\1{3,}", r"\1\1", regex=True) 
    df_clean[column] = df_clean[column].str.replace(r"((.)\s*)\1{2,}", r"\2 ", regex=True) 
    df_clean[column] = df_clean[column].str.replace(r"(?m)^>", "", regex=True)

    special_chars = {"…": " ", "·": " ", "•": " "}
    for char, repl in special_chars.items():
        df_clean[column] = df_clean[column].str.replace(char, repl, regex=False)

    # 7. Whitespace Normalization
    df_clean[column] = df_clean[column].str.replace(r"(\S)\n+([a-z])", r"\1\2", regex=True) 
    df_clean[column] = df_clean[column].str.replace(r"(\S)\n+(\S)", r"\1 \2", regex=True)   
    df_clean[column] = df_clean[column].str.replace(r"\s+", " ", regex=True)

    # 8. Final Cleanup
    df_clean = df_clean[df_clean[column].str.strip() != ""]
    df_clean = df_clean[df_clean[column].str.len() > 0]
    df_clean = df_clean.reset_index(drop=True)

    logger.info(f"Rows: {initial_len} -> {len(df_clean)} | Removed: {initial_len - len(df_clean)}")
    
    return df_clean



def filter_body_outliers(df, body_col, label_col):
    """Filter body outliers using IQR method per label group."""
    def get_central_50(group):
        lengths = group[body_col].fillna("").astype(str).str.split().str.len()
        
        q1 = lengths.quantile(0.25)
        q3 = lengths.quantile(0.75)
        
        return group[(lengths >= q1) & (lengths <= q3)]

    df_filtered = df.groupby(label_col, group_keys=False).apply(get_central_50)
    
    return df_filtered



# ============================
# URL Extraction Function
# ============================


def extract_urls(df: pd.DataFrame, column: str = "body_parsed") -> pd.DataFrame:

    df_with_urls = df.copy()

    def find_urls(text: str) -> list:
        """Finds all URLs in a text."""
        if pd.isna(text) or not isinstance(text, str):
            return []

        raw_urls = RE_URL.findall(text)
        clean_urls = [url.rstrip('.,;:!?"\')]>]}') for url in raw_urls]
        return list(set(clean_urls))

    df_with_urls["urls"] = df_with_urls[column].apply(find_urls)

    total_urls = df_with_urls["urls"].apply(len).sum()
    logger.info(f"✅ 'urls' column created. URLs found: {total_urls}")

    return df_with_urls

def fill_empty_urls(df, column_name):
    df_filled = df.copy()
    df_filled['urls'] = df_filled['urls'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
    
    
    return df_filled




# ============================
# Translator
# ============================


class Translator:
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        print(f"🔄 Cargando modelo de traducción (NLLB-200-distilled-600M) en {device}...")
        self.model_name = "facebook/nllb-200-distilled-600M"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(device)
        self.device = device

        self.lang_map = {
            'es': 'spa_Latn', 'fr': 'fra_Latn', 'de': 'deu_Latn',
            'it': 'ita_Latn', 'pt': 'por_Latn', 'en': 'eng_Latn',
            'ko': 'kor_Hang', 
            'ja': 'jpn_Jpan',  
            'zh': 'zho_Hans',
            'nl': 'nld_Latn'   
        }

        self._eng_lang_id = self._get_lang_id('eng_Latn')

    def _get_lang_id(self, lang_code: str) -> int:
        """Return language token id across tokenizer versions."""
        if hasattr(self.tokenizer, "lang_code_to_id"):
            return self.tokenizer.lang_code_to_id[lang_code]
        if hasattr(self.tokenizer, "get_lang_id"):
            return self.tokenizer.get_lang_id(lang_code)
        return self.tokenizer.convert_tokens_to_ids(lang_code)

    def detect_language(self, text: str) -> Optional[str]:
        """Detects the text language and maps to NLLB codes.

        Returns None when language is not mapped or detection fails.
        """
        try:
            lang = detect(text[:len(text)//2])
            return self.lang_map.get(lang) 
        except Exception:
            return None

    def translate_batch(self, texts, src_langs: Optional[list] = None, batch_size=8):
        """Traduce un batch de textos a inglés.

        If `src_langs` is provided it must be a list of language codes parallel to `texts`.
        """
        if not texts:
            return []

        translations = []

        for i in tqdm(range(0, len(texts), batch_size), desc="   Translating", leave=False):
            batch = texts[i:i + batch_size]
            if src_langs is None:
                batch_langs = [self.detect_language(text) if isinstance(text, str) and text.strip() else None for text in batch]
            else:
                batch_langs = src_langs[i:i + batch_size]

            eng_texts = [(idx, text) for idx, (text, lang) in enumerate(zip(batch, batch_langs)) if lang == 'eng_Latn']
            non_eng_texts = [(idx, text, lang) for idx, (text, lang) in enumerate(zip(batch, batch_langs)) if lang and lang != 'eng_Latn']

            batch_translations = [''] * len(batch)

            # Texts in English: do not translate
            for idx, text in eng_texts:
                batch_translations[idx] = text

            # Texts not in English: translate
            if non_eng_texts:
                for src_lang in set(lang for _, _, lang in non_eng_texts):
                    same_lang_texts = [(idx, text) for idx, text, lang in non_eng_texts if lang == src_lang]
                    indices, texts_to_translate = zip(*same_lang_texts)

                    self.tokenizer.src_lang = src_lang
                    inputs = self.tokenizer(
                        list(texts_to_translate), 
                        return_tensors="pt", 
                        padding=True, 
                        truncation=True, 
                        max_length=512
                    ).to(self.device)

                    translated_tokens = self.model.generate(
                        **inputs, 
                        forced_bos_token_id=self._eng_lang_id,
                        max_length=512, 
                        num_beams=2
                    )

                    lang_translations = self.tokenizer.batch_decode(
                        translated_tokens, 
                        skip_special_tokens=True
                    )

                    for idx, translation in zip(indices, lang_translations):
                        batch_translations[idx] = translation

            translations.extend(batch_translations)

        return translations

    def translate_dataframe_column(self, df: pd.DataFrame, column: str, batch_size: int = 16, save_to_path: Optional[PathLike] = None) -> pd.DataFrame:
        if column not in df.columns:
            raise ValueError(f"Column '{column}' does not exist in DataFrame")

        df_out = df.copy()
        texts = df_out[column].fillna("").astype(str).tolist()

        detected = [self.detect_language(t) if isinstance(t, str) and t.strip() else None for t in texts]

        lang_col = f"{column}_lang"
        df_out[lang_col] = detected

        trans_col = f"{column}_translated"
        df_out[trans_col] = df_out[column]

        supported_idx = [i for i, lang in enumerate(detected) if lang is not None]
        dropped_idx = [i for i, lang in enumerate(detected) if lang is None]

        if dropped_idx:
            logger.info(f"Rows with undetected language: {len(dropped_idx)}")

        texts_supported = [texts[i] for i in supported_idx]
        src_langs_supported = [detected[i] for i in supported_idx]

        translations = self.translate_batch(texts_supported, src_langs=src_langs_supported, batch_size=batch_size)

        trans_col_idx = df_out.columns.get_loc(trans_col)
        
        for idx, translated_text in zip(supported_idx, translations):
            df_out.iat[idx, trans_col_idx] = translated_text

        if dropped_idx:
            df_out = df_out.drop(index=dropped_idx).reset_index(drop=True)

        if save_to_path:
            df_out.to_csv(save_to_path, index=False)
            logger.info(f"Translated DataFrame saved to {save_to_path}")

        return df_out



