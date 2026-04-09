import pandas as pd
import numpy as np
import re
import os
import json
from datetime import datetime
from pathlib import Path
import random

# LDA imports
import gensim
from gensim import corpora
from gensim.models import LdaModel, Phrases, CoherenceModel
from gensim.models.phrases import Phraser

# BERTopic imports
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
from sklearn.feature_extraction.text import CountVectorizer

# Common imports
import torch
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from tqdm import tqdm

# =============================================================================
# GLOBAL CONFIGURATION
# =============================================================================

DATA_DIR = Path('./phishing_data') # / scored
OUTPUT_DIR = Path('./phishing_data')

# General parameters
RANDOM_STATE = 42
SAMPLES_PER_DATASET = 5000  # For balanced sampling
GPU_ID = 0
DEVICE = 'cuda'
# LDA parameters
LDA_N_TOPICS = 12 #10
LDA_PASSES = 10
LDA_NO_BELOW = 5
LDA_NO_ABOVE = 0.3 #0.7

# BERTopic parameters
BERTOPIC_MIN_CLUSTER_SIZE = 15
BERTOPIC_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Create output directory
OUTPUT_DIR.mkdir(exist_ok=True)

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def set_global_seed(seed: int = 42):
    """Set global seed for complete reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['UMAP_RANDOM_STATE'] = str(seed)


def _download_nltk_resources():
    """Download required NLTK resources"""
    resources = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger', 'omw-1.4']
    for resource in resources:
        try:
            nltk.data.find(f'tokenizers/{resource}')
        except LookupError:
            try:
                nltk.download(resource, quiet=True)
            except:
                pass


def _get_csv_files(exclude_patterns=['_temp', '_backup', 'scored_', 'topics_', 'dataset_statistics', 'calibration_metadata', 'lda_metadata', 'bertopic_metadata']):
    """Get all CSV files from DATA_DIR, excluding temporary files"""
    csv_files = list(DATA_DIR.glob("*.csv"))
    csv_files = [f for f in csv_files if not any(x in f.name for x in exclude_patterns)]
    return csv_files


def _find_body_column(df: pd.DataFrame):
    """Find the body/text column in a DataFrame."""
    if 'body' in df.columns:
        return 'body'
    return None


import re

def _aggressive_clean_text(text: str) -> str:
    """Aggressive email cleaning: removes headers, HTML, URLs and noise."""
    
    # Common headers
    header_patterns = [
        r'^From:.*?$', r'^To:.*?$', r'^Subject:.*?$', r'^Date:.*?$',
        r'^Cc:.*?$', r'^Bcc:.*?$', r'^Reply-To:.*?$', r'^X-.*?:.*?$',
        r'^Content-Type:.*?$', r'^MIME-Version:.*?$', r'^Received:.*?$',
        r'^Message-ID:.*?$', r'^Return-Path:.*?$'
    ]
    for pattern in header_patterns:
        text = re.sub(pattern, '', text, flags=re.MULTILINE | re.IGNORECASE)
    
    # HTML and XML
    # Note: Added DOTALL to handle multi-line tags (fixes 'div_div' artifacts)
    text = re.sub(r'<[^>]+>', ' ', text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r'&[a-z0-9#]+;', ' ', text)
    
    # URLs and emails
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    
    # MIME artifacts
    text = re.sub(r'(charset|encoding|base64|quoted-printable)[\s=:]+\S+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'boundary[\s=:]+["\']?\S+["\']?', '', text, flags=re.IGNORECASE)
    
    # Repeated characters (spam tactics)
    text = re.sub(r'(.)\1{3,}', r'\1\1', text)
    
    # Underscores and hyphens (split compound words)
    text = text.replace('_', ' ').replace('-', ' ')
    
    # Non-alphabetic characters
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    
    # Single characters (noise removal)
    text = re.sub(r'\b[a-zA-Z]\b', ' ', text)
    
    # Multiple spaces
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()
    
def email_noise_filter():
    english_stopwords = set(stopwords.words('english'))
    email_noise = {
        'amp', 'attachment', 'body', 'br', 'charset', 'class', 'com', 'date', 
        'div', 'ect', 'enron', 'font', 'forwarded', 'from', 'height', 'href', 
        'html', 'http', 'img', 'mail', 'message', 'mime', 'nbsp', 'please', 
        'quot', 'regards', 'sent', 'span', 'src', 'style', 'subject', 'table', 
        'td', 'text', 'thank', 'thanks', 'title', 'tr', 'width', 'www', 'cc', 'content', 'length'
    }
    vague_words = {
    'thing', 'something', 'anything', 'nothing', 'someone', 'anyone',
    'way', 'make', 'see', 'want', 'know', 'day', 'year', 'time',
    'please', 'would', 'could', 'should', 'lot', 'bit'
    }
    stop_words = list(english_stopwords.union(email_noise).union(vague_words))
    return stop_words


def _get_dominant_lda_topic_id(lda_model, corpus, n_topics):
    """Return the most frequent dominant topic id in a corpus."""
    topic_counts = {topic_id: 0 for topic_id in range(n_topics)}
    
    for doc_bow in corpus:
        if not doc_bow:
            continue
        topic_probs = lda_model.get_document_topics(doc_bow)
        if topic_probs:
            dominant_topic_id = max(topic_probs, key=lambda x: x[1])[0]
            topic_counts[dominant_topic_id] += 1
    
    if sum(topic_counts.values()) == 0:
        return 0
    
    return max(topic_counts, key=topic_counts.get)

# =============================================================================
# PREPROCESSING
# =============================================================================


def preprocess_documents(df: pd.DataFrame, body_col: str, 
                             model_type='lda'):
    
    _download_nltk_resources()
    
    # --- PHASE 1: COMMON PREPARATION (Technical cleaning) ---
    print("   Phase 1: Common Cleaning ...")
    
    raw_texts = df[body_col].fillna("").astype(str).tolist()
    cleaned_texts = [_aggressive_clean_text(text) for text in raw_texts] 
    
    # Filter by minimum length (discard very short texts)
    valid_indices = [i for i, t in enumerate(cleaned_texts) if len(t) > 50]
    
    processed_docs = []
    
    # LDA-specific configuration
    lemmatizer = WordNetLemmatizer()
    lda_stop_words = email_noise_filter()
    allowed_postags = {'NN', 'NNS', 'NNP', 'NNPS'}
    print(f"   Phase 2: Specific processing for {model_type.upper()}...")

    for i in tqdm(range(len(cleaned_texts)), desc="Processing"):
        if i not in valid_indices:
            processed_docs.append([] if model_type == 'lda' else "")
            continue
            
        # Get the cleaned text
        text = cleaned_texts[i] # Keep original case for BERTopic
        
        # --- LDA BRANCH: Reduction and normalization ---
        if model_type == 'lda':
            text = text.lower() # LDA requires lowercase
            tokens = word_tokenize(text)
            
            # POS tagging before filtering
            tagged_tokens = pos_tag(tokens)
            
            clean_tokens = [
                lemmatizer.lemmatize(word)
                for word, tag in tagged_tokens
                if (len(word) > 2 
                    and word not in lda_stop_words 
                    and tag in allowed_postags 
                    and word.isalpha()) # isalpha removes numbers
            ]
            
            processed_docs.append(clean_tokens)

        # --- BERTopic BRANCH: Semantic preservation ---
        else:
              
            clean_bert_text = " ".join(text.split()) # Normalize whitespace
            
            if len(clean_bert_text) < 20: # Minimum filter
                processed_docs.append("")
            else:
                processed_docs.append(clean_bert_text)

    return processed_docs


def balanced_sampling(dataset_info, samples_per_dataset, key='processed_data'):
    """Balanced sampling to avoid bias from dataset size"""
    print("\n--- BALANCED SAMPLING ---")
    balanced_data = []
    balanced_metadata = []
    
    for info in dataset_info:
        data = info[key]
        
        # Filter out empty data
        if isinstance(data[0], list):  
            valid_pairs = [(i, d) for i, d in enumerate(data) if d]
        else:  
            valid_pairs = [(i, d) for i, d in enumerate(data) if d.strip()]
        
        n_valid = len(valid_pairs)
        n_samples = min(n_valid, samples_per_dataset)
        
        # Random sampling
        np.random.seed(RANDOM_STATE)
        if n_valid > 0:
            sampled_pairs = [valid_pairs[i] for i in np.random.choice(n_valid, n_samples, replace=False)]
            indices, sampled_data = zip(*sampled_pairs)
        else:
            indices, sampled_data = [], []
        
        balanced_data.extend(sampled_data)
        balanced_metadata.append({
            **info,
            'sampled_indices': list(indices),
            'n_total': len(data),
            'n_valid': n_valid,
            'n_sampled': n_samples,
            'sampling_rate': n_samples / n_valid if n_valid > 0 else 0
        })
        
        print(f"   {info['filename']}: {n_samples:,}/{n_valid:,} sampled ({n_samples/n_valid*100:.1f}%)" if n_valid > 0 else f"   {info['filename']}: No valid data")
    
    return balanced_data, balanced_metadata


def load_and_preprocess_datasets(model_type='lda', label_filter=None):
    """
    Loads and preprocesses all CSVs.
    Returns a list of dataset_info with processed documents.
    
    Args:
        model_type: 'lda' for list of tokens, 'bertopic' for full text
        label_filter: None (all), 0 (ham), or 1 (phishing)
    """
    csv_files = _get_csv_files()
    if not csv_files:
        print("⚠️  No CSV files found.")
        return []
    
    label_name = "ALL" if label_filter is None else ("HAM" if label_filter == 0 else "PHISHING")
    print(f"\n--- LOADING {len(csv_files)} CSV FILES (Filter: {label_name}) ---")
    dataset_info = []
    
    for csv_file in csv_files:
        filename = csv_file.name
        print(f"\n📂 Processing: {filename}")
        
        try:
            df = pd.read_csv(csv_file)
            body_col = _find_body_column(df)
            
            if not body_col:
                print(f"   ⚠️  No body column found, skipping")
                continue
            
            # Check label column
            if 'label' not in df.columns:
                print(f"   ⚠️  No label column found, skipping")
                continue
            
            # Filter by label if specified
            if label_filter is not None:
                df = df[df['label'] == label_filter].copy()
                if len(df) == 0:
                    print(f"   ⚠️  No documents with label={label_filter}")
                    continue
            
            # Preprocess
            processed_data = preprocess_documents(df, body_col, model_type=model_type)
            
            dataset_info.append({
                'csv_file': csv_file,
                'df': df.copy(),
                'filename': filename,
                'body_col': body_col,
                'processed_data': processed_data,
                'label_filter': label_filter
            })
            
            print(f"   ✓ Loaded {len(df)} emails (label={label_filter})")
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            import traceback
            traceback.print_exc()
    
    return dataset_info


# =============================================================================
# LDA TOPIC MODELING 
# =============================================================================

def apply_lda_modeling(csv_files=None, n_topics=None, random_state=None, label_filter=None):
    """
    Applies LDA topic modeling to the datasets.
    
    Args:
        csv_files: List of CSV file paths (optional, if None uses all in DATA_DIR)
        n_topics: Number of topics (optional, if None uses LDA_N_TOPICS)
        random_state: Random seed (optional, if None uses RANDOM_STATE)
        label_filter: None (all), 0 (ham), or 1 (phishing)
    
    Returns:
        dict: Metadata with model results
    """
    label_name = "ALL" if label_filter is None else ("HAM" if label_filter == 0 else "PHISHING")
    print("\n" + "="*80)
    print(f"LDA TOPIC MODELING - {label_name}")
    print("="*80)
    
    # Configuration
    n_topics = n_topics or LDA_N_TOPICS
    random_state = random_state or RANDOM_STATE
    set_global_seed(random_state)
    
    # Load and preprocess datasets (tokens for LDA)
    dataset_info = load_and_preprocess_datasets(model_type='lda', label_filter=label_filter)
    
    if not dataset_info:
        print("⚠️  No valid documents found.")
        return None
    
    # Rename key for compatibility
    for info in dataset_info:
        info['docs_tokens'] = info.pop('processed_data')
    
    # Balanced sampling
    all_docs_tokens, sampling_metadata = balanced_sampling(
        dataset_info, 
        SAMPLES_PER_DATASET, 
        key='docs_tokens'
    )
    
    # Update metadata
    for info, meta in zip(dataset_info, sampling_metadata):
        info.update(meta)
    
    if not all_docs_tokens:
        print("⚠️  No valid documents for LDA")
        return None
    
    # Bigrams
    print("\n--- BUILDING BIGRAMS ---")
    phrases = Phrases(all_docs_tokens, min_count=5, threshold=10)
    bigram_mod = Phraser(phrases)
    data_bigrams = [bigram_mod[doc] for doc in all_docs_tokens]

    stop_words_set = set(email_noise_filter())

    def filter_repetitive_bigrams(doc_tokens):
        cleaned_doc = []
        for token in doc_tokens:
            if '_' in token:
                parts = token.split('_')
                if len(set(parts)) == 1:
                    continue
                if any(p in stop_words_set for p in parts):
                    continue
            cleaned_doc.append(token)

        return cleaned_doc
    

    data_bigrams = [filter_repetitive_bigrams(doc) for doc in data_bigrams]

    print("   ✓ Bigrams created")
    
    # Dictionary
    print("\n--- CREATING DICTIONARY ---")
    id2word = corpora.Dictionary(data_bigrams)
    print(f"   Original vocabulary: {len(id2word):,} terms")
    
    id2word.filter_extremes(no_below=LDA_NO_BELOW, no_above=LDA_NO_ABOVE, keep_n=100000)
    print(f"   Filtered vocabulary: {len(id2word):,} terms")
    
    corpus = [id2word.doc2bow(text) for text in data_bigrams]
    
    # Train LDA
    print(f"\n--- TRAINING LDA ({n_topics} topics) ---")
    lda_model = LdaModel(
        corpus=corpus,
        id2word=id2word,
        num_topics=n_topics,
        random_state=random_state,
        chunksize=100,
        passes=LDA_PASSES,
        iterations=100,
        alpha='auto',
        eta='auto',
        per_word_topics=True
    )
    print("   ✓ Model trained")
    
    # Coherence
    print("\n--- CALCULATING COHERENCE ---")
    coherence_model = CoherenceModel(
        model=lda_model, 
        texts=data_bigrams, 
        dictionary=id2word, 
        coherence='c_v'
    )
    coherence_score = coherence_model.get_coherence()
    print(f"   📊 Coherence Score (C_v): {coherence_score:.4f}")
    
    # Extract topics
    print("\n--- GENERATED TOPICS ---")
    topic_labels = {}
    topic_details = []
    
    for topic_idx, topic in lda_model.print_topics(num_topics=n_topics, num_words=15):
        raw_words = re.findall(r'"([^"]*)"', topic)
        label = "_".join([w.capitalize() for w in raw_words[:3]])
        topic_labels[topic_idx] = label
        
        topic_details.append({
            'topic_id': topic_idx,
            'label': label,
            'top_words': raw_words[:10],
            'full_distribution': topic
        })
        
        print(f"   Topic {topic_idx} ({label}): {', '.join(raw_words[:10])}")

    fallback_topic_id = _get_dominant_lda_topic_id(lda_model, corpus, n_topics)
    fallback_topic_label = topic_labels.get(fallback_topic_id, topic_labels.get(0, "General_Topic"))
    
    # Assign topics to datasets
    print("\n--- ASSIGNING TOPICS TO DATASETS ---")
    
    # Determine column suffix based on label_filter
    if label_filter is None:
        col_name = 'topic_lda'
    elif label_filter == 0:
        col_name = 'topic_lda_ham'
    else:
        col_name = 'topic_lda_phishing'
    
    for info in dataset_info:
        df = info['df']
        filename = info['filename']
        docs_tokens = info['docs_tokens']
        
        # Reconstruct corpus for the dataset
        dataset_bigrams = [bigram_mod[doc] for doc in docs_tokens]
        dataset_corpus = [id2word.doc2bow(text) for text in dataset_bigrams]
        
        # Assign topics
        doc_topics = []
        for doc_bow in dataset_corpus:
            if not doc_bow:
                doc_topics.append(fallback_topic_id)
            else:
                topic_probs = sorted(
                    lda_model.get_document_topics(doc_bow),
                    key=lambda x: x[1],
                    reverse=True
                )
                doc_topics.append(topic_probs[0][0] if topic_probs else fallback_topic_id)
        
        # Map to labels
        final_topics = [
            topic_labels.get(tid, fallback_topic_label)
            for tid in doc_topics
        ]
        
        # Load full CSV and add/update column
        full_df = pd.read_csv(info['csv_file'])
        
        # Map topics to the correct indices
        topic_mapping = dict(zip(df.index, final_topics))
        full_df[col_name] = full_df.index.map(lambda idx: topic_mapping.get(idx, fallback_topic_label))
        
        output_path = OUTPUT_DIR / filename

        full_df.to_csv(output_path, index=False)
        
        # Stats
        topic_dist = full_df[col_name].value_counts()
        print(f"\n   {filename}:")
        print(topic_dist.head(5).to_string())
    
    # Metadata
    metadata = {
        'model': 'LDA',
        'label_filter': label_filter,
        'label_name': label_name,
        'n_topics': n_topics,
        'coherence_score': float(coherence_score),
        'vocabulary_size': len(id2word),
        'total_documents': len(all_docs_tokens),
        'sampling_strategy': 'balanced',
        'samples_per_dataset': SAMPLES_PER_DATASET,
        'parameters': {
            'passes': LDA_PASSES,
            'no_below': LDA_NO_BELOW,
            'no_above': LDA_NO_ABOVE,
            'random_state': random_state
        },
        'date': datetime.now().isoformat(),
        'topics': topic_details,
        'dataset_info': [
            {
                'filename': info['filename'],
                'n_total': info['n_total'],
                'n_sampled': info['n_sampled'],
                'sampling_rate': info['sampling_rate']
            }
            for info in dataset_info
        ]
    }
    
    suffix = '' if label_filter is None else f'_{label_name.lower()}'
    metadata_path = OUTPUT_DIR / f'lda_metadata{suffix}.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n   ✓ Metadata saved: {metadata_path}")
    print(f"\n✅ LDA COMPLETED - Coherence: {coherence_score:.4f}")
    
    return metadata


# =============================================================================
# BERTOPIC MODELING
# =============================================================================

def apply_bertopic_modeling(csv_files=None, min_cluster_size=None, random_state=None, label_filter=None):
    """
    Applies BERTopic modeling to the datasets.
    
    Args:
        csv_files: List of CSV file paths (optional, if None uses all in DATA_DIR)
        min_cluster_size: Minimum cluster size (optional, if None uses BERTOPIC_MIN_CLUSTER_SIZE)
        random_state: Random seed (optional, if None uses RANDOM_STATE)
        label_filter: None (all), 0 (ham), or 1 (phishing)
    
    Returns:
        dict: Metadata with model results
    """
    model_type = 'bertopic'
    label_name = "ALL" if label_filter is None else ("HAM" if label_filter == 0 else "PHISHING")

    print("\n" + "="*80)
    print(f"BERTOPIC MODELING - {label_name}")
    print("="*80)
    
    # Configuration
    min_cluster_size = min_cluster_size or BERTOPIC_MIN_CLUSTER_SIZE
    random_state = random_state or RANDOM_STATE
    set_global_seed(random_state)
    
    # Load and preprocess datasets (texts for BERTopic)
    dataset_info = load_and_preprocess_datasets(model_type=model_type, label_filter=label_filter)
    
    if not dataset_info:
        print("⚠️  No valid documents found.")
        return None
    
    # Rename key for compatibility
    for info in dataset_info:
        info['documents'] = info.pop('processed_data')
    
    # Balanced sampling
    all_documents, sampling_metadata = balanced_sampling(
        dataset_info,
        SAMPLES_PER_DATASET,
        key='documents'
    )
    
    # Update metadata
    for info, meta in zip(dataset_info, sampling_metadata):
        info.update(meta)
    
    all_documents = [doc for doc in all_documents if doc.strip()]
    print(f"\n   📊 Total valid documents: {len(all_documents):,}")
    
    if len(all_documents) < 10:
        print("⚠️  Not enough documents for BERTopic")
        return None
    
    # Embeddings
    print("\n--- GENERATING EMBEDDINGS ---")
    embedding_model = SentenceTransformer(BERTOPIC_EMBEDDING_MODEL, device=DEVICE)
    
    embeddings = embedding_model.encode(
        all_documents,
        show_progress_bar=True,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    print(f"   ✓ Embeddings shape: {embeddings.shape}")
    
    # UMAP
    print("\n--- DIMENSIONALITY REDUCTION (UMAP) ---")
    umap_model = UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,
        metric='cosine',
        random_state=random_state
    )
    
    # HDBSCAN
    print("\n--- CLUSTERING (HDBSCAN) ---")
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        metric='euclidean',
        cluster_selection_method='eom',
        prediction_data=True
    )
    
    # Vectorizer
    _download_nltk_resources()
    
    stop_words = email_noise_filter()
    
    vectorizer_model = CountVectorizer(
        ngram_range=(1, 2),
        stop_words=stop_words,
        min_df=2
    )
    
    # Representation
    print("\n--- SETTING UP REPRESENTATION MODELS ---")
    representation_model = {
        "KeyBERT": KeyBERTInspired(),
        "MMR": MaximalMarginalRelevance(diversity=0.5),
    }
    
    # Train BERTopic
    print("\n--- TRAINING BERTOPIC MODEL ---")
    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        representation_model=representation_model,
        top_n_words=10,
        verbose=True,
        calculate_probabilities=True
    )
    
    topics, probs = topic_model.fit_transform(all_documents, embeddings)
    
    print("\n--- REDUCING OUTLIERS ---")
    new_topics = topic_model.reduce_outliers(
        all_documents, 
        topics, 
        strategy="embeddings",
        probabilities=probs 
    )
    # Update topics with the reduced version
    topic_model.update_topics(all_documents, topics=new_topics)
    topics = new_topics

    # Recalculate info after reducing
    topic_info = topic_model.get_topic_info()

    n_topics = len(set(topics)) - (1 if -1 in topics else 0)
    n_outliers = list(topics).count(-1)
    
    print(f"\n   ✓ Found {n_topics} topics")
    print(f"   ✓ Outliers: {n_outliers} ({n_outliers/len(topics)*100:.1f}%)")
    
    # Topic labels
    print("\n--- GENERATED TOPICS ---")
    topic_info = topic_model.get_topic_info()
    topic_labels = {}
    
    for idx, row in topic_info.iterrows():
        topic_id = row['Topic']
        if topic_id == -1:
            topic_labels[topic_id] = "Outliers"
        else:
            words = [w for w, _ in topic_model.get_topic(topic_id)[:3]]
            label = "_".join([w.capitalize() for w in words])
            topic_labels[topic_id] = label

    valid_topic_info = topic_info[topic_info['Topic'] != -1]
    fallback_topic_id = int(valid_topic_info.sort_values('Count', ascending=False).iloc[0]['Topic']) if not valid_topic_info.empty else 0
    fallback_topic_label = topic_labels.get(fallback_topic_id, "General_Topic")
    
    # Show topics
    for topic_id, label in topic_labels.items():
        if topic_id == -1:
            continue
        words = [w for w, _ in topic_model.get_topic(topic_id)[:10]]
        count = topic_info[topic_info['Topic'] == topic_id]['Count'].values[0]
        print(f"   Topic {topic_id} ({label}): {count} docs")
        print(f"      {', '.join(words)}")
    
    # Assign topics to datasets
    print("\n--- ASSIGNING TOPICS TO DATASETS ---")
    doc_counter = 0
    
    # Determine column suffix based on label_filter
    if label_filter is None:
        col_name = 'topic_bertopic'
    elif label_filter == 0:
        col_name = 'topic_bertopic_ham'
    else:
        col_name = 'topic_bertopic_phishing'
    
    for info in dataset_info:
        df = info['df']
        filename = info['filename']
        documents = info['documents']
        sampled_indices = info['sampled_indices']
        
        # Array of topics
        all_topics_for_dataset = [-1] * len(documents)
        
        for local_idx, global_sample_idx in enumerate(sampled_indices):
            if doc_counter < len(topics):
                all_topics_for_dataset[global_sample_idx] = topics[doc_counter]
                doc_counter += 1

        # Infer topics for non-sampled valid documents
        unsampled_valid_indices = [
            idx for idx, text in enumerate(documents)
            if idx not in sampled_indices and isinstance(text, str) and text.strip()
        ]
        if unsampled_valid_indices:
            unsampled_docs = [documents[idx] for idx in unsampled_valid_indices]
            inferred_topics, _ = topic_model.transform(unsampled_docs)
            for local_idx, inferred_topic in enumerate(inferred_topics):
                all_topics_for_dataset[unsampled_valid_indices[local_idx]] = inferred_topic

        # Replace outliers/empty assignments with fallback topic
        all_topics_for_dataset = [
            fallback_topic_id if topic_id == -1 else topic_id
            for topic_id in all_topics_for_dataset
        ]
        
        # Map to labels
        final_topics = [
            topic_labels.get(tid, fallback_topic_label)
            for tid in all_topics_for_dataset
        ]
        
        # Load full CSV and add/update column
        full_df = pd.read_csv(info['csv_file'])
        
        # Map topics to the correct indexes
        topic_mapping = dict(zip(df.index, final_topics))
        full_df[col_name] = full_df.index.map(lambda idx: topic_mapping.get(idx, fallback_topic_label))
        
        output_path = OUTPUT_DIR / filename

        full_df.to_csv(output_path, index=False)
        
        # Stats
        topic_dist = full_df[col_name].value_counts()
        print(f"\n   {filename}:")
        print(topic_dist.head(5).to_string())
    
    # Metadata
    metadata = {
        'model': 'BERTopic',
        'label_filter': label_filter,
        'label_name': label_name,
        'embedding_model': BERTOPIC_EMBEDDING_MODEL,
        'n_topics': n_topics,
        'n_outliers': n_outliers,
        'outlier_percentage': float(n_outliers / len(topics) * 100),
        'total_documents': len(all_documents),
        'sampling_strategy': 'balanced',
        'samples_per_dataset': SAMPLES_PER_DATASET,
        'parameters': {
            'min_cluster_size': min_cluster_size,
            'random_state': random_state
        },
        'date': datetime.now().isoformat(),
        'topics': [
            {
                'topic_id': int(topic_id),
                'label': label,
                'count': int(topic_info[topic_info['Topic'] == topic_id]['Count'].values[0]),
                'words': [w for w, _ in topic_model.get_topic(topic_id)[:10]] if topic_id != -1 else []
            }
            for topic_id, label in topic_labels.items()
        ],
        'dataset_info': [
            {
                'filename': info['filename'],
                'n_total': info['n_total'],
                'n_sampled': info['n_sampled'],
                'sampling_rate': info['sampling_rate']
            }
            for info in dataset_info
        ]
    }
    
    suffix = '' if label_filter is None else f'_{label_name.lower()}'
    metadata_path = OUTPUT_DIR / f'bertopic_metadata{suffix}.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n   ✓ Metadata saved: {metadata_path}")
    print(f"\n✅ BERTOPIC COMPLETED - Topics: {n_topics}, Outliers: {n_outliers/len(topics)*100:.1f}%")
    
    return metadata