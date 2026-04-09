import pandas as pd
import numpy as np
import torch
import re
import glob
import os
import json
from datetime import datetime
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
import spacy
from spellchecker import SpellChecker
from collections import Counter
import textdescriptives as td

# --- SETUP (global, fuera de la clase) ---
nlp = spacy.load("en_core_web_lg")
nlp.add_pipe("textdescriptives/coherence")
nlp.add_pipe("textdescriptives/readability")
spell = SpellChecker()



# --- CONFIGURATION ---
INPUT_FOLDER = './phishing_data_scored'   # Where the CSVs are located
OUTPUT_FOLDER = './phishing_data_scored'  # Where the results will be saved
TEXT_COL = 'body'                   # Name of the text column
SAMPLE_PER_FILE = 2000              # How many emails to take from each CSV for calibration
MODEL_NAME = 'distilgpt2'           # Language model for perplexity

# Create output folder if it doesn't exist
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# --- OPTIMIZED SCORING CLASS ---
class EmailQualityScorer:
    def __init__(self, model_name, device='cpu'):
        print(f"Loading model {model_name} on {device}...")
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        self.model.eval()
        
        self.median_perplexity = None
        self.symbol_threshold = None


    def _clean_noise(self, text):
        if not isinstance(text, str): return ""
        text = re.sub(r'<[^>]+>', ' ', text)
        text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
        text = re.sub(r'\S+@\S+\.\S+', ' ', text)
        text = re.sub(r'\b\d{1,3}(?:\.\d{1,3}){3}\b', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _calculate_garbage_score(self, text):
        if not isinstance(text, str) or len(text.strip()) == 0: 
            return 1.0

        cleaned_text = self._clean_noise(text)
        
        if len(cleaned_text) < 5: return 1.0

        symbols = len(re.findall(r'[<>/{}[\]\\|=+*&^%$#@!]', cleaned_text))
        symbol_density = symbols / len(cleaned_text)

        words = cleaned_text.split()
        long_words_chars = sum(len(w) for w in words if len(w) > 40)
        long_word_ratio = long_words_chars / len(cleaned_text)

        unique_words = set(words)
        repetition_ratio = 1.0 - (len(unique_words) / len(words)) if words else 0

        return max(symbol_density, long_word_ratio, repetition_ratio)
    def _grammar_error_rate(self, text):
        try:
            doc = nlp(text)
            words = [token.text for token in doc if token.is_alpha]
            n_words = max(1, len(words))
            errors = 0

            # 1. Errores ortográficos
            misspelled = spell.unknown(words)
            errors += len(misspelled)

            # 2. Frases sin verbo
            for sent in doc.sents:
                if not any(token.pos_ == "VERB" for token in sent):
                    errors += 1

            # 3. Frases demasiado cortas o largas
            for sent in doc.sents:
                if len(sent) < 3 or len(sent) > 30:
                    errors += 1

            # 4. Repetición excesiva de palabras
            word_counts = Counter([w.lower() for w in words])
            max_repeat = max(word_counts.values()) if word_counts else 0
            if (max_repeat / n_words) > 0.2:
                errors += 1

            # 5. Frases sin puntuación final
            for sent in doc.sents:
                if not str(sent).strip().endswith(('.', '!', '?')):
                    errors += 1

            return errors / n_words
        except Exception:
            return 1.0  # Si falla, penaliza máximo


    def _get_textdescriptives(self, text):
        try:
            doc = nlp(text)
            coherence = doc._.coherence.get("first_order_coherence", 0) or 0
            readability = doc._.readability.get("flesch_reading_ease", 0) or 0
            return coherence, readability
        except Exception:
            return 0, 0
        

    def calc_raw_perplexity(self, text):
        try:
            tokens = self.tokenizer.encode(text, return_tensors='pt', max_length=512, truncation=True).to(self.device)
            if tokens.size(1) < 2: 
                return None
            with torch.no_grad():
                outputs = self.model(tokens, labels=tokens)
                return torch.exp(outputs.loss).item()
        except:
            return None

    def fit(self, text_series):
        """
        Calculates global parameters using a mixed series of texts.
        """
        print("\n--- STARTING GLOBAL CALIBRATION ---")
        clean_series = text_series.dropna().astype(str)
        
        # 1. Calibrate Garbage Threshold (IQR)
        print("Calculating garbage scores...")
        densities = clean_series.apply(self._calculate_garbage_score)
        Q3 = np.percentile(densities, 75)
        IQR = Q3 - np.percentile(densities, 25)
        self.symbol_threshold = Q3 + (1.5 * IQR)
        
        # 2. Calibrate Perplexity (Median)
        # Filter obvious garbage to avoid biasing the median
        clean_subset = clean_series[densities < self.symbol_threshold]
        # Take a sub-sample if too large to avoid long fitting times
        if len(clean_subset) > 5000:
            clean_subset = clean_subset.sample(5000, random_state=42)
            
        perplexities = []
        print(f"Calculating base perplexity on {len(clean_subset)} clean samples...")
        for text in tqdm(clean_subset):
            perp = self.calc_raw_perplexity(text)
            if perp: 
                perplexities.append(perp)
            
        self.median_perplexity = np.median(perplexities) if perplexities else 50.0
        
        print(f"✅ CALIBRATION COMPLETE:")
        print(f"   -> Max Symbol Density (Threshold): {self.symbol_threshold:.4f}")
        print(f"   -> Median Perplexity (Baseline): {self.median_perplexity:.2f}")
        
    def score(self, text):
        text = str(text)

        # 1. Garbage check (filtro duro)
        density = self._calculate_garbage_score(text)
        if density > self.symbol_threshold:
            return 0.1

        # 2. Perplexity score (0 a 1, mayor = mejor)
        perp = self.calc_raw_perplexity(text)
        if perp is None:
            return 0.0
        perplexity_score = 1 / (1 + (perp / self.median_perplexity) ** 2)

        # 3. Grammar error rate → normalizada a [0, 1]
        ger = self._grammar_error_rate(text)
        grammar_score = 1 / (1 + ger * 10)

        # 4. Coherencia y legibilidad
        coherence, readability = self._get_textdescriptives(text)
        readability_score = max(0.0, min(1.0, readability / 100))
        coherence_score = max(0.0, min(1.0, coherence))

        # 5. Score final: media aritmética simple (pesos iguales = 0.25 cada uno)
        components = [perplexity_score, grammar_score, readability_score, coherence_score]
        final_score = sum(components) / len(components)

        return round(final_score, 4)

    def score_with_components(self, text):
        text = str(text)

        density = self._calculate_garbage_score(text)
        if density > self.symbol_threshold:
            return {
                'quality_score_raw': 0.1,
                'perplexity': np.nan,
                'grammar': np.nan,
                'readability': np.nan,
                'coherence': np.nan
            }

        perp = self.calc_raw_perplexity(text)
        if perp is None:
            return {
                'quality_score_raw': 0.0,
                'perplexity': np.nan,
                'grammar': np.nan,
                'readability': np.nan,
                'coherence': np.nan
            }

        perplexity_score = 1 / (1 + (perp / self.median_perplexity) ** 2)

        ger = self._grammar_error_rate(text)
        grammar_score = 1 / (1 + ger * 10)

        coherence, readability = self._get_textdescriptives(text)
        readability_score = max(0.0, min(1.0, readability / 100))
        coherence_score = max(0.0, min(1.0, coherence))

        components = [perplexity_score, grammar_score, readability_score, coherence_score]
        final_score = round(sum(components) / len(components), 4)

        return {
            'quality_score_raw': final_score,
            'perplexity': round(float(perplexity_score), 6),
            'grammar': round(float(grammar_score), 6),
            'readability': round(float(readability_score), 6),
            'coherence': round(float(coherence_score), 6)
        }

# --- PIPELINE EXECUTION ---


def apply_scoring_to_datasets():
    # Detect device (GPU is vital for perplexity)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 1. Initialize Scorer
    scorer = EmailQualityScorer(model_name=MODEL_NAME, device=device) 
    
    # Get list of files
    csv_files = glob.glob(os.path.join(INPUT_FOLDER, "*.csv"))
    print(f"Encontrados {len(csv_files)} archivos CSV.")

    # ---------------------------------------------------------
    # PHASE 1: SAMPLE COLLECTION (For Global Calibration)
    # ---------------------------------------------------------
    calibration_texts = []
    
    print("\n--- PHASE 1: SAMPLE COLLECTION ---")
    for file in csv_files:
        try:
            df_iter = pd.read_csv(file)
            if TEXT_COL in df_iter.columns:
                # Take random sample to avoid order bias
                sample_size = min(len(df_iter), SAMPLE_PER_FILE)
                sample = df_iter[TEXT_COL].dropna().sample(sample_size, random_state=42)
                calibration_texts.extend(sample.tolist())
                print(f"  ✓ {os.path.basename(file)}: {sample_size} samples")
            else:
                print(f"  ⚠️ Warning: Column '{TEXT_COL}' not found in {os.path.basename(file)}")
        except Exception as e:
            print(f"  ❌ Error reading {file} for calibration: {e}")

    # Convert to Series and Calibrate
    print(f"\nTotal texts for calibration: {len(calibration_texts)}")
    calibration_series = pd.Series(calibration_texts)
    scorer.fit(calibration_series)

    # ---------------------------------------------------------
    # PHASE 2: GLOBAL SCORING BY LABEL (ALL DATASETS)
    # ---------------------------------------------------------
    print("\n--- PHASE 2: GLOBAL SCORING BY LABEL (ALL DATASETS) ---")

    temp_folder = os.path.join(OUTPUT_FOLDER, "_tmp_raw_scores")
    os.makedirs(temp_folder, exist_ok=True)

    for file in csv_files:
        filename = os.path.basename(file)
        print(f"\nProcessing (global): {filename}...")

        try:
            df = pd.read_csv(file)

            if TEXT_COL not in df.columns:
                print(f"  ⚠️ Skipping {filename} (missing column '{TEXT_COL}')")
                continue

            if 'label' not in df.columns:
                print(f"  ⚠️ Skipping {filename} (missing column 'label')")
                continue

            # 1. Apply raw scoring (using global calibration) + component columns
            tqdm.pandas(desc=f"  Scoring {filename}")
            component_df = pd.DataFrame(df[TEXT_COL].progress_apply(scorer.score_with_components).tolist())
            df = pd.concat([df, component_df], axis=1)

            # 2. Save temporary file with raw scores
            temp_file = os.path.join(temp_folder, filename)
            df.to_csv(temp_file, index=False)
            print(f"  ✓ Saved temporary file: {filename} ({len(df)} rows)")

        except Exception as e:
            print(f"  ❌ Error processing {filename}: {e}")

    # ---------------------------------------------------------
    # PHASE 3: NORMALIZATION BY DATASET
    # ---------------------------------------------------------
    print("\n--- PHASE 3: NORMALIZATION BY DATASET ---")

    # List to store statistics for each dataset
    dataset_stats = []

    for file in csv_files:
        filename = os.path.basename(file)
        temp_file = os.path.join(temp_folder, filename)

        if not os.path.exists(temp_file):
            continue

        print(f"\nProcessing (normalization): {filename}...")

        try:
            df = pd.read_csv(temp_file)

            # 1. Z-score normalization separated by label (per dataset)
            def _zscore(s):
                std = s.std()
                if std > 0:
                    return (s - s.mean()) / std
                return pd.Series(0.0, index=s.index)

            df['quality_score_normalized'] = (
                df.groupby('label')['quality_score_raw'].transform(_zscore)
            )

            # 2. 0-1 scaling separated by label (per dataset)
            def _minmax(s):
                min_score = s.min()
                max_score = s.max()
                if max_score > min_score:
                    return (s - min_score) / (max_score - min_score)
                return pd.Series(0.5, index=s.index)

            df['quality_score_scaled'] = (
                df.groupby('label')['quality_score_raw'].transform(_minmax)
            )

            # Save result per dataset in the output folder
            n_before = len(df)
            out_file = os.path.join(OUTPUT_FOLDER, filename)
            df.to_csv(out_file, index=False)
            print(f"  ✓ Saved: {filename} ({len(df)} rows)")

            # Calculate dataset statistics (global and by label)
            mean_score = df['quality_score_raw'].mean()
            std_score = df['quality_score_raw'].std()
            min_score = df['quality_score_raw'].min()
            max_score = df['quality_score_raw'].max()

            stats = {
                'filename': filename,
                'n_samples': int(n_before),
                'mean_score': float(mean_score),
                'std_score': float(std_score),
                'median_score': float(df['quality_score_raw'].median()),
                'min_score': float(min_score),
                'max_score': float(max_score),
                'pct_low_quality': float((df['quality_score_raw'] < 0.2).sum() / len(df) * 100),
                'pct_high_quality': float((df['quality_score_raw'] > 0.7).sum() / len(df) * 100)
            }

            for label_value in [0, 1]:
                df_label = df[df['label'] == label_value]
                stats[f'n_samples_label_{label_value}'] = int(len(df_label))
                if len(df_label) > 0:
                    stats[f'mean_score_label_{label_value}'] = float(df_label['quality_score_raw'].mean())
                    stats[f'std_score_label_{label_value}'] = float(df_label['quality_score_raw'].std())
                    stats[f'median_score_label_{label_value}'] = float(df_label['quality_score_raw'].median())
                    stats[f'min_score_label_{label_value}'] = float(df_label['quality_score_raw'].min())
                    stats[f'max_score_label_{label_value}'] = float(df_label['quality_score_raw'].max())
                else:
                    stats[f'mean_score_label_{label_value}'] = 0.0
                    stats[f'std_score_label_{label_value}'] = 0.0
                    stats[f'median_score_label_{label_value}'] = 0.0
                    stats[f'min_score_label_{label_value}'] = 0.0
                    stats[f'max_score_label_{label_value}'] = 0.0
            dataset_stats.append(stats)

            # Show summary
            print(f"  📊 Estadísticas:")
            print(f"     - Media: {mean_score:.3f} ± {std_score:.3f}")
            print(f"     - Mediana: {stats['median_score']:.3f}")
            print(f"     - Rango: [{min_score:.3f}, {max_score:.3f}]")
            print(f"     - Baja calidad (<0.2): {stats['pct_low_quality']:.1f}%")
            print(f"     - Alta calidad (>0.7): {stats['pct_high_quality']:.1f}%")

        except Exception as e:
            print(f"  ❌ Error procesando {filename}: {e}")

    # Clean temporary files
    try:
        for file in os.listdir(temp_folder):
            os.remove(os.path.join(temp_folder, file))
        os.rmdir(temp_folder)
    except Exception:
        pass

    # ---------------------------------------------------------
    # PHASE 4: SAVE METADATA AND STATISTICS
    # ---------------------------------------------------------
    print("\n--- PHASE 4: SAVING METADATA ---")
    
    # Calibration metadata
    metadata = {
        'model': MODEL_NAME,
        'calibration_samples_total': len(calibration_texts),
        'samples_per_file': SAMPLE_PER_FILE,
        'median_perplexity': float(scorer.median_perplexity),
        'symbol_threshold': float(scorer.symbol_threshold),
        'device': device,
        'date': datetime.now().isoformat(),
        'text_column': TEXT_COL
    }
    
    metadata_path = os.path.join(OUTPUT_FOLDER, 'calibration_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Metadata saved to: {metadata_path}")
    
    # Dataset statistics
    stats_df = pd.DataFrame(dataset_stats)
    stats_path = os.path.join(OUTPUT_FOLDER, 'dataset_statistics.csv')
    stats_df.to_csv(stats_path, index=False)
    print(f"✓ Statistics saved to: {stats_path}")
    
    # Show summary table
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    print(stats_df.to_string(index=False))
    print("="*80)
    
    print("\n✅ PROCESS COMPLETED")
    print(f"📁 Processed files saved in {OUTPUT_FOLDER}")
    print(f"📊 Added columns:")
    print(f"   - quality_score_raw: Raw score (comparable across datasets)")
    print(f"   - perplexity: Perplexity component score (0-1)")
    print(f"   - grammar: Grammar component score (0-1)")
    print(f"   - readability: Readability component score (0-1)")
    print(f"   - coherence: Coherence component score (0-1)")
    print(f"   - quality_score_normalized: Z-score by dataset and label")
    print(f"   - quality_score_scaled: Scale 0-1 by dataset and label")


def select_top_scored_rows(total_rows, input_folder=OUTPUT_FOLDER):
    if total_rows % 2 != 0:
        raise ValueError("total_rows must be even to balance label 0 and 1.")

    all_files = glob.glob(os.path.join(input_folder, "*.csv"))

    csv_files = [
        f for f in all_files 
        if not os.path.basename(f).startswith("selected_") 
        and os.path.basename(f) != "dataset_statistics.csv"
    ]
    if not csv_files:
        raise ValueError(f"No CSV files found in {input_folder}.")

    per_label_target = total_rows // 2

    datasets_by_label = {0: [], 1: []}

    for file in csv_files:
        filename = os.path.basename(file)
        df = pd.read_csv(file)

        if TEXT_COL not in df.columns:
            continue
        if 'label' not in df.columns:
            continue

        score_col = 'quality_score_scaled'
        if score_col not in df.columns:
            raise ValueError(
                f"Scoring column '{score_col}' not found. "
                "Run scoring first."
            )

        for label_value in [0, 1]:
            df_label = df[df['label'] == label_value].copy()
            if len(df_label) > 0:
                df_label['source_file'] = os.path.splitext(filename)[0]
                datasets_by_label[label_value].append((filename, df_label, score_col))

    selected_frames = []

    for label_value in [0, 1]:
        datasets = datasets_by_label[label_value]
        if not datasets:
            raise ValueError(f"No datasets with label {label_value} found.")

        datasets = sorted(datasets, key=lambda x: x[0])
        n_datasets = len(datasets)

        base = per_label_target // n_datasets
        remainder = per_label_target % n_datasets

        for idx, (filename, df_label, score_col) in enumerate(datasets):
            take_n = base + (1 if idx < remainder else 0)
            if len(df_label) < take_n:
                raise ValueError(
                    f"Dataset {filename} does not have enough rows for label {label_value} "
                    f"({len(df_label)} < {take_n})."
                )

            df_top = df_label.sort_values(by=score_col, ascending=False).head(take_n)
            selected_frames.append(df_top)

    selected_df = pd.concat(selected_frames, ignore_index=True)

    selected_df.to_csv(os.path.join(OUTPUT_FOLDER, f"selected_top_{total_rows}_scored.csv"), index=False)

    return selected_df


def select_bottom_scored_rows(total_rows, input_folder=OUTPUT_FOLDER):
    if total_rows % 2 != 0:
        raise ValueError("total_rows must be even to balance label 0 and 1.")

    all_files = glob.glob(os.path.join(input_folder, "*.csv"))

    csv_files = [
        f for f in all_files 
        if not os.path.basename(f).startswith("selected_") 
        and os.path.basename(f) != "dataset_statistics.csv"
    ]

    if not csv_files:
        raise ValueError(f"No CSV files found in {input_folder}.")

    per_label_target = total_rows // 2
    datasets_by_label = {0: [], 1: []}

    # Collection of processed data
    for file in csv_files:
        filename = os.path.basename(file)
        # Avoid processing previous selection files
        if filename.startswith("selected_"): continue 
        
        df = pd.read_csv(file)
        if TEXT_COL not in df.columns or 'label' not in df.columns:
            continue

        score_col = 'quality_score_scaled'
        if score_col not in df.columns:
            raise ValueError(
                f"Scoring column '{score_col}' not found. "
                "Run scoring first."
            )

        for label_value in [0, 1]:
            df_label = df[df['label'] == label_value].copy()
            if len(df_label) > 0:
                df_label['source_file'] = os.path.splitext(filename)[0]
                datasets_by_label[label_value].append((filename, df_label, score_col))

    selected_frames = []

    # Selection of the WORST (Bottom) scored rows per label, distributed across datasets
    for label_value in [0, 1]:
        datasets = datasets_by_label[label_value]
        if not datasets: continue

        datasets = sorted(datasets, key=lambda x: x[0])
        n_datasets = len(datasets)
        base = per_label_target // n_datasets
        remainder = per_label_target % n_datasets

        for idx, (filename, df_label, score_col) in enumerate(datasets):
            take_n = base + (1 if idx < remainder else 0)
        
            df_bottom = df_label.sort_values(by=score_col, ascending=True).head(take_n)
            selected_frames.append(df_bottom)

    selected_df = pd.concat(selected_frames, ignore_index=True)

    output_path = os.path.join(OUTPUT_FOLDER, f"selected_bottom_{total_rows}_scored.csv")
    selected_df.to_csv(output_path, index=False)

    return selected_df