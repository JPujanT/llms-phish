# ============================================================================
# MAIN MENU - Simplified Data Loading and Preprocessing
# ============================================================================

import os
import sys
import argparse
from pathlib import Path
import pandas as pd

from topic_modeling import apply_bertopic_modeling, apply_lda_modeling
from keywords_and_synonyms_extraction import apply_keywords_and_synonyms_extraction_to_datasets

from load_data import (
    download_and_process_phishing_monkey,
    download_and_process_phishing_pot,
    download_and_process_spamassasin,
    download_and_process_nigerian_fraud,
    load_and_save_dataset,
    DATA_DIR,
    DATASETS
)

from preprocessing_data import (
    extract_email_message,
    clean_data,
    extract_urls,
    fill_empty_urls,
    remove_similar,
    filter_body_outliers,
    Translator
)
from scoring import apply_scoring_to_datasets, select_top_scored_rows, select_bottom_scored_rows
from generation import generate_phishing_emails, MODEL_CONFIGS
from detection import run_detection, DETECTOR_MODELS


def print_main_menu():
    """Displays the main menu."""
    print("\n" + "="*70)
    print("PHISHING EMAIL DATASET MANAGER")
    print("="*70)
    print("\nSelect an option:\n")
    print("  1. Download and process predefined datasets")
    print("  2. Process local email file")
    print("  3. Score all datasets")
    print("  4. Apply topic modeling to all datasets")
    print("  5. Extract keywords / synonyms from datasets")
    print("  6. Generate phishing emails")
    print("  7. Detect phishing emails")
    print("  0. Exit")
    print("\n" + "="*70)

def print_datasets_menu():
    """Displays available datasets."""
    print("\n" + "-"*70)
    print("AVAILABLE DATASETS")
    print("-"*70 + "\n")
    print("  1. Kaggle datasets (CEAS_08, Enron, Ling, TREC 2007)")
    print("  2. SpamAssassin public corpus")
    print("  3. Nigerian Fraud v2 corpus")
    print("  4. Phishing Monkey corpus")
    print("  5. Phishing Pot corpus")
    print("  6. All datasets")
    print("  0. Cancel")
    print("\n" + "-"*70)


def apply_preprocessing_to_csv(csv_path: Path) -> Path:
    """
    Applies preprocessing to a CSV file and saves the result.
    
    Args:
        csv_path: Path to the input CSV file
        
    Returns:
        Path to the preprocessed CSV file
    """
    print(f"\n📝 Applying preprocessing to {csv_path.name}...")
    
    try:
        # Load the CSV
        df = pd.read_csv(csv_path)
        print(f"   ✓ Loaded {len(df)} rows")
        
        # Detect body column
        body_col = None
        for col in ['body', 'message', 'text', 'content', 'email']:
            if col in df.columns:
                body_col = col
                break
        
        if not body_col:
            print(f"   ⚠ Warning: Could not find body column. Skipping preprocessing.")
            return csv_path
        
        # Rename to 'body' if needed
        if body_col != 'body':
            df = df.rename(columns={body_col: 'body'})
        
        # Apply preprocessing pipeline
        print("   🔄 Extracting MIME content...")
        df['body_raw'] = df['body']
        df['body_parsed'] = df['body_raw'].apply(extract_email_message)
        
        print("   🧹 Cleaning data...")
        df = clean_data(df, column='body_parsed')
        
        print("   🔗 Extracting URLs...")
        df = extract_urls(df, column='body_parsed')

        df = fill_empty_urls(df, column_name='urls')

        print("   🧹 Removing similar emails...")
        df = remove_similar(df, column="body_parsed")

        tr = Translator()
        df = tr.translate_dataframe_column(df, column='body_parsed', batch_size=16)

        english_whitelist = r'[^a-zA-Z0-9!?. ,:;\'"()\[\]\-_/@&#~=%+]'
        df['body_parsed_translated'] = df['body_parsed_translated'].str.replace(english_whitelist, ' ', regex=True)

        # Apply same whitelist to subject if it exists
        if 'subject' in df.columns:
            df['subject'] = df['subject'].str.replace(english_whitelist, ' ', regex=True)

        # Remove bodies version and MIME-related columns
        cols_a_borrar = [c for c in df.columns if (c.startswith('body') and c != 'body_parsed_translated') or 'mime' in c.lower()]
        df = df.drop(columns=cols_a_borrar)

        df = df.rename(columns={'body_parsed_translated': 'body'})
        
        df = filter_body_outliers(df, 'body', 'label')

        # Save preprocessed CSV (overwrite original)
        df.to_csv(csv_path, index=False)
        print(f"   ✅ Saved to: {csv_path}")
        print(f"      Final rows: {len(df)}")
        
        return csv_path
        
    except Exception as e:
        print(f"   ❌ Error preprocessing {csv_path.name}: {e}")
        return csv_path


def process_predefined_datasets():
    """Handles selection and processing of predefined datasets."""
    while True:
        print_datasets_menu()
        choice = input("Enter your choice (0-6): ").strip()
        
        if choice == "0":
            print("Cancelled.")
            return
        
        elif choice == "1":
            print("\n" + "-"*70)
            print("PROCESSING KAGGLE DATASETS")
            print("-"*70 + "\n")
            for dataset in DATASETS:
                load_and_save_dataset(dataset["kaggle_handle"], dataset["files"])
        
        elif choice == "2":
            print("\n" + "-"*70)
            print("PROCESSING SPAMASSASSIN CORPUS")
            print("-"*70 + "\n")
            download_and_process_spamassasin()
        
        elif choice == "3":
            print("\n" + "-"*70)
            print("PROCESSING NIGERIAN FRAUD V2 CORPUS")
            print("-"*70 + "\n")
            download_and_process_nigerian_fraud()
        
        elif choice == "4":
            print("\n" + "-"*70)
            print("PROCESSING PHISHING MONKEY CORPUS")
            print("-"*70 + "\n")
            download_and_process_phishing_monkey()
        
        elif choice == "5":
            print("\n" + "-"*70)
            print("PROCESSING PHISHING POT CORPUS")
            print("-"*70 + "\n")
            download_and_process_phishing_pot()
        
        elif choice == "6":
            print("\n" + "-"*70)
            print("PROCESSING ALL DATASETS")
            print("-"*70 + "\n")
            
            print("1. Processing Kaggle datasets...")
            for dataset in DATASETS:
                load_and_save_dataset(dataset["kaggle_handle"], dataset["files"])
            
            print("\n2. Processing SpamAssassin corpus...")
            download_and_process_spamassasin()
            
            print("\n3. Processing Nigerian Fraud v2 corpus...")
            download_and_process_nigerian_fraud()
            
            print("\n4. Processing Phishing Monkey corpus...")
            download_and_process_phishing_monkey()
            
            print("\n5. Processing Phishing Pot corpus...")
            download_and_process_phishing_pot()
        
        else:
            print("\nERROR: Invalid choice. Please enter a number between 0 and 6.")
            input("Press Enter to continue...")
            continue
        
        # Preprocess all downloaded CSVs
        print("\n" + "="*70)
        print("APPLYING PREPROCESSING TO DOWNLOADED DATASETS")
        print("="*70)
        
        csv_files = list(DATA_DIR.glob("*.csv"))
        
        # Filter out already preprocessed files
        csv_files = [f for f in csv_files if not f.name.endswith("_preprocessed.csv")]
        
        for csv_file in csv_files:
            apply_preprocessing_to_csv(csv_file)
        
        print("\n✅ All datasets downloaded and preprocessed!")
        print(f"   Files saved in: {DATA_DIR}")
        
        # Ask if user wants to score the datasets
        score_choice = input("\nScore the datasets now? (y/n): ").strip().lower()
        if score_choice == 'y':
            apply_scoring_to_datasets()
            confirm_select_top_scored_rows()
            confirm_select_bottom_scored_rows()

        # After scoring, offer topic modeling (LDA / BERTopic)
        topic_choice = input("\nRun topic modeling now? (y/n): ").strip().lower()
        if topic_choice == 'y':
            # Pass the CSV files we just processed
            csv_files = list(DATA_DIR.glob("*.csv"))
            apply_topic_modeling_to_datasets(csv_files=csv_files)

        # After topic modeling, offer keyword extraction / synonymization
        kw_choice = input("\nRun keyword extraction / synonyms now? (y/n): ").strip().lower()
        if kw_choice == 'y':
            csv_files = list(DATA_DIR.glob("*.csv"))
            apply_keywords_menu(csv_files=csv_files)

        input("\nPress Enter to return to menu...")
        break


def process_local_emails_option():
    """Handles processing of local email file."""
    print("\n" + "-"*70)
    print("PROCESS LOCAL EMAIL FILE")
    print("-"*70)
    
    file_path = input("\nEnter the path to your email file (CSV or mbox format): ").strip()
    
    if not file_path:
        print("ERROR: No file path provided.")
        return
    
    file_path = Path(file_path)
    
    if not file_path.exists():
        print(f"ERROR: File '{file_path}' not found.")
        return
    
    try:
        if file_path.suffix.lower() == '.csv':
            # It's already a CSV, just preprocess it
            print(f"\n📂 Processing CSV file: {file_path}")
            apply_preprocessing_to_csv(file_path)
        
        elif file_path.suffix.lower() in ['.mbox', '.eml', '.txt']:
            # It's an mbox or similar format, need to parse it
            print(f"\n📂 Processing email file: {file_path}")
            
            from load_data import process_local_emails
            
            output_name = file_path.stem
            print(f"Processing {file_path}...")
            process_local_emails(str(file_path), output_name)
            
            # Now preprocess the generated CSV
            csv_file = DATA_DIR / f"{output_name}.csv"
            if csv_file.exists():
                apply_preprocessing_to_csv(csv_file)
        
        else:
            print(f"ERROR: Unsupported file format '{file_path.suffix}'")
            print("Supported formats: .csv, .mbox, .eml, .txt")
            return
        
        print(f"\n✅ File processed and preprocessed!")
        print(f"   Files saved in: {DATA_DIR}")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
    
    input("\nPress Enter to continue...")




def preprocess_csv_file():
    """Handles CSV file preprocessing (MIME extraction, cleaning, URL extraction)."""
    print("\n" + "-"*70)
    print("PREPROCESS CSV FILE")
    print("-"*70)
    
    csv_path = input("\nEnter the path to your CSV file: ").strip()
    
    if not csv_path:
        print("ERROR: No file path provided.")
        return
    
    csv_path = Path(csv_path)
    
    if not csv_path.exists():
        print(f"ERROR: File '{csv_path}' not found.")
        return
    
    try:
        output_path = apply_preprocessing_to_csv(csv_path)
        print(f"\n✅ Preprocessing complete!")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
    
    input("\nPress Enter to continue...")
def apply_topic_modeling_to_datasets(csv_files=None):
    """Interactive selector to run LDA, BERTopic or both on datasets.

    Options:
      0 - LDA
      1 - BERTopic
      2 - Both
    """
    # Ensure imported functions are available
    try:
        from topic_modeling import apply_bertopic_modeling, apply_lda_modeling
    except Exception:
        # already imported at top-level; ignore
        pass

    # Default CSV files if not provided
    if csv_files is None:
        csv_files = list(DATA_DIR.glob("*.csv"))

    print("\n" + "="*60)
    print("RUN TOPIC MODELING")
    print("="*60)
    print("Choose method to extract topics:")
    print("  0. LDA (fast, bag-of-words)")
    print("  1. BERTopic (embeddings + LLM)")
    print("  2. Both (run LDA then BERTopic)")
    print("  9. Cancel")

    choice = input("Enter your choice (0/1/2/9): ").strip()
    if choice == '9' or choice == '':
        print("Cancelled topic modeling.")
        return

    if choice == '0':
        print("Running LDA topic modeling...")
        apply_lda_modeling(csv_files=csv_files, label_filter=0)
        apply_lda_modeling(csv_files=csv_files, label_filter=1)
    elif choice == '1':
        print("Running BERTopic modeling...")
        apply_bertopic_modeling(csv_files=csv_files, label_filter=0)
        apply_bertopic_modeling(csv_files=csv_files, label_filter=1)
    elif choice == '2':
        print("Running LDA followed by BERTopic...")
        apply_lda_modeling(csv_files=csv_files, label_filter=0)
        apply_lda_modeling(csv_files=csv_files, label_filter=1)
        apply_bertopic_modeling(csv_files=csv_files, label_filter=0)
        apply_bertopic_modeling(csv_files=csv_files, label_filter=1)
    else:
        print("Invalid choice. Aborting.")


def apply_keywords_menu(csv_files=None):
    """
    Interactive selector to run keyword extraction, synonymization or both on datasets.
    """

    if csv_files is None:
        csv_files = list(DATA_DIR.glob("*.csv"))

    print("\n" + "="*60)
    print("Running keywords then synonyms...")
    apply_keywords_and_synonyms_extraction_to_datasets(csv_files=csv_files)


def prompt_select_top_scored_rows():
    """Filter scored data to the top rows."""
    while True:
        total_rows_str = input("Enter total rows to keep (positive integer): ").strip()
        if not total_rows_str:
            print("Cancelled.")
            return
        try:
            total_rows = int(total_rows_str)
            if total_rows <= 0:
                raise ValueError
        except ValueError:
            print("Invalid number. Please enter a positive integer.")
            continue

        select_top_scored_rows(total_rows)
        break

def prompt_select_bottom_scored_rows():
    """Filter scored data to the bottom rows."""
    while True:
        total_rows_str = input("Enter total rows to keep (positive integer): ").strip()
        if not total_rows_str:
            print("Cancelled.")
            return
        try:
            total_rows = int(total_rows_str)
            if total_rows <= 0:
                raise ValueError
        except ValueError:
            print("Invalid number. Please enter a positive integer.")
            continue

        select_bottom_scored_rows(total_rows)
        break





def confirm_select_top_scored_rows():
    """Ask whether to run select_top_scored_rows after scoring."""
    choice = input("\nSelect top scored rows now? (y/n): ").strip().lower()
    if choice == 'y':
        prompt_select_top_scored_rows()

def confirm_select_bottom_scored_rows():
    """Ask whether to run select_bottom_scored_rows after scoring."""
    choice = input("\nSelect bottom scored rows now? (y/n): ").strip().lower()
    if choice == 'y':
        prompt_select_bottom_scored_rows()


def generate_phishing_emails_interactive():
    """Interactive handler for phishing email generation."""
    print("\n" + "-"*70)
    print("GENERATE PHISHING EMAILS")
    print("-"*70)
    
    print("\nAvailable models:")
    model_list = list(MODEL_CONFIGS.keys())
    for i, model_name in enumerate(model_list, 1):
        config = MODEL_CONFIGS[model_name]
        print(f"  {i}. {model_name}")
    print(f"  {len(model_list) + 1}. All models (sequential)")
    
    model_choice = input("\nSelect model (1-{}): ".format(len(model_list) + 1)).strip()
    
    try:
        model_idx = int(model_choice) - 1
        if model_idx == len(model_list):
            # All models selected
            from generation import DATA_PATH as GEN_DATA_PATH
            data_override = input(f"\nData file (default: {GEN_DATA_PATH}): ").strip()
            data_path = data_override if data_override else GEN_DATA_PATH
            
            device_override = input(f"Device (default: cuda): ").strip()
            default_device = device_override if device_override else None
            
            print(f"\n{'='*60}")
            print("GENERATING WITH ALL MODELS (SEQUENTIAL)")
            print(f"{'='*60}\n")
            
            for model_name_key in model_list:
                config = MODEL_CONFIGS[model_name_key]
                model_name = config['model_name']
                device = default_device if default_device else config['device']
                output_file = config['output_file']
                use_quantization = config['use_quantization']
                batch_size = config['batch_size']
                
                print(f"\n" + "="*60)
                print(f"Running: {model_name_key}")
                print(f"{'='*60}")
                print(f"  Model name: {model_name}")
                print(f"  Device: {device}")
                print(f"  Output file: {output_file}")
                print(f"  Quantization: {use_quantization}")
                print(f"  Batch size: {batch_size}")
                print(f"  Data path: {data_path}\n")
                
                generate_phishing_emails(model_name_key, model_name, device, output_file, use_quantization, batch_size, data_path)
            
            print(f"\n{'='*60}")
            print("ALL MODELS COMPLETED")
            print(f"{'='*60}")
        else:
            model_name_key = model_list[model_idx]
            config = MODEL_CONFIGS[model_name_key]
            model_name = config['model_name']
            device = config['device']
            output_file = config['output_file']
            use_quantization = config['use_quantization']
            batch_size = config['batch_size']
            
            # Ask for overrides
            device_override = input(f"\nDevice (default: {device}): ").strip()
            if device_override:
                device = device_override
            
            output_override = input(f"Output file (default: {output_file}): ").strip()
            if output_override:
                output_file = output_override
            
            batch_size_override = input(f"Batch size (default: {batch_size}): ").strip()
            if batch_size_override:
                try:
                    batch_size = int(batch_size_override)
                except ValueError:
                    print(f"Warning: Invalid batch size '{batch_size_override}', using default {batch_size}")
            
            from generation import DATA_PATH as GEN_DATA_PATH
            data_override = input(f"Data file (default: {GEN_DATA_PATH}): ").strip()
            data_path = data_override if data_override else GEN_DATA_PATH
            
            print(f"\n{'='*60}")
            print(f"CONFIGURATION:")
            print(f"  Model: {model_name_key}")
            print(f"  Model name: {model_name}")
            print(f"  Device: {device}")
            print(f"  Output file: {output_file}")
            print(f"  Quantization: {use_quantization}")
            print(f"  Batch size: {batch_size}")
            print(f"  Data path: {data_path}")
            print(f"{'='*60}\n")
            
            generate_phishing_emails(model_name_key, model_name, device, output_file, use_quantization, batch_size, data_path)
    except (ValueError, IndexError):
        print("ERROR: Invalid model selection.")
        input("Press Enter to continue...")
        return
    
    input("\nPress Enter to return to menu...")


def run_detection_pipeline(
    models_key,
    device,
    quant_mode,
    input_dir,
    batch_size=4,
    output_dir=None,
):
    """Run detection pipeline on all CSV files in input directory."""
    
    # Resolve model selection
    if models_key == "all":
        selected_models = list(DETECTOR_MODELS.keys())
    else:
        selected_models = [models_key]
    
    models_to_use = [DETECTOR_MODELS[key] for key in selected_models]
    
    print(f"\n{'='*70}")
    print("PHISHING EMAIL DETECTION CONFIGURATION")
    print(f"{'='*70}")
    print(f"  Available models:")
    for key, full_name in DETECTOR_MODELS.items():
        print(f"    - {key}: {full_name}")
    print(f"\n  Selected models: {', '.join(selected_models)}")
    print(f"  Device: {device}")
    print(f"  Quantization mode: {quant_mode}")
    print(f"  Input directory: {input_dir}")
    print(f"  Batch Size: {batch_size}")
    if output_dir:
        print(f"  Output directory: {output_dir}")
    print(f"{'='*70}\n")

    run_detection(
        models_to_use,
        input_dir=input_dir,
        quant_mode=quant_mode,
        device=device,
        batch_size=batch_size,
        output_dir=output_dir
    )


def detect_phishing_emails_interactive():
    """Interactive handler for phishing email detection."""
    print("\n" + "-"*70)
    print("DETECT PHISHING EMAILS")
    print("-"*70)

    print("\nAvailable models:")
    model_list = list(DETECTOR_MODELS.keys())
    for i, key in enumerate(model_list, 1):
        print(f"  {i}. {key}: {DETECTOR_MODELS[key]}")
    print(f"  {len(model_list) + 1}. All models")

    model_choice = input("\nSelect model (1-{}): ".format(len(model_list) + 1)).strip()

    try:
        model_idx = int(model_choice) - 1
        if model_idx == len(model_list):
            models_key = "all"
        elif 0 <= model_idx < len(model_list):
            models_key = model_list[model_idx]
        else:
            raise ValueError("Invalid selection")
    except (ValueError, IndexError):
        print("ERROR: Invalid model selection.")
        input("Press Enter to continue...")
        return

    device = input("\nDevice (default: auto): ").strip() or "auto"
    quant_mode = input("Quant mode (none/8bit/4bit, default: 4bit): ").strip() or "4bit"
    
    if quant_mode not in ["none", "8bit", "4bit"]:
        print(f"ERROR: Invalid quant mode '{quant_mode}'")
        input("Press Enter to continue...")
        return
    
    input_dir = input("Input directory (default: phishing_data_generated): ").strip() or "phishing_data_generated"
    output_dir = input("Output directory (default: overwrite input files): ").strip() or None

    batch_size = input("Batch size (default: 4): ").strip() or "4"
    run_detection_pipeline(
        models_key=models_key,
        device=device,
        quant_mode=quant_mode,
        input_dir=input_dir,
        batch_size=int(batch_size),
        output_dir=output_dir,
    )
    input("\nPress Enter to return to menu...")


def main():
    """Main menu loop (interactive) or CLI mode."""
    parser = argparse.ArgumentParser(
        description="Phishing email dataset manager"
    )
    parser.add_argument(
        "--mode",
        choices=["download", "local", "score", "topic", "keywords", "generate", "detect", "menu"],
        default="menu",
        help="Execution mode",
    )
    parser.add_argument(
        "--datasets",
        choices=["kaggle", "spamassassin", "nigerian", "phishing_monkey", "phishing_pot", "all"],
        help="Which predefined datasets to download/process",
    )
    parser.add_argument(
        "--file",
        help="Path to local email file (CSV, mbox, eml, txt)",
    )
    parser.add_argument(
        "--topic",
        choices=["lda", "bertopic", "both"],
        help="Topic modeling method (when --mode=topic)",
    )
    parser.add_argument(
        "--keywords",
        choices=["keywords", "synonyms", "both"],
        help="Keyword/synonym action (when --mode=keywords)",
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Model to use for generation (when --mode=generate). Use 'all' to run all models sequentially.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for generation (default from model config)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path for generated emails",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to input data file for generation",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for generation (default from model config)",
    )
    parser.add_argument(
        "--models",
        type=str,
        choices=list(DETECTOR_MODELS.keys()) + ["all"],
        default="all",
        help="Model(s) to use for detection: mistral, llama, gemma, gpt, or all (default: all)",
    )
    parser.add_argument(
        "--quant-mode",
        type=str,
        default="4bit",
        choices=["none", "8bit", "4bit"],
        help="Quantization mode for detection",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="phishing_data_generated",
        help="Directory containing input CSV files for detection",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save detection results (default: overwrite input files)",
    )
    args = parser.parse_args()

    print(f"\nData directory: {DATA_DIR.resolve()}")

    # CLI modes
    if args.mode != "menu":
        if args.mode == "download":
            if not args.datasets:
                print("ERROR: --datasets is required for --mode=download")
                sys.exit(2)
            if args.datasets == "kaggle":
                for dataset in DATASETS:
                    load_and_save_dataset(dataset["kaggle_handle"], dataset["files"])
            elif args.datasets == "spamassassin":
                download_and_process_spamassasin()
            elif args.datasets == "nigerian":
                download_and_process_nigerian_fraud()
            elif args.datasets == "phishing_monkey":
                download_and_process_phishing_monkey()
            elif args.datasets == "phishing_pot":
                download_and_process_phishing_pot()
            elif args.datasets == "all":
                for dataset in DATASETS:
                    load_and_save_dataset(dataset["kaggle_handle"], dataset["files"])
                download_and_process_spamassasin()
                download_and_process_nigerian_fraud()
                download_and_process_phishing_monkey()
                download_and_process_phishing_pot()

            # Preprocess all downloaded CSVs
            csv_files = list(DATA_DIR.glob("*.csv"))
            csv_files = [f for f in csv_files if not f.name.endswith("_preprocessed.csv")]
            for csv_file in csv_files:
                apply_preprocessing_to_csv(csv_file)
            return

        if args.mode == "local":
            if not args.file:
                print("ERROR: --file is required for --mode=local")
                sys.exit(2)
            # Reuse interactive handler by setting stdin-less behavior
            file_path = Path(args.file)
            if not file_path.exists():
                print(f"ERROR: File '{file_path}' not found.")
                sys.exit(2)
            if file_path.suffix.lower() == '.csv':
                apply_preprocessing_to_csv(file_path)
            elif file_path.suffix.lower() in ['.mbox', '.eml', '.txt']:
                from load_data import process_local_emails
                output_name = file_path.stem
                process_local_emails(str(file_path), output_name)
                csv_file = DATA_DIR / f"{output_name}.csv"
                if csv_file.exists():
                    apply_preprocessing_to_csv(csv_file)
            else:
                print(f"ERROR: Unsupported file format '{file_path.suffix}'")
                sys.exit(2)
            return

        if args.mode == "score":
            apply_scoring_to_datasets()
            #prompt_select_top_scored_rows()
            select_top_scored_rows(400)
            select_bottom_scored_rows(400)
            #prompt_select_bottom_scored_rows()
            return

        if args.mode == "topic":
            if args.topic == "lda":
                apply_lda_modeling(csv_files=list(DATA_DIR.glob("*.csv")))
            elif args.topic == "bertopic":
                apply_bertopic_modeling(csv_files=list(DATA_DIR.glob("*.csv")))
            elif args.topic == "both":
                apply_lda_modeling(csv_files=list(DATA_DIR.glob("*.csv")))
                apply_bertopic_modeling(csv_files=list(DATA_DIR.glob("*.csv")))
            else:
                print("ERROR: --topic is required for --mode=topic")
                sys.exit(2)
            return

        if args.mode == "keywords":
            apply_keywords_and_synonyms_extraction_to_datasets(csv_files=list(DATA_DIR.glob("*.csv")))
            return

        if args.mode == "generate":
            if not args.model:
                print("ERROR: --model is required for --mode=generate")
                sys.exit(2)
            
            from generation import DATA_PATH as GEN_DATA_PATH
            data_path = args.data if args.data else GEN_DATA_PATH
            
            if args.model == "all":
                # Run all models sequentially
                print(f"\n{'='*60}")
                print("GENERATING WITH ALL MODELS (SEQUENTIAL)")
                print(f"{'='*60}\n")
                
                for model_name_key in MODEL_CONFIGS.keys():
                    config = MODEL_CONFIGS[model_name_key]
                    model_name = config['model_name']
                    device = args.device if args.device else config['device']
                    output_file = args.output if args.output else config['output_file']
                    use_quantization = config['use_quantization']
                    batch_size = args.batch_size if args.batch_size else config['batch_size']
                    
                    print(f"\n" + "="*60)
                    print(f"Running: {model_name_key}")
                    print(f"{'='*60}")
                    print(f"  Model name: {model_name}")
                    print(f"  Device: {device}")
                    print(f"  Output file: {output_file}")
                    print(f"  Quantization: {use_quantization}")
                    print(f"  Batch size: {batch_size}")
                    print(f"  Data path: {data_path}\n")
                    
                    generate_phishing_emails(model_name_key, model_name, device, output_file, use_quantization, batch_size, data_path)
                
                print(f"\n{'='*60}")
                print("ALL MODELS COMPLETED")
                print(f"{'='*60}")
            elif args.model in MODEL_CONFIGS:
                config = MODEL_CONFIGS[args.model]
                model_name = config['model_name']
                device = args.device if args.device else config['device']
                output_file = args.output if args.output else config['output_file']
                use_quantization = config['use_quantization']
                batch_size = args.batch_size if args.batch_size else config['batch_size']
                
                print(f"\n{'='*60}")
                print(f"CONFIGURATION:")
                print(f"  Model: {args.model}")
                print(f"  Model name: {model_name}")
                print(f"  Device: {device}")
                print(f"  Output file: {output_file}")
                print(f"  Quantization: {use_quantization}")
                print(f"  Batch size: {batch_size}")
                print(f"  Data path: {data_path}")
                print(f"{'='*60}\n")
                
                generate_phishing_emails(args.model, model_name, device, output_file, use_quantization, batch_size, data_path)
            else:
                print(f"ERROR: Invalid model '{args.model}'. Available models: {', '.join(MODEL_CONFIGS.keys())} or 'all'")
                sys.exit(2)
            return

        if args.mode == "detect":
            run_detection_pipeline(
                models_key=args.models,
                device=args.device if args.device else "auto",
                quant_mode=args.quant_mode,
                input_dir=args.input_dir,
                batch_size=args.batch_size,
                output_dir=args.output_dir
                
            )
            return

    # Interactive menu
    while True:
        print_main_menu()
        choice = input("Enter your choice (0-7): ").strip()
        
        if choice == "0":
            print("\nGoodbye!")
            sys.exit(0)
        
        elif choice == "1":
            process_predefined_datasets()
        
        elif choice == "2":
            process_local_emails_option()
        
        elif choice == "3":
            apply_scoring_to_datasets()
            confirm_select_top_scored_rows()
            confirm_select_bottom_scored_rows()
            input("\nPress Enter to return to menu...")
        
        elif choice == "4":
            apply_topic_modeling_to_datasets()
            input("\nPress Enter to return to menu...")

        elif choice == "5":
            apply_keywords_menu()
            input("\nPress Enter to return to menu...")
        
        elif choice == "6":
            generate_phishing_emails_interactive()

        elif choice == "7":
            detect_phishing_emails_interactive()
        
        else:
            print("\nERROR: Invalid choice. Please enter 0, 1, 2, 3, 4, 5, 6, or 7.")
            input("\nPress Enter to continue...")


if __name__ == "__main__":
    main()



