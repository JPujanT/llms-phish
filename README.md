# Teaching LLMs to Phish LLMs

This repository contains scripts to build a phishing email pipeline: data loading, preprocessing, scoring, topic modeling, keyword/synonym extraction, email generation, and phishing detection.

## Tracked Files

- `.gitignore`  
  Git ignore rules for local artifacts and non-versioned files.

- `.requirements.txt`  
  List of Python package dependencies and their specific versions required for the project.
  
- `main.py`  
  Main CLI entry point that orchestrates the full workflow (data download, preprocessing, scoring, topic modeling, keyword extraction, generation, and detection).

- `load_data.py`  
  Downloads and parses multiple phishing/ham datasets (Kaggle + public corpora), then saves standardized CSV files.

- `preprocessing_data.py`  
  Core preprocessing utilities for email body extraction, MIME decoding, cleaning, URL extraction, deduplication, translation, and outlier filtering.

- `preprocessing.py`  
  Small helper module to clean and filter keyword strings used during generation.

- `scoring.py`  
  Quality scoring pipeline for emails using perplexity, grammar/readability/coherence signals, and dataset-level calibration.

- `topic_modeling.py`  
  Topic modeling pipeline (LDA + BERTopic) for processed emails, including text normalization and metadata export.

- `keywords_and_synonyms_extraction.py`  
  Extracts relevant keywords and synonym enrichments from email text using KeyBERT + LLM-based fallback.

- `generation.py`  
  Generates phishing emails with multiple open and abliterated LLMs from structured topic/keyword context.

- `detection.py`  
  Runs phishing detection with LLM detectors in batched mode and writes model predictions.

- `phishing_analysis.ipynb`  
  Analysis notebook for evaluating generated vs original emails, detector behavior, and false-negative patterns.

- `phishing_data.csv`  
  CSV dataset file used as an input/reference data source in the project.

## Notes
- Some scripts are designed for GPU execution and large language model inference.
