
import re
import pandas as pd

BANNED_KWS = {"monkey", "jose", "josemonkeyorg"}

def clean_and_filter_keywords(s: str, banned=BANNED_KWS) -> str:
    if pd.isna(s):
        return s
    phrases = re.split(r"[;,]", str(s))
    kept_phrases = []
    for phrase in phrases:
        phrase_stripped = phrase.strip()
        if not phrase_stripped:
            continue
        tokens = phrase_stripped.split()
        banned_hit = False
        cleaned_tokens = []
        for tok in tokens:
            tok_clean = re.sub(r"^utfq", "", tok, flags=re.IGNORECASE)
            tok_clean = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", tok_clean)
            if not tok_clean:
                continue
            if tok_clean.lower() in banned:
                banned_hit = True
                break
            cleaned_tokens.append(tok_clean)
        if cleaned_tokens and not banned_hit:
            kept_phrases.append(" ".join(cleaned_tokens))
    return ", ".join(kept_phrases)