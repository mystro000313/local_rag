import re
from pathlib import Path

import pymupdf


def clean_text(text):
    # 1. Fix words broken across lines by hyphens 
    text = re.sub(r"-\n", "", text)
    
    # 2. Replace single newlines with spaces 
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    
    # 3. Collapse 3+ newlines into just 2 (p
    text = re.sub(r"\n{3,}", "\n\n", text)
    
    # 4. Remove excessive spaces
    text = re.sub(r"[ \t]{2,}", " ", text)

        # 5. Remove obvious PDF junk/tokenizer artifacts
    text = re.sub(r"<EOS>|<pad>|<unk>", "", text)
    
    return text.strip()

def load_text(path):
    """Return the full text content of a .pdf or .txt file."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        raw_text = ""
        with pymupdf.open(path) as doc:
            for page in doc:
                raw_text += page.get_text("text") + "\n"
        return clean_text(raw_text)

    if suffix == ".txt":
        return clean_text(path.read_text(encoding="utf-8"))

    raise ValueError(f"Unsupported file type: {suffix}")