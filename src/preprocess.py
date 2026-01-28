import re

def clean_text(text: str) -> str:
    """
    Cleans input text by:
    - Lowercasing
    - Removing special characters
    - Removing extra whitespaces
    """
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()
