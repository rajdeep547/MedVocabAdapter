import pandas as pd
from transformers import AutoTokenizer

# Load your model
tokenizer = AutoTokenizer.from_pretrained("medical-domain-adapted-model")
base_tokenizer = AutoTokenizer.from_pretrained("roberta-base")

# Load your CSV
df = pd.read_csv("medical_data.csv")  # Your CSV file

# Process each text
for idx, row in df.iterrows():
    text = row['text']
    
    # Tokenize with both models
    base_tokens = base_tokenizer.tokenize(text)
    adapted_tokens = tokenizer.tokenize(text)
    
    print(f"Text: {text[:50]}...")
    print(f"  Base tokens: {len(base_tokens)}")
    print(f"  Adapted tokens: {len(adapted_tokens)}")
    reduction = ((len(base_tokens) - len(adapted_tokens)) / len(base_tokens) * 100)
    print(f"  Reduction: {reduction:.1f}%")
    print()