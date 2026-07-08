"""
Test the medical model on the training data sample
"""

import json
import os
from transformers import AutoTokenizer
import random

print("="*60)
print("TESTING MODEL ON TRAINING DATA")
print("="*60)

# Load your fine-tuned model
print("\nLoading model...")
tokenizer = AutoTokenizer.from_pretrained("medical-domain-adapted-model")
base_tokenizer = AutoTokenizer.from_pretrained("roberta-base")
print("✅ Models loaded!")

# Try multiple possible locations for the training data
possible_paths = [
    "medical-domain-corpus/Medical_Domain_Corpus.jsonl",
    "Medical_Domain_Corpus.jsonl",
    "../medical-domain-corpus/Medical_Domain_Corpus.jsonl",
    "/kaggle/input/datasets/aunanya875/medical-domain-corpus/Medical_Domain_Corpus.jsonl",
]

jsonl_path = None
for path in possible_paths:
    if os.path.exists(path):
        jsonl_path = path
        break

if jsonl_path is None:
    print("\n⚠️ Training data not found!")
    print("Please provide the path to your Medical_Domain_Corpus.jsonl file")
    print("\nLooking in:")
    for path in possible_paths:
        print(f"  - {path}")
    
    print("\nYou can also test on sample sentences instead.")
    exit()

print(f"\n📂 Loading sample from: {jsonl_path}")

# Load a sample of sentences from the training data
sample_sentences = []
try:
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        all_lines = f.readlines()
        # Take a random sample of 100 sentences
        sample_size = min(100, len(all_lines))
        sample_lines = random.sample(all_lines, sample_size)
        
        for line in sample_lines:
            try:
                data = json.loads(line.strip())
                if 'sentence' in data:
                    sample_sentences.append(data['sentence'])
                elif 'text' in data:
                    sample_sentences.append(data['text'])
            except:
                continue
except Exception as e:
    print(f"Error loading file: {e}")
    exit()

print(f"✅ Loaded {len(sample_sentences)} sample sentences from training data")

# Test tokenization on sample sentences
print("\n" + "="*60)
print("TOKENIZATION TEST ON TRAINING DATA")
print("="*60)

total_base = 0
total_medical = 0
results = []

for i, sentence in enumerate(sample_sentences[:20]):  # Test first 20 sentences
    base_tokens = base_tokenizer.tokenize(sentence)
    medical_tokens = tokenizer.tokenize(sentence)
    
    base_count = len(base_tokens)
    medical_count = len(medical_tokens)
    
    total_base += base_count
    total_medical += medical_count
    
    reduction = ((base_count - medical_count) / base_count * 100) if base_count > 0 else 0
    
    results.append({
        'sentence': sentence[:60] + '...' if len(sentence) > 60 else sentence,
        'base_tokens': base_count,
        'medical_tokens': medical_count,
        'reduction': reduction
    })

# Show results
print(f"\n{'Sample Text':<40} {'Base':<10} {'Medical':<10} {'Reduction':<10}")
print("-"*75)

for r in results[:10]:
    print(f"{r['sentence']:<40} {r['base_tokens']:<10} {r['medical_tokens']:<10} {r['reduction']:>5.0f}%")

if len(results) > 10:
    print(f"... and {len(results) - 10} more samples")

# Summary
overall_reduction = ((total_base - total_medical) / total_base * 100)
print("-"*75)
print(f"{'TOTAL':<40} {total_base:<10} {total_medical:<10} {overall_reduction:>5.0f}%")

print("\n" + "="*60)
print("MEDICAL TERM RECOGNITION TEST")
print("="*60)

medical_terms = [
    "hypertension",
    "myocardial infarction",
    "echocardiogram",
    "tachycardia",
    "arrhythmia",
    "protein calorie malnutrition",
    "chronic kidney disease",
    "cardiovascular"
]

print(f"\n{'Medical Term':<30} {'Base Tokens':<15} {'Medical Tokens':<15} {'Status':<10}")
print("-"*75)

for term in medical_terms:
    base_tokens = base_tokenizer.tokenize(term)
    medical_tokens = tokenizer.tokenize(term)
    
    base_count = len(base_tokens)
    medical_count = len(medical_tokens)
    
    # Check if recognized as a single token or fewer tokens
    if medical_count < base_count:
        status = "✅ Improved"
    elif medical_count == base_count:
        status = "➡️ Same"
    else:
        status = "⚠️ Worse"
    
    print(f"{term:<30} {str(base_tokens)[:15]:<15} {str(medical_tokens)[:15]:<15} {status:<10}")

print("\n" + "="*60)
print("✅ TEST COMPLETE!")
print(f"\n📊 Overall token reduction on training data: {overall_reduction:.1f}%")
print("="*60)

# Show detailed tokenization for key terms
print("\n" + "="*60)
print("DETAILED TOKENIZATION FOR KEY MEDICAL TERMS")
print("="*60)

for term in ["hypertension", "myocardial infarction", "echocardiogram"]:
    print(f"\n'{term}':")
    print(f"  Base:    {base_tokenizer.tokenize(term)} ({len(base_tokenizer.tokenize(term))} tokens)")
    print(f"  Medical: {tokenizer.tokenize(term)} ({len(tokenizer.tokenize(term))} tokens)")