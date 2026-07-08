"""
Test the medical model on available sample data
"""

from transformers import AutoTokenizer

print("="*60)
print("TESTING MEDICAL MODEL ON AVAILABLE DATA")
print("="*60)

# Load models
print("\nLoading models...")
tokenizer = AutoTokenizer.from_pretrained("medical-domain-adapted-model")
base_tokenizer = AutoTokenizer.from_pretrained("roberta-base")
print("✅ Models loaded!")

# Sample sentences from your training data (from the earlier output)
sample_sentences = [
    "A Festschrift Honoring the 90th Birthday on May 9, 1997, of Jonathan Evans Rhoads, M.D.",
    "Editor Emeritus of Cancer Cancer special section Proinflammatory Cytokines, Nutritional Support, and the Cachexia Syndrome Interactions and Therapeuti",
    "Protein calorie malnutrition remains endemic in hospitalized patients",
    "tients with both acute and chronic inflammation secondary to either cancer, Edward M.",
    "The patient was diagnosed with myocardial infarction",
    "The doctor performed an echocardiogram",
    "The patient has hypertension and arrhythmia",
    "The medication was prescribed for chronic kidney disease",
    "The patient was treated for protein calorie malnutrition",
    "The doctor recommended an electrocardiogram",
    "Moldawer, Ph.D.",
    "Lyle L.",
    "The patient was diagnosed with cardiovascular disease",
    "The treatment for inflammation was prescribed",
    "The patient had tachycardia and required medication"
]

print("\n" + "="*60)
print("TOKENIZATION TEST ON SAMPLE SENTENCES")
print("="*60)

print(f"\n{'Sample Text':<50} {'Base':<8} {'Medical':<8} {'Reduction':<10}")
print("-"*80)

total_base = 0
total_medical = 0
results = []

for sentence in sample_sentences:
    base_tokens = base_tokenizer.tokenize(sentence)
    medical_tokens = tokenizer.tokenize(sentence)
    
    base_count = len(base_tokens)
    medical_count = len(medical_tokens)
    
    total_base += base_count
    total_medical += medical_count
    
    reduction = ((base_count - medical_count) / base_count * 100) if base_count > 0 else 0
    
    short_sentence = sentence[:45] + "..." if len(sentence) > 45 else sentence
    print(f"{short_sentence:<50} {base_count:<8} {medical_count:<8} {reduction:>5.0f}%")
    
    results.append({
        'sentence': sentence,
        'base_count': base_count,
        'medical_count': medical_count,
        'reduction': reduction
    })

overall_reduction = ((total_base - total_medical) / total_base * 100)
print("-"*80)
print(f"{'TOTAL':<50} {total_base:<8} {total_medical:<8} {overall_reduction:>5.0f}%")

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
    "cardiovascular",
    "inflammation",
    "cachexia"
]

print(f"\n{'Medical Term':<30} {'Base Tokens':<20} {'Medical Tokens':<20} {'Status':<10}")
print("-"*85)

for term in medical_terms:
    base_tokens = base_tokenizer.tokenize(term)
    medical_tokens = tokenizer.tokenize(term)
    
    base_count = len(base_tokens)
    medical_count = len(medical_tokens)
    
    base_str = str(base_tokens)[:20]
    medical_str = str(medical_tokens)[:20]
    
    if medical_count < base_count:
        status = "✅ Improved"
    elif medical_count == base_count:
        status = "➡️ Same"
    else:
        status = "⚠️ Worse"
    
    print(f"{term:<30} {base_str:<20} {medical_str:<20} {status:<10}")

print("\n" + "="*60)
print("DETAILED TOKENIZATION COMPARISON")
print("="*60)

key_terms = ["hypertension", "myocardial infarction", "echocardiogram", "protein calorie malnutrition"]

for term in key_terms:
    print(f"\n📌 '{term}':")
    base_tokens = base_tokenizer.tokenize(term)
    medical_tokens = tokenizer.tokenize(term)
    
    print(f"  Base:    {base_tokens} ({len(base_tokens)} tokens)")
    print(f"  Medical: {medical_tokens} ({len(medical_tokens)} tokens)")
    
    if len(medical_tokens) < len(base_tokens):
        print(f"  ✅ Improvement: {len(base_tokens) - len(medical_tokens)} fewer tokens")
    elif len(medical_tokens) == len(base_tokens):
        print(f"  ➡️ Same token count")
    else:
        print(f"  ⚠️ More tokens than base model")

print("\n" + "="*60)
print("SENTENCE-LEVEL TOKENIZATION EXAMPLES")
print("="*60)

example_sentences = [
    "The patient has hypertension.",
    "The patient was diagnosed with myocardial infarction.",
    "The doctor performed an echocardiogram.",
    "The patient has protein calorie malnutrition."
]

for sentence in example_sentences:
    print(f"\n📝 '{sentence}'")
    base_tokens = base_tokenizer.tokenize(sentence)
    medical_tokens = tokenizer.tokenize(sentence)
    
    print(f"  Base:    {base_tokens} ({len(base_tokens)} tokens)")
    print(f"  Medical: {medical_tokens} ({len(medical_tokens)} tokens)")
    
    reduction = ((len(base_tokens) - len(medical_tokens)) / len(base_tokens) * 100)
    print(f"  Reduction: {reduction:.0f}%")

print("\n" + "="*60)
print("✅ TESTING COMPLETE!")
print("="*60)

print(f"""
📊 SUMMARY:
-----------
• Total sentences tested: {len(sample_sentences)}
• Base model total tokens: {total_base}
• Medical model total tokens: {total_medical}
• Overall token reduction: {overall_reduction:.1f}%

🔬 Findings:
-----------
""")

if overall_reduction > 20:
    print("  ✅ Excellent! Your model significantly reduces token count.")
elif overall_reduction > 10:
    print("  ✅ Good! Your model shows meaningful token reduction.")
elif overall_reduction > 5:
    print("  ℹ️  Moderate reduction. Some medical terms are being recognized.")
else:
    print("  ℹ️  Limited reduction. More training data may be needed.")

# Show which terms improved
improved_terms = []
for term in medical_terms:
    base_count = len(base_tokenizer.tokenize(term))
    medical_count = len(tokenizer.tokenize(term))
    if medical_count < base_count:
        improved_terms.append(term)

if improved_terms:
    print(f"\n  ✅ Medical terms that improved:")
    for term in improved_terms:
        print(f"     - {term}")
else:
    print("\n  ℹ️  No single terms improved significantly.")

print("\n" + "="*60)