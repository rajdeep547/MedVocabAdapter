"""
Fill-Mask Prediction with Medical Model
Run this in VS Code terminal
"""

from transformers import pipeline

print("="*60)
print("FILL-MASK PREDICTION WITH MEDICAL MODEL")
print("="*60)

# Load with pipeline
print("\nLoading model...")
fill_mask = pipeline(
    "fill-mask", 
    model="medical-domain-adapted-model",
    tokenizer="medical-domain-adapted-model"
)

print("✅ Model loaded!")

# Test 1: Basic medical prediction
print("\n" + "="*60)
print("TEST 1: Basic Medical Prediction")
print("="*60)

result1 = fill_mask("The patient has <mask> infarction.")
print(f"\nText: The patient has <mask> infarction.")
print(f"Predictions:")
for pred in result1:
    print(f"  - {pred['token_str']} (score: {pred['score']:.4f})")

# Test 2: Another medical term
print("\n" + "="*60)
print("TEST 2: Another Medical Prediction")
print("="*60)

result2 = fill_mask("The doctor prescribed medication for <mask>.")
print(f"\nText: The doctor prescribed medication for <mask>.")
print(f"Predictions:")
for pred in result2[:3]:
    print(f"  - {pred['token_str']} (score: {pred['score']:.4f})")

# Test 3: Treatment prediction
print("\n" + "="*60)
print("TEST 3: Treatment Prediction")
print("="*60)

result3 = fill_mask("The patient was treated with <mask> for hypertension.")
print(f"\nText: The patient was treated with <mask> for hypertension.")
print(f"Predictions:")
for pred in result3[:3]:
    print(f"  - {pred['token_str']} (score: {pred['score']:.4f})")

print("\n" + "="*60)
print("✅ TEST COMPLETE!")
print("="*60)