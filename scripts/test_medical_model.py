"""
Test the medical domain adapted model with error handling
Run this in VS Code terminal
"""

from transformers import AutoTokenizer, AutoModelForMaskedLM
import os
import sys

MODEL_PATH = "medical-domain-adapted-model"

print("="*60)
print("TESTING MEDICAL DOMAIN ADAPTED MODEL")
print("="*60)

# Check if model exists
if not os.path.exists(MODEL_PATH):
    print(f"❌ Model folder not found: {MODEL_PATH}")
    print(f"\nCurrent directory: {os.getcwd()}")
    print("\nAvailable folders:")
    for item in os.listdir("."):
        if os.path.isdir(item):
            print(f"  📁 {item}/")
    sys.exit(1)

# Check files
print("\nChecking model files...")
required_files = ['config.json', 'model.safetensors', 'tokenizer.json']
missing = []

for file in required_files:
    file_path = os.path.join(MODEL_PATH, file)
    if os.path.exists(file_path):
        size = os.path.getsize(file_path) / (1024 * 1024)
        print(f"  ✅ {file} ({size:.2f} MB)")
    else:
        print(f"  ❌ {file} - MISSING!")
        missing.append(file)

if missing:
    print(f"\n❌ Missing files: {missing}")
    print("Please re-download the model from Kaggle.")
    sys.exit(1)

# Try to load the model
print("\nLoading model...")

try:
    # Load tokenizer first
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    print("✅ Tokenizer loaded")
    
    # Try to load model - first try with safetensors
    try:
        model = AutoModelForMaskedLM.from_pretrained(MODEL_PATH, use_safetensors=True)
        print("✅ Model loaded with safetensors")
    except Exception as e1:
        print(f"⚠️ Safetensors failed, trying with PyTorch...")
        print(f"   Error: {e1}")
        try:
            model = AutoModelForMaskedLM.from_pretrained(MODEL_PATH, use_safetensors=False)
            print("✅ Model loaded with PyTorch")
        except Exception as e2:
            print(f"❌ Both loading methods failed!")
            print(f"   Error: {e2}")
            print("\nPlease re-download the model from Kaggle.")
            sys.exit(1)
    
    print(f"✅ Model loaded successfully!")
    print(f"  Vocabulary size: {len(tokenizer)}")
    
    # Test tokenization
    test_terms = ["hypertension", "myocardial infarction", "echocardiogram"]
    print("\nTokenization test:")
    print("-"*40)
    for term in test_terms:
        tokens = tokenizer.tokenize(term)
        print(f"  {term:<25} → {len(tokens)} tokens: {tokens}")
    
    print("\n✅ Model is working correctly!")
    
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    print("\nPossible solutions:")
    print("1. Re-download the model from Kaggle")
    print("2. Make sure model.safetensors is complete (~490 MB)")
    print("3. Try extracting the ZIP file again")
    print("4. Check that all files are in the correct folder")