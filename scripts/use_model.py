from transformers import AutoTokenizer, AutoModelForMaskedLM

# Load your model
model_path = "medical-domain-adapted-model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForMaskedLM.from_pretrained(model_path)

# Test on medical text
text = "The patient was diagnosed with hypertension and prescribed medication."
tokens = tokenizer.tokenize(text)
print(f"Text: {text}")
print(f"Tokens: {tokens}")
print(f"Token count: {len(tokens)}")