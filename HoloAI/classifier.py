from transformers import pipeline
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Classification
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=0)

candidate_labels = [
    "image recognition", 
    "text analysis", 
    "code generation", 
    "natural language processing", 
    "speech recognition", 
    "sentiment analysis", 
    "data visualization", 
    "machine learning", 
    "web development", 
    "game development",
    "financial analysis",
    "social media analysis",
    "healthcare analytics"
]

# NLP and sentiment analysis
checkpoint = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
# Load tokenizer and model with optimizations
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
tokenizer.padding_side = "left"  # Useful for handling long input sequences
model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.float16).to(device)
model.eval()  # Put the model in evaluation mode for inference optimization

# Functions
def generate_response(user_prompt, max_new_tokens=150):
    """
    Generates a response for the given input text using the preloaded model and tokenizer.
    """
    # Tokenize and encode the input text
    inputs = tokenizer(
        user_prompt,
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(device)

    # Generate response
    outputs = model.generate(
        inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=max_new_tokens,
        temperature=0.2,
        top_p=0.9,
        do_sample=True
    )

    # Decode and clean up the output
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = response[len(user_prompt):].strip()  # Remove the prompt text from the response

    return response


# Main interactive loop
while True:
    user_prompt = input("Please enter a prompt for classification: ")

    if not user_prompt.strip():  # Exit if the input is empty
        print("Exiting program. Goodbye!")
        break

    result = classifier(user_prompt, candidate_labels=candidate_labels)

    top_label = result["labels"][0]
    print(f"Classification Result: {top_label}")

    if top_label == "image recognition":
        print("Load image recognition model")
    elif top_label == "text analysis":
        print("Load text analysis model")
    elif top_label == "code generation":
        print("Load code generation model")
    elif top_label in ["natural language processing", "speech recognition", "sentiment analysis"]:
        response = generate_response(user_prompt)
        print(response)
    elif top_label == "data visualization":
        print("Load data visualization model")
    elif top_label == "machine learning":
        print("Load machine learning model")
    elif top_label == "web development":
        print("Load web development model")
    elif top_label == "game development":
        print("Load game development model")
    elif top_label == "financial analysis":
        print("Load financial analysis model")
    elif top_label == "social media analysis":
        print("Load social media analysis model")
    elif top_label == "healthcare analytics":
        print("Load healthcare analytics model")
    else:
        print("No suitable model found for the classification.")
