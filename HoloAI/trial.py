from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Model and tokenizer checkpoint
checkpoint = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load tokenizer and model with optimizations
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
tokenizer.padding_side = "left"  # Useful for handling long input sequences
model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.float16).to(device)
model.eval()  # Put the model in evaluation mode for inference optimization

def generate_response(input_text, max_new_tokens=20):
    """
    Generates a response for the given input text using the preloaded model and tokenizer.
    """
    # Tokenize and encode the input text
    inputs = tokenizer(
        input_text,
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
    response = response[len(input_text):].strip()  # Remove the prompt text from the response

    return response

# Example usage
input_text = "what you doing?"
response = generate_response(input_text)
print(response)
