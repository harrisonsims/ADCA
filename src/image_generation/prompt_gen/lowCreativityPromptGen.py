import torch  # type: ignore
from transformers import pipeline  # type: ignore

#Define the Tiny Llama pipeline for image caption generation
pipe = pipeline("text-generation", model="models/tinyllama", torch_dtype=torch.bfloat16, device_map="auto")
# We use the tokenizer's chat template to format each message - see https://huggingface.co/docs/transformers/main/en/chat_templating

#Define the text generation instructions
messages = [
    {
        "role": "system",
        "content": "You have the goal of concise creating scenery descriptions for image captions."
    },
    {
        "role": "system",
        "content": "You generate mountainous environment scenery descriptions varying season, time of day, and weather condition."
    },
    {
        "role": "user", 
        "content": "Generate 10 concise, less than 20 word, scenery descriptions of mountainous environments. Include the word 'mountains'."
     }
]

#Example using the pipeline and instructions to generate 100 potential image captions
for _i in range(10):
    prompt = pipe.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    outputs = pipe(prompt, max_new_tokens=500, do_sample=True, temperature=0.7, top_k=50, top_p=0.95)
    print(outputs[0]["generated_text"])
