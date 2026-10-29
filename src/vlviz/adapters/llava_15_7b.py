import requests
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration
import torch

if __name__ == '__main__':
    mid = "llava-hf/llava-1.5-7b-hf"
    processor = AutoProcessor.from_pretrained(mid)
    model = LlavaForConditionalGeneration.from_pretrained(
        mid, dtype=torch.bfloat16, device_map="cuda"
    ).eval() 
    
    image_file = "http://images.cocodataset.org/val2017/000000039769.jpg"
    img = Image.open(requests.get(image_file, stream=True).raw)
    inputs = processor(images=img, text="USER: <image>\nDescribe the image. ASSISTANT:",
                       return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
        gen = model.generate(**inputs, max_new_tokens=30, do_sample=False)
    
    print(len(out.hidden_states), out.hidden_states[0].shape)   # expect 33, [1, seq, 4096]
    print("first predicted token:", processor.tokenizer.decode(out.logits[0, -1].argmax()))
    print(processor.decode(gen[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
    
    
    img_pos = (inputs["input_ids"][0] == model.config.image_token_index).nonzero().squeeze()
    print(img_pos.numel(), img_pos.min().item(), img_pos.max().item())   # expect 576 contiguous positions
    
