import torch
from qwen_vl_utils import process_vision_info
from time import time
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

prompt = """
    Hãy mô tả chi tiết nội dung của bức ảnh với không quá 256 từ, tập trung vào các đối tượng, văn bản và bối cảnh chính.
"""

model = Qwen3VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3-VL-4B-Instruct",
    dtype=torch.bfloat16,
    device_map="cuda",
    trust_remote_code=True,
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Instruct")


def get_image_caption(image_path):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text",
                 "text": prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    # 4. Inference
    generated_ids = model.generate(**inputs, max_new_tokens=256)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    return output_text


start = time()
print(get_image_caption("data/dummy/images/page3_img0.png"))
end = time()
print(end - start)
