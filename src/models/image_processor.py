import torch
import torch.nn as nn
from qwen_vl_utils import process_vision_info
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class ImageProcessor(nn.Module):
    def __init__(
            self,
            model_name_or_path: str = "Qwen/Qwen3-VL-4B-Instruct",
    ):
        super(ImageProcessor, self).__init__()
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_name_or_path,
            dtype=torch.bfloat16,
            device_map=DEVICE,
            trust_remote_code=True,
        )

        self.processor = AutoProcessor.from_pretrained(model_name_or_path)

    def forward(
            self,
            image_path: str,
    ):
        user_prompt = """
            ##INSTRUCTION##
            Hãy đặt tiêu đề và mô tả chi tiết nội dung của bức ảnh với không quá 256 từ, tập trung vào các đối tượng, văn bản và bối cảnh chính.
            
            ##RESPONSE##
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image_path
                    },
                    {
                        "type": "text",
                        "text": user_prompt

                    },
                ],
            }
        ]

        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        generated_ids = self.model.generate(**inputs, max_new_tokens=512)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        return response
