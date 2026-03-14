import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer


class TableProcessor(nn.Module):
    def __init__(
            self,
            device: str = 'cpu',
            table_model_name_or_path: str = "Qwen/Qwen3-4B-Instruct-2507"
    ) -> None:
        super(TableProcessor, self).__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(table_model_name_or_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            table_model_name_or_path,
            device_map=device,
            torch_dtype=torch.bfloat16,
        )

    def forward(self, table_path: str) -> str:
        table = pd.read_csv(table_path)
        table = table.to_markdown(index=False)

        user_prompt = """
            ##INSTRUCTION##
            Hãy đặt tiêu đề và mô tả chi tiết nội dung của TABLE dưới đây với không quá 256 từ.

            ##TABLE##
            {table}
            
            ##RESPONSE##
        """

        messages = [
            {
                "role": "user",
                "content": user_prompt.format(table=table)
            }
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=512
        )
        output_ids = generated_ids[0][len(inputs.input_ids[0]):].tolist()

        try:
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        response = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

        return response
