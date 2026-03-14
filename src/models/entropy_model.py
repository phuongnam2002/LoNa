import math as mt
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


class EntropyModel(nn.Module):
    def __init__(
            self,
            device: str = 'cpu',
            model_name_or_path: str = "Qwen/Qwen3-4B-Instruct-2507"
    ) -> None:
        super(EntropyModel, self).__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,
        ).to(device)
        self.model.eval()

    def calculate_entropy(self, query: str, document: str) -> float:
        prompt = """
            Bạn được cung cấp văn bản sau:
            {document} 
        
            Nhiệm vụ của bạn là trả lời câu hỏi dưới đây mà chỉ dựa trên các thông tin mà văn bản cung cấp, không được sử dụng kiến thức bên ngoài:
            Question: {query}
        
            Answer:
        """

        inputs = self.tokenizer(
            prompt.format(document=document, query=query),
            return_tensors="pt",
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits[0, 1:-1, :]

            probs = F.softmax(logits, dim=-1)
            entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)

        return entropy.mean().item()

    def forward(
            self,
            query: str,
            documents: list[tuple[float, str]],
            alpha: float = 0.2,
            threshold: float = 0.5,
    ) -> None | list[dict]:
        results = []
        for (similarity_score, content) in tqdm(documents):
            entropy_score = self.calculate_entropy(query, content)
            entropy_score = mt.exp(-alpha * entropy_score)

            unified_score = similarity_score * entropy_score

            if unified_score >= threshold:
                results.append(
                    {
                        'unified_score': unified_score,
                        'similarity_score': similarity_score,
                        'content': content,
                    }
                )

        if len(results) == 0:
            return None

        results.sort(key=lambda x: x["unified_score"], reverse=True)
        return results
