import os
from unstructured.partition.auto import partition
from typing import Any, Dict, List


class FileExtractor:
    @staticmethod
    def extract(
            file_path: str,
    ) -> List[Dict[str, Any]]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        print(f"__________Extracting File: {os.path.basename(file_path)}__________")

        elements = partition(
            filename=file_path,
            strategy='hi_res',
            languages=["vie", "eng"],
            infer_table_structure=True,
            extract_images_in_pdf=True,
            extract_image_block_to_payload=True,
            extract_image_block_output_dir='images'
        )

        results = []
        for el in elements:
            metadata = el.metadata.to_dict()
            page_number = metadata.get("page_number", "Unknown")

            el_type = el.category
            content = el.text.strip()

            data_entry = {
                "type": "text",
                "page": page_number,
                "content": content,
                "extra": {}
            }

            if el_type == "Table":
                data_entry["type"] = "table"
                data_entry["extra"]["html"] = metadata.get("text_as_html", "")

            elif el_type in ["Image", "Figure", "Picture"]:
                data_entry["type"] = "image_text"
                if not content:
                    data_entry["type"] = "image"
                    data_entry["content"] = ""

            if data_entry["content"]:
                results.append(data_entry)

        return results


if __name__ == '__main__':
    extractor = FileExtractor()
    results = extractor.extract('dummy.pdf')

    for result in results:
        print(result)
