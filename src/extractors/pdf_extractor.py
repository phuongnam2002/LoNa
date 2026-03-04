import fitz
import os
import pandas as pd
import pdfplumber
from pix2text import Pix2Text
from unstructured.partition.pdf import partition_pdf


class PDFExtractor:
    def __init__(self):
        self.pix2text = Pix2Text(
            languages=('en', 'vi'),
            text_config={'analyzer_config': {'model_name': 'mfd'}},
            formula_config={'model_name': 'can', 'model_type': 'latex'},
            device='gpu'
        )

    def extract(self, pdf_path):
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"File not found: {pdf_path}")

        file_name = pdf_path.split('/')[-1].split('.')[0]
        self.extract_images(pdf_path, 'data/images')
        self.extract_tables(pdf_path, 'data/tables')
        self.extract_texts(pdf_path, f'data/{file_name}.txt')

    @staticmethod
    def extract_images(pdf_path, output_dir):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        print(f"__________Extracting Images In File: {os.path.basename(pdf_path)}__________")

        doc = fitz.open(pdf_path)
        for i in range(len(doc)):
            for img_index, img in enumerate(doc.get_page_images(i)):
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]
                with open(f"{output_dir}/page{i + 1}_img{img_index}.{image_ext}", "wb") as f:
                    f.write(image_bytes)
        print(f"__________The images have been successfully extracted to the folder: {output_dir}__________")

    @staticmethod
    def extract_tables(pdf_path, output_dir):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                tables = page.extract_tables()
                for j, table in enumerate(tables):
                    df = pd.DataFrame(table)
                    df.to_csv(f"{output_dir}/page{i + 1}_table{j + 1}.csv", index=False, encoding='utf-8-sig')
        print(f"__________The tables have been successfully extracted to the folder.: {output_dir}__________")

    @staticmethod
    def extract_texts(pdf_path, save_path):
        elements = partition_pdf(
            filename=pdf_path,
            strategy='hi_res',
            languages=["vie", "eng"],
            infer_table_structure=False,
            extract_images_in_pdf=False,
            extract_image_block_to_payload=False,
        )

        result = ""
        results = []
        for el in elements:
            metadata = el.metadata.to_dict()
            page_number = metadata.get("page_number", "Unknown")

            el_type = el.category
            content = el.text.strip()

            if len(content) == 1 or content.isdigit():
                continue

            data_entry = {
                "type": el_type,
                "page": page_number,
                "content": content,
                "extra": {}
            }

            if data_entry["content"]:
                results.append(data_entry)

        for x in results:
            print(x)


if __name__ == '__main__':
    extractor = PDFExtractor()
    extractor.extract('dummy.pdf')
