import fitz
import os
import pandas as pd
import pdfplumber
import string
import shutil
from pix2text import Pix2Text
from tqdm import tqdm
from unstructured.partition.pdf import partition_pdf

from src.utils.io import write_jsonl
from src.utils.text_processing import text_processing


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
        image_dir = self.extract_images(pdf_path, f'data/{file_name}/images')
        table_dir = self.extract_tables(pdf_path, f'data/{file_name}/tables')
        text_path = self.extract_texts(pdf_path, f'data/{file_name}/text.jsonl')

        return image_dir, table_dir, text_path

    @staticmethod
    def extract_images(pdf_path, output_dir):
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        os.makedirs(output_dir, exist_ok=True)

        print(f"__________Extracting Images In File: {os.path.basename(pdf_path)}__________")

        real_index = 1
        doc = fitz.open(pdf_path)
        for i in tqdm(range(len(doc))):
            for img_index, img in enumerate(doc.get_page_images(i)):
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]
                with open(f"{output_dir}/page{i + 1}_in{img_index + 1}_out{real_index}.{image_ext}", "wb") as f:
                    f.write(image_bytes)
                real_index += 1

        print(f"__________The images have been successfully extracted to the folder: {output_dir}__________")

        return output_dir

    @staticmethod
    def extract_tables(pdf_path, output_dir):
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        os.makedirs(output_dir, exist_ok=True)

        print(f"__________Extracting Tables In File: {os.path.basename(pdf_path)}__________")

        real_index = 1
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in tqdm(enumerate(pdf.pages)):
                tables = page.extract_tables()
                for j, table in enumerate(tables):
                    df = pd.DataFrame(table)
                    df.to_csv(
                        f"{output_dir}/page{i + 1}_in{j + 1}_out{real_index}.csv",
                        index=False,
                        encoding='utf-8-sig'
                    )
                    real_index += 1

        print(f"__________The tables have been successfully extracted to the folder: {output_dir}__________")

        return output_dir

    @staticmethod
    def extract_texts(pdf_path, save_path):
        print(f"__________Extracting Texts In File: {os.path.basename(pdf_path)}__________")

        elements = partition_pdf(
            filename=pdf_path,
            strategy='hi_res',
            languages=["vie", "eng"],
            infer_table_structure=False,
            extract_images_in_pdf=False,
            extract_image_block_to_payload=False,
        )

        results = []
        current_title = ""

        for el in tqdm(elements):
            metadata = el.metadata.to_dict()
            page_number = metadata.get("page_number", "Unknown")

            el_type = el.category
            content = el.text.strip()

            if (content == '' or content.isdigit() or
                    el_type in ['Image', 'Table', 'FigureCaption', 'Header', 'Footer', 'PageBreak']):
                continue

            if content:
                content = text_processing(content)
                if el_type == "Title":
                    current_title = content

                metadata = {
                    "type": el_type,
                    "page": page_number,
                    "title": current_title if el_type != "Title" else "",
                    "content": content,
                }

                results.append(metadata)

        write_jsonl(save_path, results)

        print(f"__________All texts have been successfully extracted to the file: {save_path}__________")

        return save_path
