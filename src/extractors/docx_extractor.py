import docx
import os
import pandas as pd
import string
import zipfile
from tqdm import tqdm
from unstructured.partition.docx import partition_docx

from src.utils.io import write_jsonl
from src.utils.preprocessing import preprocessing


class DocxExtractor:
    def extract(self, docx_path):
        if not os.path.exists(docx_path):
            raise FileNotFoundError(f"File not found: {docx_path}")

        file_name = docx_path.split('/')[-1].split('.')[0]
        self.extract_images(docx_path, f'data/{file_name}/images')
        self.extract_tables(docx_path, f'data/{file_name}/tables')
        self.extract_texts(docx_path, f'data/{file_name}/text.jsonl')

    @staticmethod
    def extract_images(docx_path, output_dir):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        print(f"__________Extracting Images In File: {os.path.basename(docx_path)}__________")

        with zipfile.ZipFile(docx_path) as z:
            for file in tqdm(z.namelist()):
                if file.startswith('word/media/'):
                    z.extract(file, output_dir)

        print(f"__________The images have been successfully extracted to the folder: {output_dir}__________")

    @staticmethod
    def extract_tables(docx_path, output_dir):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        print(f"__________Extracting Tables In File: {os.path.basename(docx_path)}__________")

        doc = docx.Document(docx_path)

        for i, table in tqdm(enumerate(doc.tables)):
            data = []
            for row in table.rows:
                row_data = [cell.text.strip() for cell in row.cells]
                data.append(row_data)

            df = pd.DataFrame(data)

            file_name = f"table_{i + 1}.csv"
            file_path = os.path.join(output_dir, file_name)

            df.to_csv(file_path, index=False, header=False, encoding='utf-8-sig')

        print(f"__________The tables have been successfully extracted to the folder: {output_dir}__________")

    @staticmethod
    def extract_texts(docx_path, save_path):
        print(f"__________Extracting Texts In File: {os.path.basename(docx_path)}__________")

        elements = partition_docx(
            filename=docx_path,
            strategy='hi_res',
            languages=["vie", "eng"],
            infer_table_structure=False,
            extract_images_in_pdf=False,
            extract_image_block_to_payload=False,
        )

        current_title = ""
        results = []
        for el in tqdm(elements):
            metadata = el.metadata.to_dict()
            page_number = metadata.get("page_number", "Unknown")

            el_type = el.category
            content = el.text.strip()

            if (len(content) <= 1 or content.isdigit() or
                    el_type in ['Image', 'Table', 'FigureCaption', 'Header', 'Footer', 'PageBreak']):
                continue

            if all(char in string.punctuation or char.isspace() for char in content):
                continue

            if content:
                content = preprocessing(content)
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


if __name__ == '__main__':
    extractor = DocxExtractor()
    extractor.extract('dummy.docx')