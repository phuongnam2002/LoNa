import os
import pandas as pd
import string
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from tqdm import tqdm
from unstructured.partition.pptx import partition_pptx

from src.utils.io import write_jsonl
from src.utils.text_processing import text_processing


class PPTXExtractor:
    def extract(self, pptx_path):
        if not os.path.exists(pptx_path):
            raise FileNotFoundError(f"File not found: {pptx_path}")

        file_name = pptx_path.split('/')[-1].split('.')[0]
        self.extract_images(pptx_path, f'data/{file_name}/images')
        self.extract_tables(pptx_path, f'data/{file_name}/tables')
        self.extract_texts(pptx_path, f'data/{file_name}/text.jsonl')

    @staticmethod
    def extract_images(pptx_path, output_dir):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        print(f"__________Extracting Images In PPTX: {os.path.basename(pptx_path)}__________")

        prs = Presentation(pptx_path)
        for i, slide in enumerate(tqdm(prs.slides)):
            img_index = 0
            for shape in slide.shapes:
                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    image = shape.image
                    image_bytes = image.blob
                    image_ext = image.ext
                    with open(f"{output_dir}/slide{i + 1}_img{img_index}.{image_ext}", "wb") as f:
                        f.write(image_bytes)
                    img_index += 1

        print(f"__________Images extracted to: {output_dir}__________")

    @staticmethod
    def extract_tables(pptx_path, output_dir):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        print(f"__________Extracting Tables In PPTX: {os.path.basename(pptx_path)}__________")

        prs = Presentation(pptx_path)
        for i, slide in enumerate(tqdm(prs.slides)):
            table_index = 0
            for shape in slide.shapes:
                if shape.has_table:
                    table = shape.table
                    data = []
                    for row in table.rows:
                        data.append([cell.text_frame.text.strip() for cell in row.cells])

                    df = pd.DataFrame(data)
                    df.to_csv(f"{output_dir}/slide{i + 1}_table{table_index + 1}.csv",
                              index=False, header=False, encoding='utf-8-sig')
                    table_index += 1

        print(f"__________Tables extracted to: {output_dir}__________")

    @staticmethod
    def extract_texts(pptx_path, save_path):
        print(f"__________Extracting Texts In PPTX: {os.path.basename(pptx_path)}__________")

        elements = partition_pptx(
            filename=pptx_path,
            strategy='hi_res',
            languages=["vie", "eng"],
            include_page_breaks=True,
        )

        current_title = ""
        results = []
        for el in tqdm(elements):
            metadata_el = el.metadata.to_dict()
            slide_number = metadata_el.get("page_number", "Unknown")

            el_type = el.category
            content = el.text.strip()

            if (len(content) <= 1 or content.isdigit() or
                    el_type in ['Image', 'Table', 'Header', 'Footer']):
                continue

            if all(char in string.punctuation or char.isspace() for char in content):
                continue

            if content:
                content = text_processing(content)

                if el_type == "Title":
                    current_title = content

                data_item = {
                    "type": el_type,
                    "slide": slide_number,
                    "title": current_title if el_type != "Title" else "",
                    "content": content,
                }
                results.append(data_item)

        write_jsonl(save_path, results)

        print(f"__________Successfully extracted to: {save_path}__________")

if __name__ == '__main__':
    extractor = PPTXExtractor()
    extractor.extract('dummy.pptx')