import uuid
from glob import glob
from tqdm import tqdm

from src.models import ImageProcessor, TableProcessor
from src.utils.io import load_jsonl
from src.utils.text_processing import text_processing


class Chunker:
    def __init__(
            self,
            image_model_name_or_path: str = "Qwen/Qwen3-VL-4B-Instruct",
            table_model_name_or_path: str = "Qwen/Qwen3-4B-Instruct-2507",
    ):
        self.data = []
        self.image_processor = ImageProcessor(image_model_name_or_path)
        self.table_processor = TableProcessor(table_model_name_or_path)

    def load(
            self,
            images_dir: str,
            tables_dir: str,
            text_path: str,
    ):
        # print("__________Loading Images__________")
        # image_files = glob(f"{images_dir}/*")
        # for file in tqdm(image_files):
        #     content = self.image_processor(file)
        #
        #     id = str(uuid.uuid4())
        #     if 'page' in file:
        #         page = file.split('/')[-1].split('.')[0].split('_')[0].split('page')[-1]
        #         index_in = file.split('/')[-1].split('.')[0].split('_')[1].split('in')[-1]
        #         index_out = file.split('/')[-1].split('.')[0].split('_')[-1].split('out')[-1]
        #
        #         content = f'Đây là hình {index_in} trong trang {page} và là hình thứ {index_out} trong toàn bộ file. {content}'
        #         content = text_processing(content)
        #
        #         self.data.append({
        #             'id': id,
        #             'page': page,
        #             'index_in': index_in,
        #             'index_out': index_out,
        #             'content': content,
        #             'file_path': file,
        #         })
        #     else:
        #         index_out = file.split('/')[-1].split('.')[0].split('image')[-1]
        #
        #         content = f'Đây là hình thứ {index_out} trong toàn bộ file. {content}'
        #         content = text_processing(content)
        #
        #         self.data.append({
        #             'id': id,
        #             'index_out': index_out,
        #             'content': content,
        #             'file_path': file,
        #         })
        #
        # print("__________Loading Tables__________")
        # table_files = glob(f"{tables_dir}/*")
        # for file in tqdm(table_files):
        #     content = self.table_processor(file)
        #
        #     id = str(uuid.uuid4())
        #     if 'page' in file:
        #         page = file.split('/')[-1].split('.')[0].split('_')[0].split('page')[-1]
        #         index_in = file.split('/')[-1].split('.')[0].split('_')[1].split('in')[-1]
        #         index_out = file.split('/')[-1].split('.')[0].split('_')[-1].split('out')[-1]
        #
        #         content = f'Đây là bảng {index_in} trong trang {page} và là bảng thứ {index_out} trong toàn bộ file. {content}'
        #         content = text_processing(content)
        #
        #         self.data.append({
        #             'id': id,
        #             'page': page,
        #             'index_in': index_in,
        #             'index_out': index_out,
        #             'content': content,
        #             'file_path': file,
        #         })
        #     else:
        #         index_out = file.split('/')[-1].split('.')[0].split('table')[-1]
        #
        #         content = f'Đây là bảng thứ {index_out} trong toàn bộ file. {content}'
        #         content = text_processing(content)
        #
        #         self.data.append({
        #             'id': id,
        #             'index_out': index_out,
        #             'content': content,
        #             'file_path': file,
        #         })

        print("__________Loading Texts__________")
        texts = load_jsonl(text_path)
        metatext = []

        current_title = None
        current_text = ''

        for text in tqdm(texts):
            if text["title"] == "":
                continue

            if text["title"] != current_title and current_title is None:
                current_title = text["title"].strip('.')

            if text['title'] == current_title:
                current_text = current_text + ' ' + text['content']
            else:
                id = str(uuid.uuid4())
                metatext.append({
                    'id': id,
                    'title': current_title,
                    'content': text_processing(current_title + '. ' + current_text),
                })
                current_title = text['title']
                current_text = text['content']

        id = str(uuid.uuid4())
        metatext.append({
            'id': id,
            'title': current_title,
            'content': text_processing(current_title + '. ' + current_text),
        })

        return self.data


if __name__ == '__main__':
    from src.extractors import PDFExtractor

    x = PDFExtractor()
    x.extract('dummy.pdf')

    x = Chunker()
    x.load(
        'data/dummy/images',
        'data/dummy/tables',
        'data/dummy/text.jsonl',
    )
