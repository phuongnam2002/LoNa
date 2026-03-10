import uuid
from chonkie import SemanticChunker
from glob import glob
from tqdm import tqdm

from src.models import ImageProcessor, TableProcessor
from src.utils.io import load_jsonl, write_jsonl
from src.utils.text_processing import text_processing


class Chunker:
    def __init__(
            self,
            save_chunk_path: str,
            text_model_name_or_path: str = "BAAI/bge-m3",
            image_model_name_or_path: str = "Qwen/Qwen3-VL-4B-Instruct",
            table_model_name_or_path: str = "Qwen/Qwen3-4B-Instruct-2507",
    ):
        self.data = []
        self.save_chunk_path = save_chunk_path
        self.splitter = SemanticChunker(
            embedding_model=text_model_name_or_path,
            threshold=0.75,
            chunk_size=2048,
            similarity_window=5,
            skip_window=2
        )
        self.image_processor = ImageProcessor(image_model_name_or_path)
        self.table_processor = TableProcessor(table_model_name_or_path)

    def load(
            self,
            images_dir: str,
            tables_dir: str,
            text_path: str,
    ):
        print("__________Loading Images__________")
        image_files = glob(f"{images_dir}/*")
        for file in tqdm(image_files):
            content = self.image_processor(file)

            id = str(uuid.uuid4())
            if 'page' in file:
                page = file.split('/')[-1].split('.')[0].split('_')[0].split('page')[-1]
                index_in = file.split('/')[-1].split('.')[0].split('_')[1].split('in')[-1]
                index_out = file.split('/')[-1].split('.')[0].split('_')[-1].split('out')[-1]

                content = f'Đây là hình {index_in} trong trang {page} và là hình thứ {index_out} trong toàn bộ file. {content}'
                content = text_processing(content)

                self.data.append({
                    'id': id,
                    'page': page,
                    'index_in': index_in,
                    'index_out': index_out,
                    'content': content,
                    'file_path': file,
                })
            else:
                index_out = file.split('/')[-1].split('.')[0].split('image')[-1]

                content = f'Đây là hình thứ {index_out} trong toàn bộ file. {content}'
                content = text_processing(content)

                self.data.append({
                    'id': id,
                    'index_out': index_out,
                    'content': content,
                    'file_path': file,
                })

        print("__________Loading Tables__________")
        table_files = glob(f"{tables_dir}/*")
        for file in tqdm(table_files):
            content = self.table_processor(file)

            id = str(uuid.uuid4())
            if 'page' in file:
                page = file.split('/')[-1].split('.')[0].split('_')[0].split('page')[-1]
                index_in = file.split('/')[-1].split('.')[0].split('_')[1].split('in')[-1]
                index_out = file.split('/')[-1].split('.')[0].split('_')[-1].split('out')[-1]

                content = f'Đây là bảng {index_in} trong trang {page} và là bảng thứ {index_out} trong toàn bộ file. {content}'
                content = text_processing(content)

                self.data.append({
                    'id': id,
                    'page': page,
                    'index_in': index_in,
                    'index_out': index_out,
                    'content': content,
                    'file_path': file,
                })
            else:
                index_out = file.split('/')[-1].split('.')[0].split('table')[-1]

                content = f'Đây là bảng thứ {index_out} trong toàn bộ file. {content}'
                content = text_processing(content)

                self.data.append({
                    'id': id,
                    'index_out': index_out,
                    'content': content,
                    'file_path': file,
                })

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
                metatext.append({
                    'title': current_title,
                    'content': current_text,
                })
                current_title = text['title']
                current_text = text['content']

        metatext.append({
            'title': current_title,
            'content': current_text,
        })

        for metadata in tqdm(metatext):
            title = metadata["title"]
            content = metadata["content"]

            if len(content.split()) > 2048:
                chunks = self.splitter.chunk(content)
                for chunk in chunks:
                    id = str(uuid.uuid4())
                    text = chunk.text
                    self.data.append({
                        'id': id,
                        'title': title,
                        'content': text_processing(title + '. ' + text),
                    })
            else:
                id = str(uuid.uuid4())
                self.data.append({
                    'id': id,
                    'title': title,
                    'content': text_processing(title + '. ' + content),
                })

        write_jsonl(self.save_chunk_path, self.data)

        print(f"__________All datas have been successfully chunked to the file: {self.save_chunk_path}__________")

        return self.data
