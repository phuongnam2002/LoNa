import logging
import subprocess
import tempfile
from pathlib import Path
from typing import List

from pdf2image import convert_from_path

logger = logging.getLogger(__name__)


class PowerPointLoader:
    def __init__(self, dpi: int = 150, temp_dir: str = None):
        self.dpi = dpi
        self.temp_dir = temp_dir or tempfile.gettempdir()
        logger.info(
            f"PowerPointLoader initialized with dpi={dpi}, temp_dir={self.temp_dir}"
        )

    def convert_to_images(self, ppt_path: str) -> List[Path]:
        ppt_file = Path(ppt_path)

        if not ppt_file.exists():
            raise FileNotFoundError(f"PowerPoint file not found: {ppt_path}")

        if ppt_file.suffix.lower() not in [".ppt", ".pptx"]:
            raise ValueError(
                f"Unsupported file format: {ppt_file.suffix}. Expected .ppt or .pptx"
            )

        logger.info(f"Converting PowerPoint to images: {ppt_path}")

        pdf_path = self.convert_to_pdf(ppt_file)

        try:
            images = self.convert_pdf_to_images(pdf_path)
            logger.info(f"Successfully converted {len(images)} slides to images")
            return images

        finally:
            if pdf_path.exists():
                pdf_path.unlink()
                logger.debug(f"Cleaned up temporary PDF: {pdf_path}")

    def convert_to_pdf(self, ppt_file: Path) -> Path:
        temp_output_dir = Path(self.temp_dir) / "ppt_conversion"
        temp_output_dir.mkdir(exist_ok=True)

        try:
            cmd = [
                "libreoffice",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(temp_output_dir),
                str(ppt_file),
            ]

            logger.debug(f"Running LibreOffice command: {' '.join(cmd)}")

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
            )

            if result.returncode != 0:
                raise RuntimeError(
                    f"LibreOffice conversion failed: {result.stderr}\n{result.stdout}"
                )

            pdf_name = ppt_file.stem + ".pdf"
            pdf_path = temp_output_dir / pdf_name

            if not pdf_path.exists():
                raise RuntimeError(
                    f"PDF file not generated: {pdf_path}. "
                    f"LibreOffice output: {result.stdout}"
                )

            logger.debug(f"Successfully converted to PDF: {pdf_path}")
            return pdf_path

        except FileNotFoundError:
            raise RuntimeError(
                "LibreOffice not found. Please install: sudo apt-get install libreoffice"
            )

    def convert_pdf_to_images(self, pdf_path: Path) -> List[Path]:
        try:
            images = convert_from_path(
                str(pdf_path),
                dpi=self.dpi,
                fmt="PNG",
            )

            image_paths = []
            temp_images_dir = Path(self.temp_dir) / "ppt_images"
            temp_images_dir.mkdir(exist_ok=True)

            for i, image in enumerate(images):
                image_path = temp_images_dir / f"{pdf_path.stem}_slide_{i + 1}.png"
                image.save(str(image_path), "PNG")
                image_paths.append(image_path)
                logger.debug(f"Saved slide {i + 1} to {image_path}")

            return image_paths

        except Exception as e:
            raise RuntimeError(f"PDF to image conversion failed: {e}")

    def cleanup_images(self, image_paths: List[Path]) -> None:
        for image_path in image_paths:
            if image_path.exists():
                image_path.unlink()
                logger.debug(f"Deleted temporary image: {image_path}")

        if image_paths:
            image_dir = image_paths[0].parent
            if image_dir.exists() and not any(image_dir.iterdir()):
                image_dir.rmdir()
                logger.debug(f"Deleted empty directory: {image_dir}")
