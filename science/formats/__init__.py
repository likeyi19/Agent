"""仅根据文件名识别格式，上传时不加载科研依赖。"""

from pathlib import Path


def file_info(path, data_type=None):
    """取得已有科研文件的路径、类型及格式。"""
    path = Path(path)
    suffixes = path.suffixes

    if len(suffixes) >= 2 and suffixes[-1].lower() in (
        ".gz", ".bgz", ".bz2", ".xz", ".zst",
    ):
        format = "".join(suffixes[-2:]).lstrip(".").lower()

    else:
        format = path.suffix.lstrip(".").lower()

    if data_type is None or data_type == "file":
        if format == "h5ad":
            data_type = "AnnData"

        elif format in (
            "png", "jpg", "jpeg", "svg",
            "pdf", "tif", "tiff", "webp",
        ):
            data_type = "figure"

        else:
            data_type = "path"

    return path, data_type, format
