"""Stream originals and saved JSON values without staging a second copy."""
import json
from pathlib import Path
from zipfile import ZipFile

from .views import filename


class Buffer(bytearray):
    def write(self, data):
        self.extend(data)
        return len(data)

    def flush(self):
        pass

    def take(self):
        data = bytes(self)
        self.clear()
        return data


def archive(folder, outputs):
    buffer = Buffer()
    used = set()
    with ZipFile(buffer, "w") as bundle:
        for obj in outputs:
            name = Path(filename(obj).replace("\\", "/")).name
            if name in ("", ".", ".."):
                name = obj["id"]
            if not obj["path"] and not name.endswith(".json"):
                name += ".json"
            base = Path(name)
            index = 1
            while name in used:
                index += 1
                name = f"{base.stem} ({index}){base.suffix}"
            used.add(name)
            if obj["path"]:
                path = (folder / obj["path"]).resolve()
                if not path.is_relative_to(folder) or not path.is_file():
                    raise FileNotFoundError(name)
                with path.open("rb") as src, bundle.open(name, "w", force_zip64=True) as dest:
                    while data := src.read(1024 * 1024):
                        dest.write(data)
                        yield buffer.take()
            else:
                bundle.writestr(name, json.dumps(obj["content"], ensure_ascii=False))
            yield buffer.take()
    yield buffer.take()


def checkpoints(directory):
    root = directory / "completed"
    groups = []
    for marker in root.glob("checkpoint_*.pt"):
        step = marker.stem.removeprefix("checkpoint_")
        if step.isdigit():
            paths = [marker.with_suffix(".pth"), root / (marker.stem + "_classifier.pth"), marker]
            groups.append(dict(step=int(step), files=[p.name for p in paths if p.is_file() and not p.is_symlink()]))
    return sorted(groups, key=lambda row: row["step"], reverse=True)
