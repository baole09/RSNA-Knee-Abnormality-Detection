"""Quản lý notebook và đối chiếu bản chạy trên Drive. Chỉ dùng thư viện chuẩn."""

import argparse
import csv
import hashlib
import json
import os
import re
from datetime import date
from pathlib import Path, PurePosixPath
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "experiments/registry.csv"
INDEX = REGISTRY.with_name("README.md")
FIELDS = (
    "id date status notebook backbone head labels split loss epochs seed "
    "cv_bce oof_bce public_auc private_auc score_source drive_notebook "
    "drive_artifact sha256 notes"
).split()
STATES = {
    "prepared": "Đã chuẩn bị",
    "started": "Đã khởi chạy",
    "completed": "Đã chạy",
    "reported": "Đã báo điểm",
    "failed": "Lỗi",
}


def relative(root, path):
    p = PurePosixPath(path)
    if not path or p.is_absolute() or ".." in p.parts or "\\" in path or ":" in path:
        raise ValueError(f"Đường dẫn tương đối không hợp lệ: {path}")
    result = root.joinpath(*p.parts)
    if not result.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Nằm ngoài thư mục: {path}")
    return result


def notebook(source):
    """Giữ nội dung từng ô, bỏ output, trạng thái phiên và định danh input Kaggle."""
    raw = json.loads(source.decode("utf-8-sig"))
    if raw.get("nbformat") != 4 or not raw.get("cells"):
        raise ValueError("Cần notebook Jupyter v4 có nội dung")
    allowed = {
        "kernelspec",
        "language_info",
        "disclaimer",
        "original_source",
        "pipeline_stage",
    }
    meta = {k: v for k, v in raw["metadata"].items() if k in allowed}
    cells = []
    for i, c in enumerate(raw["cells"]):
        kind = c["cell_type"]
        if c.get("attachments") or kind not in {"code", "markdown", "raw"}:
            raise ValueError(
                f"Kiểm tra thủ công ô {i+1} có đính kèm hoặc loại chưa hỗ trợ"
            )
        text = "".join(c["source"])
        if re.search(
            r"(?i)(?:api_key|password|secret|access_token)\s*=\s*['\x22][a-z0-9._-]{12,}|(?:KGAT_|wandb_v1_|hf_)[a-zA-Z0-9_-]{22,}",
            text,
        ):
            raise ValueError(f"Ô {i+1} có thể chứa khóa truy cập")
        tags = c.get("metadata", {}).get("tags")
        cell = dict(
            cell_type=kind,
            id=f"cell-{i+1:03}",
            metadata={"tags": tags} if tags else {},
            source=text.splitlines(keepends=True),
        )
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return dict(cells=cells, metadata=meta, nbformat=4, nbformat_minor=5)


def read_rows():
    with REGISTRY.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError("Sai tiêu đề registry.csv")
        return list(reader)


def write_rows(rows):
    with REGISTRY.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate(rows, drive=None):
    ids = set()
    paths = set()
    for row in rows:
        if set(row) != set(FIELDS) or None in row.values():
            raise ValueError("Sai số cột CSV")
        key = row["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key.lower() in ids:
            raise ValueError(f"Mã trống, trùng hoặc sai định dạng: {key}")
        ids.add(key.lower())
        if row["status"] not in STATES:
            raise ValueError(f"{key}: trạng thái không hợp lệ")
        if row["date"]:
            date.fromisoformat(row["date"])
        for field in ("public_auc", "private_auc"):
            if row[field] and (
                not 0 <= float(row[field]) <= 1 or not row["score_source"].strip()
            ):
                raise ValueError(f"{key}: cần điểm từ 0 đến 1 và nguồn điểm")
        name = row["notebook"]
        path = relative(ROOT, name)
        if not name.startswith("experiments/") or path.suffix != ".ipynb":
            raise ValueError(f"{key}: đường dẫn notebook không hợp lệ")
        if path.resolve() in paths:
            raise ValueError(f"{key}: trùng notebook {name}")
        paths.add(path.resolve())
        content = path.read_bytes()
        if json.loads(content.decode("utf-8-sig")) != notebook(content):
            raise ValueError(
                f"{key}: notebook còn output hoặc metadata thừa. Hãy xuất lại bản sạch."
            )
        source = row["drive_notebook"]
        if source:
            if not re.fullmatch("[0-9a-f]{64}", row["sha256"]):
                raise ValueError(f"{key}: thiếu SHA-256 bản Drive")
            if drive:
                data = relative(drive, source).read_bytes()
                if hashlib.sha256(data).hexdigest() != row["sha256"] or notebook(
                    data
                ) != notebook(content):
                    raise ValueError(
                        f"{key}: bản Drive hoặc mã nguồn trong Git đã thay đổi"
                    )
        elif row["sha256"]:
            raise ValueError(f"{key}: có SHA-256 nhưng thiếu nguồn Drive")
        if (
            drive
            and row["drive_artifact"]
            and not relative(drive, row["drive_artifact"]).is_file()
        ):
            raise ValueError(f"{key}: thiếu kết quả {row['drive_artifact']}")
    for path in (ROOT / "experiments").rglob("*.ipynb"):
        if ".ipynb_checkpoints" not in path.parts and path.resolve() not in paths:
            raise ValueError(f"Notebook chưa đăng ký: {path.relative_to(ROOT)}")


def table(rows):
    def fmt(value):
        return value.replace("|", "\\|").replace("\n", " ").strip() or "—"

    def line(*values):
        return "| " + " | ".join(fmt(v) for v in values) + " |"

    lines = [
        "# Nhật ký thực nghiệm MRI gối",
        "",
        "Bảng tạo từ [registry.csv](registry.csv). Mở mã lượt để xem notebook. Dấu — nghĩa là chưa có thông tin hoặc không áp dụng.",
        "",
        "Điểm Public và Private là điểm Kaggle. CV và OOF là BCE trên dữ liệu huấn luyện. Xem nguồn và chú thích trước khi so sánh.",
        "",
        line(
            "Mã lượt",
            "Ngày",
            "Trạng thái",
            "Head hoặc tác vụ",
            "Nhãn",
            "Public",
            "Private",
        ),
        "|---|---|---|---|---|---:|---:|",
    ]
    for r in rows:
        link = f"[{r['id']}](../{quote(r['notebook'])})"
        lines.append(
            line(
                link,
                r["date"],
                STATES[r["status"]],
                r["head"],
                r["labels"],
                r["public_auc"],
                r["private_auc"],
            )
        )
    lines += [
        "",
        "## Cấu hình",
        "",
        line(
            "Mã lượt",
            "Backbone",
            "Chia tập",
            "Loss",
            "Epoch tối đa",
            "Seed",
            "CV BCE",
            "OOF BCE",
        ),
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            line(
                *(
                    r[k]
                    for k in (
                        "id",
                        "backbone",
                        "split",
                        "loss",
                        "epochs",
                        "seed",
                        "cv_bce",
                        "oof_bce",
                    )
                )
            )
        )
    lines += [
        "",
        "## Nguồn và lưu ý",
        "",
        "Các đường dẫn tương đối tính từ thư mục `RSNA experiment` trên Drive. Ô nguồn trống ứng với bản lấy từ máy.",
        "",
    ]
    for r in rows:
        lines.append("### " + r["id"])
        lines.append("")
        for field, title in (
            ("notes", "Ghi chú"),
            ("score_source", "Nguồn điểm"),
            ("drive_notebook", "Notebook gốc"),
            ("drive_artifact", "Kết quả"),
        ):
            if r[field]:
                val = "`" + r[field] + "`" if field.startswith("drive_") else r[field]
                lines.append(f"- **{title}** · {val}")
        lines.append("")
    return "\n".join(lines)


def add(rows, drive, key, src, dst=None, artifact="", **fields):
    if dst is None:
        dst = f"experiments/{src}"
    path = relative(ROOT, dst)
    if not dst.startswith("experiments/") or path.suffix != ".ipynb":
        raise ValueError("Đích phải là .ipynb trong experiments/")
    if artifact and not relative(drive, artifact).is_file():
        raise ValueError("Không tìm thấy tệp kết quả trên Drive")
    raw = relative(drive, src).read_bytes()
    content = notebook(raw)
    row = dict.fromkeys(FIELDS, "")
    row.update(
        id=key,
        notebook=dst,
        drive_notebook=src,
        drive_artifact=artifact,
        sha256=hashlib.sha256(raw).hexdigest(),
        status="completed",
    )
    row.update(fields)
    if any(r["id"].lower() == key.lower() for r in rows):
        raise ValueError(f"Đã có mã {key}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(content, f, ensure_ascii=False, indent=1)
        f.write("\n")
    try:
        validate(rows + [row])
    except Exception:
        path.unlink()
        raise
    return rows + [row]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check").add_argument(
        "--drive", type=Path, help="Thư mục RSNA experiment để đối chiếu bản gốc"
    )
    sub.add_parser("render")
    new = sub.add_parser("add", help="Nhập bản chạy mới. Không ghi đè notebook đã có.")
    new.add_argument("id")
    new.add_argument("source", help="Tên tương đối trên Drive")
    new.add_argument(
        "target",
        nargs="?",
        help="Mặc định giữ nguyên thư mục và tên file từ Drive dưới experiments/",
    )
    new.add_argument(
        "--drive",
        type=Path,
        default=Path(os.getenv("RSNA_EXPERIMENT_DIR", "G:/My Drive/RSNA experiment")),
    )
    new.add_argument("--artifact", default="")
    new.add_argument("--date", required=True)
    args = parser.parse_args()
    rows = read_rows()
    if args.command == "add":
        validate(rows)
        rows = add(
            rows,
            args.drive,
            args.id,
            args.source,
            args.target,
            args.artifact,
            date=args.date,
        )
        write_rows(rows)
    else:
        validate(rows, getattr(args, "drive", None))
    if args.command == "check":
        if INDEX.read_text(encoding="utf8") != table(rows):
            raise ValueError(
                "Bảng chưa cập nhật. Chạy python tools/experiments.py render"
            )
    else:
        INDEX.write_text(table(rows), encoding="utf8", newline="\n")
    print(
        f"OK · {len(rows)} mục · {sum(bool(r['drive_notebook']) for r in rows)} notebook từ Drive"
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
