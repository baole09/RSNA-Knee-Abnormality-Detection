"""Quản lý notebook và đối chiếu bản chạy trên Drive. Giữ nguyên bản chạy và xuất HTML tĩnh."""

import argparse
import csv
import hashlib
import json
import os
from html import escape
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "experiments/registry.csv"
INDEX = REGISTRY.with_name("README.md")
FIELDS = (
    "id date status notebook backbone head labels split loss epochs seed "
    "cv_bce oof_bce public_auc private_auc score_source drive_notebook "
    "drive_artifact sha256 html_sha256 notes"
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
    """Chỉ nhận notebook đã chạy, giữ cả kết quả lẫn thông tin thực thi."""
    raw = json.loads(source.decode("utf-8-sig"))
    if raw.get("nbformat") != 4:
        raise ValueError("Cần notebook Jupyter v4")
    code = [
        c
        for c in raw["cells"]
        if c["cell_type"] == "code" and "".join(c["source"]).strip()
    ]
    outputs = [o for c in code for o in c.get("outputs", [])]
    if not outputs or any(c.get("execution_count") is None for c in code):
        raise ValueError("Notebook chưa chạy đủ các ô hoặc không có kết quả")
    if any(o["output_type"] == "error" for o in outputs) or raw.get("metadata", {}).get(
        "papermill", {}
    ).get("exception"):
        raise ValueError("Bản chạy có lỗi")
    if re.search(
        rb"(?i)(?:api_key|password|secret|access_token)\s*=\s*['\x22][a-z0-9._-]{12,}|(?:KGAT_|wandb_v1_|hf_)[a-zA-Z0-9_-]{22,}",
        source,
    ):
        raise ValueError("Notebook có thể chứa khóa truy cập")
    return raw


def dated_path(src, run_date=""):
    """Tôn trọng ngày của thư mục gốc, chỉ thêm phần ngày còn thiếu."""
    p = PurePosixPath(src)
    folder = p.parent.name
    match = re.match(r"^(\d{2}_\d{2}_\d{2})_", folder)
    if match:
        prefix = match[1]
        datetime.strptime(prefix, "%d_%m_%y")
    elif run_date:
        prefix = date.fromisoformat(run_date).strftime("%d_%m_%y")
        folder = prefix + "_" + (folder or p.stem)
    else:
        raise ValueError("Cần ngày của thư mục hoặc ngày chạy")
    stem = re.sub(r"^\d{2}_\d{2}_\d{2}_?", "", p.name, count=1)
    return f"experiments/{folder}/{prefix}_{stem}"


def export_html(raw, row):
    """Đọc output có sẵn. Không khởi tạo kernel hoặc gọi ExecutePreprocessor."""
    import nbformat
    from bs4 import BeautifulSoup
    from nbconvert import HTMLExporter

    book = nbformat.reads(raw.decode("utf-8-sig"), as_version=4)
    nbformat.validate(book)
    code = [c for c in book.cells if c.cell_type == "code"]
    outputs = [o for c in code for o in c.outputs]
    # Biểu diễn tĩnh của thanh tiến độ thay cho JavaScript của Jupyter.
    book.metadata.pop("widgets", None)
    for output in outputs:
        data = output.get("data", {})
        if "application/vnd.jupyter.widget-view+json" in data and "text/plain" in data:
            del data["application/vnd.jupyter.widget-view+json"]
    exporter = HTMLExporter(template_name="lab", embed_images=False)
    html, _ = exporter.from_notebook_node(book)
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select("script, iframe, object, embed, link[href]"):
        tag.decompose()
    csp = soup.new_tag(
        "meta",
        attrs={
            "http-equiv": "Content-Security-Policy",
            "content": "default-src 'none'; img-src data:; style-src 'unsafe-inline'; font-src data:; base-uri 'none'; form-action 'none'",
        },
    )
    soup.head.insert(0, csp)
    name = Path(row["notebook"]).stem
    soup.title.string = name
    soup.html["lang"] = "vi"
    start = book.metadata.get("papermill", {}).get("start_time")
    if start:
        ts = datetime.fromisoformat(start.replace("Z", "+00:00")).astimezone(
            timezone(timedelta(hours=7))
        )
        stamp = ts.strftime("Bắt đầu %d/%m/%Y lúc %H:%M:%S (UTC+7)")
    else:
        stamp = (
            "Notebook không lưu thời điểm chạy. Ngày trong tên tệp lấy từ thư mục gốc."
        )
    banner = f"""<header style="font:15px/1.55 system-ui,sans-serif;color:#173249;background:#f0f7fa;border-left:5px solid #16756e;padding:18px 24px;margin:8px 0 24px;overflow-wrap:anywhere">
       <strong style="color:#12655e">RSNA KNEE &nbsp; / &nbsp; {escape(row['id'])}</strong>
       <div style="font-size:21px;font-weight:650;margin:6px 0">{escape(name)}</div>
       <div>{stamp}</div>
       <div>{len(code)} ô mã · {len(outputs)} đầu ra đã lưu · Xuất từ bản chạy gốc</div>
       <div style="margin-top:9px">Nguồn · {escape(row['drive_notebook'])}</div>
       <div style="font:12px monospace;margin-top:5px">SHA-256 · {row['sha256']}</div>
    </header>"""
    soup.body.insert(0, BeautifulSoup(banner, "html.parser"))
    if len(soup.select(".jp-CodeCell")) != len(code) or len(
        soup.select(".jp-OutputArea-child")
    ) != len(outputs):
        raise ValueError(f"{name} · số ô mã hoặc đầu ra HTML không khớp bản chạy")
    return str(soup).encode("utf8")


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
        notebook(content)
        source = row["drive_notebook"]
        if not source or name != dated_path(source, row["date"]):
            raise ValueError(f"{key}: sai ngày hoặc tên nguồn")
        if (
            row["status"] != "completed"
            or hashlib.sha256(content).hexdigest() != row["sha256"]
        ):
            raise ValueError(f"{key}: bản chạy đã bị thay đổi")
        html = path.with_suffix(".html").read_bytes()
        if (
            hashlib.sha256(html).hexdigest() != row["html_sha256"]
            or row["sha256"].encode() not in html
        ):
            raise ValueError(f"{key}: HTML không khớp bản chạy")
        if drive and relative(drive, source).read_bytes() != content:
            raise ValueError(f"{key}: notebook khác bản Drive")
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
        "Bảng tạo từ [registry.csv](registry.csv). Mở mã lượt để xem notebook hoặc tải HTML về xem ngoại tuyến. Dấu — nghĩa là chưa có thông tin hoặc không áp dụng.",
        "",
        "Điểm Public và Private là điểm Kaggle. CV và OOF là BCE trên dữ liệu huấn luyện. Xem nguồn và chú thích trước khi so sánh.",
        "",
        line(
            "Mã lượt",
            "HTML",
            "Ngày chạy",
            "Trạng thái",
            "Head hoặc tác vụ",
            "Nhãn",
            "Public",
            "Private",
        ),
        "|---|---|---|---|---|---|---:|---:|",
    ]
    for r in rows:
        link = f"[{r['id']}](../{quote(r['notebook'])})"
        lines.append(
            line(
                link,
                f"[Xem HTML](../{quote(r['notebook'][:-6])}.html)",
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
        "Các đường dẫn tương đối tính từ thư mục `RSNA experiment` trên Drive.",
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


def add(rows, drive, key, src, artifact="", **fields):
    if any(r["id"].lower() == key.lower() for r in rows):
        raise ValueError(f"Đã có mã {key}")
    raw = relative(drive, src).read_bytes()
    if not src.endswith(".ipynb"):
        raise ValueError("Cần tệp .ipynb")
    notebook(raw)
    if artifact and not relative(drive, artifact).is_file():
        raise ValueError("Không tìm thấy tệp kết quả trên Drive")
    dst = dated_path(src, fields.get("date", ""))
    path = relative(ROOT, dst)
    html = path.with_suffix(".html")
    if path.exists() or html.exists():
        raise FileExistsError(f"Đã có bản lưu {dst}")
    row = dict.fromkeys(FIELDS, "")
    row.update(fields)
    row.update(
        id=key,
        notebook=dst,
        drive_notebook=src,
        drive_artifact=artifact,
        sha256=hashlib.sha256(raw).hexdigest(),
        status="completed",
    )
    page = export_html(raw, row)
    row["html_sha256"] = hashlib.sha256(page).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for target, content in [(path, raw), (html, page)]:
            with target.open("xb") as f:
                created.append(target)
                f.write(content)
        validate(rows + [row])
    except Exception:
        for target in created:
            target.unlink()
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
        "--drive",
        type=Path,
        default=Path(os.getenv("RSNA_EXPERIMENT_DIR", "G:/My Drive/RSNA experiment")),
    )
    new.add_argument("--artifact", default="")
    new.add_argument("--date", default="", help="Ngày chạy YYYY-MM-DD nếu có")
    args = parser.parse_args()
    rows = read_rows()
    if args.command == "add":
        validate(rows)
        rows = add(
            rows,
            args.drive,
            args.id,
            args.source,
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
