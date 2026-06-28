#!/usr/bin/env python3
import csv
import html
import json
from pathlib import Path


TOOL_DIR = Path(__file__).resolve().parent
ROOT_DIR = TOOL_DIR.parent
DATASET_DIR = ROOT_DIR / "Sources" / "lishu_full_dataset"
CSV_PATH = DATASET_DIR / "image_text.csv"
OUT_PATH = TOOL_DIR / "review_viewer.html"
DATASET_REL = "../Sources/lishu_full_dataset"


def read_rows():
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    records = []
    for index, row in enumerate(rows, 1):
        image_path = row.get("image_path", "").strip()
        text_crop_path = row.get("text_crop_path", "").strip()
        text = row.get("text", "")
        record = {
            "index": index,
            "image_path": image_path,
            "image_src": f"{DATASET_REL}/{image_path}" if image_path else "",
            "text": text,
            "work_id": row.get("work_id", ""),
            "work_name": row.get("work_name", ""),
            "pdf_page": row.get("pdf_page", ""),
            "page_index_within_work": row.get("page_index_within_work", ""),
            "text_crop_path": text_crop_path,
            "text_crop_src": f"{DATASET_REL}/{text_crop_path}" if text_crop_path else "",
            "text_region": row.get("text_region", ""),
            "empty_text": not text.strip(),
            "missing_text_crop": not text_crop_path,
        }
        records.append(record)
    return records


def build_html(records):
    works = sorted({r["work_name"] for r in records if r["work_name"]})
    stats = {
        "total": len(records),
        "empty_text": sum(1 for r in records if r["empty_text"]),
        "missing_text_crop": sum(1 for r in records if r["missing_text_crop"]),
    }

    payload = json.dumps(
        {"records": records, "works": works, "stats": stats},
        ensure_ascii=False,
    ).replace("</", "<\\/")

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>隶书数据集只读检查工具</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --text: #18202a;
      --muted: #667085;
      --line: #d9dee7;
      --accent: #176f5d;
      --warn: #9a3412;
      --warn-bg: #fff7ed;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font: 14px/1.5 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 10;
      border-bottom: 1px solid var(--line);
      background: rgba(246, 247, 249, 0.96);
      backdrop-filter: blur(8px);
    }}
    .wrap {{
      max-width: 1680px;
      margin: 0 auto;
      padding: 18px 22px;
    }}
    h1 {{
      margin: 0 0 12px;
      font-size: 20px;
      font-weight: 700;
      letter-spacing: 0;
    }}
    .summary {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 14px;
    }}
    .stat {{
      min-width: 128px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      padding: 8px 10px;
    }}
    .stat strong {{
      display: block;
      font-size: 18px;
      line-height: 1.2;
    }}
    .stat span {{
      color: var(--muted);
      font-size: 12px;
    }}
    .controls {{
      display: grid;
      grid-template-columns: minmax(220px, 1fr) 220px 130px;
      gap: 10px;
      align-items: center;
    }}
    input, select {{
      width: 100%;
      min-height: 38px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      color: var(--text);
      padding: 8px 10px;
      font: inherit;
    }}
    .count {{
      color: var(--muted);
      text-align: right;
      white-space: nowrap;
    }}
    main {{
      max-width: 1680px;
      margin: 0 auto;
      padding: 18px 22px 40px;
    }}
    .record {{
      display: grid;
      grid-template-columns: minmax(280px, 0.9fr) minmax(180px, 0.55fr) minmax(320px, 1fr);
      gap: 14px;
      align-items: start;
      margin-bottom: 14px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      padding: 12px;
    }}
    .media {{
      min-width: 0;
    }}
    .label {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 8px;
      color: var(--muted);
      font-size: 12px;
    }}
    .path {{
      overflow-wrap: anywhere;
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
    }}
    img {{
      display: block;
      width: 100%;
      max-height: 520px;
      object-fit: contain;
      object-position: top left;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fdfdfd;
    }}
    .text-crop img {{
      max-height: 520px;
    }}
    .content {{
      min-width: 0;
    }}
    .meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 10px;
    }}
    .pill {{
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 3px 8px;
      color: var(--muted);
      font-size: 12px;
    }}
    .text {{
      min-height: 140px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fbfcfe;
      padding: 12px;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      font-size: 18px;
      line-height: 1.8;
    }}
    .placeholder {{
      display: grid;
      min-height: 160px;
      place-items: center;
      border: 1px dashed var(--line);
      border-radius: 6px;
      color: var(--muted);
      background: #fbfcfe;
    }}
    .warning {{
      color: var(--warn);
      background: var(--warn-bg);
      border-color: #fed7aa;
    }}
    .hidden {{
      display: none;
    }}
    @media (max-width: 980px) {{
      .controls {{
        grid-template-columns: 1fr;
      }}
      .count {{
        text-align: left;
      }}
      .record {{
        grid-template-columns: 1fr;
      }}
      img {{
        max-height: 460px;
      }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <h1>隶书数据集只读检查工具</h1>
      <div class="summary" id="summary"></div>
      <div class="controls">
        <input id="search" type="search" placeholder="搜索作品名、路径或当前文本">
        <select id="workFilter" aria-label="按作品筛选"></select>
        <div class="count" id="visibleCount"></div>
      </div>
    </div>
  </header>
  <main id="records"></main>
  <script>
    const DATA = {payload};
    const recordsEl = document.getElementById("records");
    const summaryEl = document.getElementById("summary");
    const searchEl = document.getElementById("search");
    const workFilterEl = document.getElementById("workFilter");
    const visibleCountEl = document.getElementById("visibleCount");

    function escapeHtml(value) {{
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#39;");
    }}

    function renderSummary() {{
      const stats = DATA.stats;
      summaryEl.innerHTML = `
        <div class="stat"><strong>${{stats.total}}</strong><span>总样本</span></div>
        <div class="stat"><strong>${{stats.empty_text}}</strong><span>空文本</span></div>
        <div class="stat"><strong>${{stats.missing_text_crop}}</strong><span>缺少释文裁剪图</span></div>
      `;
    }}

    function renderWorkFilter() {{
      const options = ['<option value="">全部作品</option>']
        .concat(DATA.works.map(work => `<option value="${{escapeHtml(work)}}">${{escapeHtml(work)}}</option>`));
      workFilterEl.innerHTML = options.join("");
    }}

    function recordMatches(record, query, work) {{
      if (work && record.work_name !== work) return false;
      if (!query) return true;
      const haystack = [
        record.work_name,
        record.work_id,
        record.image_path,
        record.text_crop_path,
        record.text,
        record.pdf_page,
        record.page_index_within_work,
      ].join(" ").toLowerCase();
      return haystack.includes(query);
    }}

    function renderRecords() {{
      const query = searchEl.value.trim().toLowerCase();
      const work = workFilterEl.value;
      const filtered = DATA.records.filter(record => recordMatches(record, query, work));
      visibleCountEl.textContent = `显示 ${{filtered.length}} / ${{DATA.records.length}}`;

      recordsEl.innerHTML = filtered.map(record => `
        <article class="record">
          <section class="media">
            <div class="label">
              <span>隶书主图</span>
              <span>#${{record.index}}</span>
            </div>
            <img src="${{escapeHtml(record.image_src)}}" alt="${{escapeHtml(record.image_path)}}" loading="lazy">
            <div class="path">${{escapeHtml(record.image_path)}}</div>
          </section>
          <section class="media text-crop">
            <div class="label">
              <span>宋体释文裁剪图</span>
              <span>${{escapeHtml(record.text_region || "无区域")}}</span>
            </div>
            ${{record.text_crop_src
              ? `<img src="${{escapeHtml(record.text_crop_src)}}" alt="${{escapeHtml(record.text_crop_path)}}" loading="lazy">`
              : '<div class="placeholder warning">无 text_crop</div>'}}
            <div class="path">${{escapeHtml(record.text_crop_path || "无 text_crop_path")}}</div>
          </section>
          <section class="content">
            <div class="meta">
              <span class="pill">${{escapeHtml(record.work_name || "未知作品")}}</span>
              <span class="pill">PDF ${{escapeHtml(record.pdf_page)}}</span>
              <span class="pill">作品内 #${{escapeHtml(record.page_index_within_work)}}</span>
            </div>
            <div class="label"><span>当前 CSV 文本</span></div>
            <div class="text ${{record.empty_text ? "warning" : ""}}">${{record.empty_text ? "空文本" : escapeHtml(record.text)}}</div>
          </section>
        </article>
      `).join("");
    }}

    renderSummary();
    renderWorkFilter();
    renderRecords();
    searchEl.addEventListener("input", renderRecords);
    workFilterEl.addEventListener("change", renderRecords);
  </script>
</body>
</html>
"""


def main():
    records = read_rows()
    OUT_PATH.write_text(build_html(records), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    print(f"Records: {len(records)}")
    print(f"Empty text: {sum(1 for r in records if r['empty_text'])}")
    print(f"Missing text crop: {sum(1 for r in records if r['missing_text_crop'])}")


if __name__ == "__main__":
    main()
