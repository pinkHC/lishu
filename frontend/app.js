const API_URL = "https://lishu-api.pinkhc.blog/recognize";

const input = document.querySelector("#image-input");
const dropZone = document.querySelector("#drop-zone");
const uploadTitle = document.querySelector("#upload-title");
const fileName = document.querySelector("#file-name");
const button = document.querySelector("#recognize-button");
const status = document.querySelector("#status");
const workspace = document.querySelector("#workspace");
const preview = document.querySelector("#preview");
const overlay = document.querySelector("#overlay");
const imageMeta = document.querySelector("#image-meta");
const boxCount = document.querySelector("#box-count");
const recognizedText = document.querySelector("#recognized-text");
const characters = document.querySelector("#characters");

let selectedFile = null;
let previewUrl = null;

input.addEventListener("change", () => selectFile(input.files[0]));

for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("dragging");
  });
}

for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");
  });
}

dropZone.addEventListener("drop", (event) => selectFile(event.dataTransfer.files[0]));
button.addEventListener("click", recognize);
window.addEventListener("resize", () => drawBoxes(window.lastPrediction));

function selectFile(file) {
  if (!file) return;

  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  preview.src = previewUrl;
  uploadTitle.textContent = "已选择图片";
  fileName.textContent = file.name;
  button.disabled = false;
  status.textContent = "";
  status.className = "status";
  workspace.hidden = false;
  imageMeta.textContent = "";
  boxCount.textContent = "";
  recognizedText.textContent = "等待识别";
  characters.replaceChildren();
  overlay.replaceChildren();
}

async function recognize() {
  if (!selectedFile) return;

  button.disabled = true;
  button.textContent = "识别中…";
  status.textContent = "正在上传并运行模型";
  status.className = "status";

  const body = new FormData();
  body.append("image", selectedFile);

  try {
    const response = await fetch(API_URL, { method: "POST", body });
    if (!response.ok) throw new Error(`请求失败：HTTP ${response.status}`);
    const result = await response.json();
    window.lastPrediction = result;
    renderResult(result);
    status.textContent = "识别完成";
  } catch (error) {
    status.textContent = error instanceof Error ? error.message : "识别失败";
    status.className = "status error";
  } finally {
    button.disabled = false;
    button.textContent = "开始识别";
  }
}

function renderResult(result) {
  recognizedText.textContent = result.recognized_text || "未识别到文字";
  imageMeta.textContent = `${result.image_width} × ${result.image_height}`;
  boxCount.textContent = `${result.num_boxes} 个字符框`;
  renderCharacters(result.boxes || []);
  if (preview.complete) drawBoxes(result);
  else preview.addEventListener("load", () => drawBoxes(result), { once: true });
}

function renderCharacters(boxes) {
  characters.replaceChildren();
  const ordered = [...boxes].sort((a, b) => (a.order_index ?? Infinity) - (b.order_index ?? Infinity));

  for (const box of ordered) {
    const row = document.createElement("div");
    row.className = "character-row";

    const main = document.createElement("div");
    main.className = "character-main";
    main.textContent = box.top1_char || "□";

    const candidates = document.createElement("div");
    candidates.className = "candidate-list";
    for (const item of box.topk || []) {
      const candidate = document.createElement("span");
      candidate.textContent = `${item.char} ${(item.probability * 100).toFixed(1)}%`;
      candidates.append(candidate);
    }

    row.append(main, candidates);
    characters.append(row);
  }
}

function drawBoxes(result) {
  overlay.replaceChildren();
  if (!result || !preview.clientWidth || !preview.clientHeight) return;

  overlay.setAttribute("viewBox", `0 0 ${result.image_width} ${result.image_height}`);
  for (const box of result.boxes || []) {
    const [x0, y0, x1, y1] = box.xyxy;
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("x", x0);
    rect.setAttribute("y", y0);
    rect.setAttribute("width", Math.max(0, x1 - x0));
    rect.setAttribute("height", Math.max(0, y1 - y0));
    rect.setAttribute("fill", "none");
    rect.setAttribute("stroke", "#ff4838");
    rect.setAttribute("stroke-width", Math.max(result.image_width, result.image_height) / 500);
    overlay.append(rect);
  }
}
