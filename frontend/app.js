const isLocal = ["localhost", "127.0.0.1", "[::1]"].includes(window.location.hostname);
const API_URL = isLocal
  ? `http://${window.location.hostname === "[::1]" ? "localhost" : window.location.hostname}:8000/recognize`
  : window.location.protocol === "http:"
    ? "/recognize"
    : "https://lishu-api.pinkhc.blog/recognize";
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const REQUEST_TIMEOUT_MS = 120000;

const input = document.querySelector("#image-input");
const dropZone = document.querySelector("#drop-zone");
const uploadTitle = document.querySelector("#upload-title");
const fileName = document.querySelector("#file-name");
const button = document.querySelector("#recognize-button");
const exampleButton = document.querySelector("#example-button");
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
let lastPrediction = null;
let activeController = null;
let requestSequence = 0;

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
exampleButton.addEventListener("click", loadExample);
window.addEventListener("resize", () => drawBoxes(lastPrediction));

function showError(message) {
  status.textContent = message;
  status.className = "status error";
}

function selectFile(file) {
  if (!file) return;
  if (file.size > MAX_UPLOAD_BYTES) {
    showError("Images must be 10 MiB or smaller. Please compress the image and try again.");
    return;
  }
  if (!file.size || (file.type && !file.type.startsWith("image/"))) {
    showError("Please choose a non-empty image file.");
    return;
  }

  requestSequence += 1;
  activeController?.abort();
  activeController = null;
  lastPrediction = null;

  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  preview.src = previewUrl;
  uploadTitle.textContent = "Image selected";
  fileName.textContent = file.name;
  fileName.hidden = false;
  button.disabled = false;
  button.textContent = "Recognize";
  exampleButton.disabled = false;
  exampleButton.textContent = "Try an example";
  status.textContent = "";
  status.className = "status";
  workspace.hidden = false;
  imageMeta.textContent = "";
  boxCount.textContent = "";
  recognizedText.textContent = "Ready to recognize";
  characters.replaceChildren();
  overlay.replaceChildren();
}

async function loadExample() {
  const sequence = ++requestSequence;
  activeController?.abort();
  const controller = new AbortController();
  activeController = controller;
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  exampleButton.disabled = true;
  exampleButton.textContent = "Loading example…";
  button.disabled = true;
  button.textContent = "Recognize";
  status.textContent = "Loading example…";
  status.className = "status";

  try {
    const options = { signal: controller.signal, cache: "no-cache" };
    const [imageResponse, resultResponse] = await Promise.all([
      fetch("assets/example.png", options),
      fetch("assets/example.json", options),
    ]);
    if (!imageResponse.ok || !resultResponse.ok) {
      throw new Error("Unable to load the example. Please try again.");
    }
    const [image, result] = await Promise.all([imageResponse.blob(), resultResponse.json()]);
    if (sequence !== requestSequence) return;

    input.value = "";
    selectFile(new File([image], "example.png", { type: "image/png" }));
    uploadTitle.textContent = "Example image";
    lastPrediction = result;
    renderResult(result);
    status.textContent = "Example result";
  } catch (error) {
    if (sequence !== requestSequence) return;
    showError(error.name === "AbortError"
      ? "The example took too long to load. Please try again."
      : "Unable to load the example. Please try again.");
  } finally {
    clearTimeout(timeout);
    if (sequence === requestSequence) {
      activeController = null;
      exampleButton.disabled = false;
      exampleButton.textContent = "Try an example";
      button.disabled = !selectedFile;
      button.textContent = "Recognize";
    }
  }
}

async function recognize() {
  if (!selectedFile) return;
  const sequence = ++requestSequence;
  const controller = new AbortController();
  activeController = controller;
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  button.disabled = true;
  button.textContent = "Recognizing…";
  status.textContent = "Uploading and recognizing text…";
  status.className = "status";

  const body = new FormData();
  body.append("image", selectedFile);

  try {
    const response = await fetch(API_URL, { method: "POST", body, signal: controller.signal });
    if (!response.ok) {
      const messages = {
        400: "Invalid upload request. Please choose an image and try again.",
        413: "The image is too large. Use a file up to 10 MiB and 20 million pixels.",
        422: "Please upload a valid, non-empty PNG, JPEG or WebP image.",
        500: "Recognition failed. Please try again.",
        503: "The recognition service is busy or starting up. Please try again shortly.",
      };
      throw new Error(messages[response.status] || `Request failed (HTTP ${response.status}).`);
    }
    const result = await response.json();
    if (sequence !== requestSequence) return;
    lastPrediction = result;
    renderResult(result);
    status.textContent = "Recognition complete";
  } catch (error) {
    if (sequence !== requestSequence) return;
    showError(error.name === "AbortError"
      ? "Recognition timed out. Please use a smaller image and try again."
      : error instanceof TypeError ? "Unable to connect to the recognition service. Please try again later." : error.message || "Recognition failed.");
  } finally {
    clearTimeout(timeout);
    if (sequence === requestSequence) {
      activeController = null;
      button.disabled = false;
      button.textContent = "Recognize";
    }
  }
}

function renderResult(result) {
  recognizedText.textContent = result.recognized_text || "No text detected";
  imageMeta.textContent = `${result.image_width} × ${result.image_height}`;
  boxCount.textContent = `${result.num_boxes} character ${result.num_boxes === 1 ? "box" : "boxes"}`;
  renderCharacters(result.boxes || []);
  if (preview.complete) drawBoxes(result);
  else preview.addEventListener("load", () => drawBoxes(lastPrediction), { once: true });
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
