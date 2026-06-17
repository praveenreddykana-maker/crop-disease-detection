const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const dropzoneContent = document.getElementById("dropzone-content");
const previewImg = document.getElementById("preview-img");
const analyzeBtn = document.getElementById("analyze-btn");
const scanStatus = document.getElementById("scan-status");
const resultSection = document.getElementById("result");
const errorBox = document.getElementById("error-box");
const scanAgainBtn = document.getElementById("scan-again-btn");

let selectedFile = null;

function resetToUploadState() {
  selectedFile = null;
  previewImg.hidden = true;
  previewImg.src = "";
  dropzoneContent.style.display = "flex";
  analyzeBtn.disabled = true;
  scanStatus.textContent = "";
  resultSection.hidden = true;
  errorBox.hidden = true;
  document.getElementById("scan-zone").hidden = false;
  fileInput.value = "";
}

function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    showError("Please choose an image file (JPG, PNG, or WEBP).");
    return;
  }
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    previewImg.hidden = false;
    dropzoneContent.style.display = "none";
  };
  reader.readAsDataURL(file);
  analyzeBtn.disabled = false;
  scanStatus.textContent = file.name;
  errorBox.hidden = true;
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});
fileInput.addEventListener("change", () => handleFile(fileInput.files[0]));

["dragenter", "dragover"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  })
);
dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  handleFile(file);
});

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}

analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  analyzeBtn.disabled = true;
  dropzone.classList.add("analyzing");
  scanStatus.textContent = "Analyzing leaf...";
  errorBox.hidden = true;

  const formData = new FormData();
  formData.append("image", selectedFile);

  try {
    const response = await fetch("/predict", { method: "POST", body: formData });
    const data = await response.json();

    if (!response.ok) {
      showError(data.error || "Something went wrong analyzing this image.");
      analyzeBtn.disabled = false;
      dropzone.classList.remove("analyzing");
      return;
    }

    renderResult(data);
  } catch (err) {
    showError("Could not reach the server. Please try again.");
    analyzeBtn.disabled = false;
  } finally {
    dropzone.classList.remove("analyzing");
  }
});

function renderResult(data) {
  document.getElementById("scan-zone").hidden = true;

  document.getElementById("result-img").src = data.image_url;

  const badge = document.getElementById("status-badge");
  badge.textContent = data.status === "healthy" ? "Healthy" : "Disease detected";
  badge.className = "status-badge " + (data.status === "healthy" ? "healthy" : "diseased");

  document.getElementById("result-title").textContent = data.display_name;
  document.getElementById("result-crop").textContent = "Crop: " + data.crop;
  document.getElementById("confidence-value").textContent = data.confidence + "%";
  document.getElementById("result-desc").textContent = data.description;

  const list = document.getElementById("treatment-list");
  list.innerHTML = "";
  data.treatment.forEach((step) => {
    const li = document.createElement("li");
    li.textContent = step;
    list.appendChild(li);
  });

  const altList = document.getElementById("alt-list");
  altList.innerHTML = "";
  data.top_predictions.slice(1).forEach((p) => {
    const li = document.createElement("li");
    li.textContent = `${p.label} — ${p.confidence}%`;
    altList.appendChild(li);
  });

  resultSection.hidden = false;
  resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

scanAgainBtn.addEventListener("click", resetToUploadState);
