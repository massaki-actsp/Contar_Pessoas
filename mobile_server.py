"""Interface HTTPS para usar a câmera de um smartphone na rede local."""

from __future__ import annotations

import socket
import threading
import re
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


class DetectorManager:
    """Permite trocar o modelo ativo sem reiniciar o servidor."""

    def __init__(self, detector: Any, description: str = "Modelo inicial") -> None:
        self._detector = detector
        self._description = description
        self._lock = threading.RLock()

    def detect(self, frame):
        with self._lock:
            return self._detector.detect(frame)

    def replace(self, detector: Any, description: str) -> None:
        with self._lock:
            self._detector = detector
            self._description = description

    @property
    def confidence(self) -> float | None:
        with self._lock:
            value = getattr(self._detector, "confidence", None)
            return float(value) if value is not None else None

    def set_confidence(self, value: float) -> float:
        if not 0.0 < value <= 1.0:
            raise ValueError("A confiança deve estar entre 1% e 100%.")
        with self._lock:
            if not hasattr(self._detector, "confidence"):
                raise ValueError("O detector ativo não possui limiar de confiança ajustável.")
            self._detector.confidence = value
            return float(self._detector.confidence)

    @property
    def description(self) -> str:
        with self._lock:
            return self._description


MOBILE_PAGE = r"""<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
  <title>Contagem por smartphone</title>
  <style>
    :root { color-scheme: dark; font-family: system-ui, sans-serif; }
    body { margin: 0; background: #0f172a; color: #f8fafc; }
    main { max-width: 760px; margin: auto; padding: 16px; }
    h1 { font-size: 1.35rem; margin: 0 0 12px; }
    .count { background: #16a34a; border-radius: 14px; padding: 12px;
      text-align: center; font-size: 1.5rem; font-weight: 800; margin-bottom: 12px; }
    .metrics { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-bottom: 12px; }
    .metric { background: #1e293b; border-radius: 10px; padding: 9px; text-align: center; }
    .metric strong { display: block; font-size: 1.35rem; color: #facc15; }
    .stage { position: relative; background: #020617; border-radius: 14px;
      overflow: hidden; min-height: 220px; display: grid; place-items: center; }
    canvas { width: 100%; height: auto; display: block; }
    video { display: none; }
    .controls { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 12px; }
    button, select { min-height: 48px; border: 0; border-radius: 12px; padding: 10px;
      font: inherit; font-weight: 700; }
    button { background: #2563eb; color: white; }
    select { background: #e2e8f0; color: #0f172a; }
    #status { min-height: 24px; color: #cbd5e1; margin: 12px 2px; }
    .hint { color: #94a3b8; font-size: .9rem; line-height: 1.4; }
    .tabs { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 14px; }
    .tabs button { background: #334155; }
    .tabs button.active { background: #2563eb; }
    .hidden { display: none; }
    .admin-grid { display: grid; gap: 12px; }
    .admin-grid.hidden { display: none; }
    #validatorForm { display: grid; gap: 10px; }
    #validatorForm .check-label { display: flex; align-items: center; }
    #validatorEnabled { width: 22px; min-height: 22px; }
    .card { background: #1e293b; padding: 14px; border-radius: 14px; }
    label { display: grid; gap: 6px; color: #cbd5e1; font-weight: 650; }
    input, textarea { box-sizing: border-box; width: 100%; min-height: 44px; border: 1px solid #475569;
      border-radius: 10px; padding: 9px; background: #0f172a; color: #f8fafc; }
    textarea { min-height: 76px; resize: vertical; }
    .warning { border-left: 4px solid #f59e0b; background: #422006; padding: 10px; border-radius: 8px; }
    .danger { background: #b91c1c; border: 3px solid #fecaca; border-radius: 14px; padding: 14px;
      text-align: center; font-size: 1.25rem; font-weight: 900; margin-bottom: 12px; }
    .four-fields { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
    .slider-row { background: #1e293b; padding: 12px; border-radius: 12px; margin-top: 12px; }
    .slider-row input[type="range"] { padding: 0; min-height: 32px; accent-color: #22c55e; }
    #adminStatus { white-space: pre-wrap; background: #020617; padding: 10px; border-radius: 8px; }
  </style>
</head>
<body>
<main>
  <h1>Contagem de pessoas/objetos</h1>
  <nav class="tabs">
    <button type="button" class="active" data-tab="countPanel">Contagem</button>
    <button type="button" data-tab="adminPanel">Administração / Treinamento</button>
  </nav>
  <section id="countPanel">
  <div class="count">Contagem Total: <span id="count">0</span></div>
  <div class="metrics">
    <div class="metric">Pilhas identificadas<strong id="pileCount">0</strong></div>
    <div class="metric">Altura máxima<strong><span id="maxLayers">0</span> camadas</strong></div>
  </div>
  <p class="hint" id="validationStatus" aria-live="off"></p>
  <div id="limitAlert" class="danger hidden" role="alert"></div>
  <div class="stage"><video id="video" playsinline autoplay muted></video><canvas id="canvas"></canvas></div>
  <div class="slider-row">
    <label for="detectionConfidence">Confiança mínima: <strong id="confidenceValue">35%</strong></label>
    <input id="detectionConfidence" type="range" min="1" max="100" step="1" value="35">
  </div>
  <div class="controls">
    <select id="facing" aria-label="Selecionar câmera">
      <option value="environment">Câmera traseira</option>
      <option value="user">Câmera frontal</option>
    </select>
    <button id="start">Iniciar câmera</button>
  </div>
  <div id="status">Toque em “Iniciar câmera” e autorize o acesso.</div>
  <p class="hint">O celular e o computador devem estar na mesma rede. Os quadros são enviados somente ao computador que executa este projeto.</p>
  </section>
  <section id="adminPanel" class="hidden admin-grid">
    <div class="card">
      <h2>Novo treino YOLO de segmentação</h2>
      <p class="hint">Digite a classe e capture pela webcam ou envie fotos. Marque o contorno de cada saco com cliques sobre a imagem. Clique em Finalizar saco para iniciar o próximo. Apenas amostras anotadas podem ser salvas.</p>
      <label>Nova classe
        <input id="trainClass" placeholder="Ex.: capacete, caixa_leite">
      </label>
      <div class="controls">
        <button type="button" id="captureSample">Capturar quadro da webcam</button>
        <button type="button" id="uploadImages">Inserir imagens selecionadas</button>
      </div>
      <canvas id="annotationCanvas" style="width:100%;touch-action:none;border:1px solid #64748b;border-radius:8px;cursor:crosshair" width="640" height="360"></canvas>
      <p class="hint" id="annotationStatus">Selecione uma imagem ou capture um quadro; marque cada saco.</p>
      <div class="controls">
        <button type="button" id="finishPolygon">Finalizar saco</button>
        <button type="button" id="undoAnnotation">Desfazer ponto/saco</button>
      </div>
      <label>Imagens da classe
        <input id="trainingImages" type="file" accept="image/jpeg,image/png" multiple>
      </label>
      <div class="controls">
        <label>Épocas <input id="epochs" type="number" min="1" max="500" value="50"></label>
        <label>Confiança <input id="trainConfidence" type="number" min="0.05" max="1" step="0.05" value="0.35"></label>
      </div>
      <button type="button" id="startTraining">Treinar e ativar YOLO Segment</button>
    </div>
    <div class="card">
      <h2>Importar Teachable Machine (.h5)</h2>
      <p class="warning"><strong>Importante:</strong> o modelo de imagem do Teachable Machine classifica o quadro inteiro. Ele identifica a classe predominante e conta no máximo um alvo por quadro; não localiza várias unidades como o YOLO.</p>
      <label>keras_model.h5 <input id="h5Model" type="file" accept=".h5"></label>
      <label>labels.txt <input id="h5Labels" type="file" accept=".txt,text/plain"></label>
      <label>Classes a considerar
        <select id="h5ClassMode">
          <option value="all">Todas as classes pré-treinadas do modelo</option>
          <option value="custom">Somente classes digitadas abaixo</option>
        </select>
      </label>
      <label>Nomes exatos das classes (separados por vírgula ou linha)
        <textarea id="h5Classes" placeholder="Ex.: pessoa, capacete"></textarea>
      </label>
      <label>Confiança mínima
        <input id="h5Confidence" type="number" min="0.05" max="1" step="0.05" value="0.70">
      </label>
      <button type="button" id="importH5">Importar e ativar .h5</button>
    </div>
    <div class="card">
      <h2>Regras logísticas e área monitorada</h2>
      <p class="hint">Quantidade total e altura são regras independentes. Use 0 para desativar o limite de quantidade. A altura alerta quando ultrapassa o máximo permitido.</p>
      <div class="controls">
        <label>Classe <input id="limitClass" value="Acucar"></label>
        <label>Alertar quantidade a partir de <input id="quantityAlertAt" type="number" min="0" max="10000" value="0"></label>
      </div>
      <label>Altura máxima permitida (camadas)
        <input id="maxLayersAllowed" type="number" min="0" max="100" value="1">
      </label>
      <button type="button" id="saveRules">Salvar regras da classe</button>
      <h3>Área de monitoramento (%)</h3>
      <div class="four-fields">
        <label>X <input id="roiX" type="number" min="0" max="99" step="0.1" value="0"></label>
        <label>Y <input id="roiY" type="number" min="0" max="99" step="0.1" value="0"></label>
        <label>Largura <input id="roiWidth" type="number" min="1" max="100" step="0.1" value="100"></label>
        <label>Altura <input id="roiHeight" type="number" min="1" max="100" step="0.1" value="100"></label>
      </div>
      <button type="button" id="saveRoi">Salvar área monitorada</button>
    </div>
    <div class="card">
      <h2>Validação de instâncias (Açúcar)</h2>
      <p class="hint">Reduz fragmentos e máscaras duplicadas. Valores iniciais: calibre com fotos reais. Desative para comparar com a saída original.</p>
      <form id="validatorForm">
        <label class="check-label"><input id="validatorEnabled" type="checkbox" checked> Ativar validador</label>
        <label>Área mínima da máscara (% do quadro)
          <input id="min_area_ratio" type="number" min="0" max="100" step="any" required></label>
        <label>Preenchimento mínimo da caixa da máscara (%)
          <input id="min_fill_ratio" type="number" min="0" max="100" step="any" required></label>
        <label>Proporção máxima lado maior / menor
          <input id="max_aspect_ratio" type="number" min="1" max="100" step="any" required></label>
        <label>IoU mínimo para duplicata (%)
          <input id="duplicate_iou" type="number" min="1" max="100" step="any" required></label>
        <label>Contenção mínima de fragmento (%)
          <input id="containment_ratio" type="number" min="1" max="100" step="any" required></label>
        <label>Área máxima do fragmento em relação à máscara maior (%)
          <input id="max_fragment_ratio" type="number" min="0" max="100" step="any" required></label>
        <div class="controls">
          <button type="submit">Salvar validador</button>
          <button type="button" id="reloadValidator">Recarregar valores</button>
        </div>
        <p id="validatorMessage" role="status"></p>
      </form>
    </div>
    <div class="card">
      <h2>Status</h2>
      <div id="adminStatus">Carregando...</div>
    </div>
  </section>
</main>
<script>
const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const context = canvas.getContext('2d');
const count = document.getElementById('count');
const pileCount = document.getElementById('pileCount');
const maxLayers = document.getElementById('maxLayers');
const statusBox = document.getElementById('status');
const facing = document.getElementById('facing');
const startButton = document.getElementById('start');
const confidenceSlider = document.getElementById('detectionConfidence');
const confidenceValue = document.getElementById('confidenceValue');
let stream = null;
let timer = null;
let sending = false;
let cameraSession = '';
let confidenceTimer = null;

document.querySelectorAll('[data-tab]').forEach(button => button.addEventListener('click', () => {
  document.querySelectorAll('[data-tab]').forEach(item => item.classList.toggle('active', item === button));
  document.getElementById('countPanel').classList.toggle('hidden', button.dataset.tab !== 'countPanel');
  document.getElementById('adminPanel').classList.toggle('hidden', button.dataset.tab !== 'adminPanel');
  if (button.dataset.tab === 'adminPanel') { refreshAdminStatus(); loadValidator(); }
}));

function stopCamera() {
  if (timer) clearInterval(timer);
  timer = null;
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
}

async function startCamera() {
  stopCamera();
  statusBox.textContent = 'Abrindo câmera...';
  try {
    cameraSession = Array.from(crypto.getRandomValues(new Uint32Array(4))).join('-');
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: facing.value }, width: { ideal: 1920 }, height: { ideal: 1080 } },
      audio: false
    });
    video.srcObject = stream;
    await video.play();
    const scale = Math.min(1, 640 / video.videoWidth);
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    statusBox.textContent = 'Câmera conectada. Processando em tempo real.';
    timer = setInterval(sendFrame, 300);
  } catch (error) {
    statusBox.textContent = 'Não foi possível abrir a câmera: ' + error.message;
  }
}

async function sendFrame() {
  if (sending || !stream || video.readyState < 2) return;
  sending = true;
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  try {
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.78));
    const response = await fetch('/api/frame', { method: 'POST', headers: { 'Content-Type': 'image/jpeg', 'X-Camera-Session': cameraSession }, body: blob });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Falha no processamento');
    count.textContent = result.count;
    const validation = result.instance_validation;
    document.getElementById('validationStatus').textContent =
      `Detecções brutas: ${validation.raw_count} | descartadas: ${validation.rejected_count}`;
    pileCount.textContent = result.pile_analysis.pile_count;
    maxLayers.textContent = result.pile_analysis.max_layers;
    const limitAlert = document.getElementById('limitAlert');
    if (result.alerts && result.alerts.length) {
      limitAlert.textContent = result.alerts.map(item => item.message).join(' | ');
      limitAlert.classList.remove('hidden');
    } else {
      limitAlert.classList.add('hidden');
    }
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    context.lineWidth = 3;
    context.font = '16px system-ui';
    for (const item of result.detections) {
      const [x1, y1, x2, y2] = item.bbox;
      context.strokeStyle = '#22c55e'; context.fillStyle = '#22c55e';
      if (item.mask && item.mask.length >= 3) {
        context.beginPath(); context.moveTo(item.mask[0][0], item.mask[0][1]);
        for (const point of item.mask.slice(1)) context.lineTo(point[0], point[1]);
        context.closePath(); context.stroke();
      } else context.strokeRect(x1, y1, x2 - x1, y2 - y1);
      context.fillText(`${item.class_name} P${item.pile_id || '-'} C${item.layer || '-'} ${item.confidence.toFixed(2)}`, x1, Math.max(18, y1 - 5));
    }
    context.strokeStyle = '#38bdf8'; context.fillStyle = '#38bdf8';
    for (const pile of result.pile_analysis.piles) {
      const [x1, y1, x2, y2] = pile.bbox;
      context.setLineDash([7, 5]); context.strokeRect(x1, y1, x2 - x1, y2 - y1);
      context.fillText(`Pilha ${pile.id}: ${pile.total_count} sacos / ${pile.layer_count} camadas`, x1, Math.min(canvas.height - 8, y2 + 18));
    }
    context.setLineDash([]);
    if (result.roi) {
      context.strokeStyle = '#facc15';
      context.lineWidth = 3;
      context.strokeRect(result.roi.x * canvas.width, result.roi.y * canvas.height,
        result.roi.width * canvas.width, result.roi.height * canvas.height);
    }
  } catch (error) {
    statusBox.textContent = 'Erro de comunicação: ' + error.message;
  } finally {
    sending = false;
  }
}

startButton.addEventListener('click', startCamera);
facing.addEventListener('change', () => { if (stream) startCamera(); });
window.addEventListener('pagehide', stopCamera);

async function loadDetectionSettings() {
  try {
    const data = await responseJson(await fetch('/api/detection/confidence'));
    if (data.confidence !== null) {
      const percent = Math.round(data.confidence * 100);
      confidenceSlider.value = percent;
      confidenceValue.textContent = percent + '%';
      confidenceSlider.disabled = false;
    } else {
      confidenceValue.textContent = 'não aplicável';
      confidenceSlider.disabled = true;
    }
  } catch (error) { statusBox.textContent = error.message; }
}

confidenceSlider.addEventListener('input', () => {
  confidenceValue.textContent = confidenceSlider.value + '%';
  clearTimeout(confidenceTimer);
  confidenceTimer = setTimeout(async () => {
    try {
      await responseJson(await fetch('/api/detection/confidence', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ confidence: Number(confidenceSlider.value) / 100 })
      }));
    } catch (error) { statusBox.textContent = error.message; }
  }, 120);
});

async function responseJson(response) {
  const contentType = response.headers.get('content-type') || '';
  let data;
  if (contentType.includes('application/json')) {
    data = await response.json();
  } else {
    const text = await response.text();
    const clean = text.replace(/<[^>]*>/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 180);
    throw new Error(`Erro HTTP ${response.status}: ${clean}`);
  }
  if (!response.ok) throw new Error(data.error || `Operação não concluída (HTTP ${response.status})`);
  return data;
}

async function currentFrameBlob() {
  if (!stream || video.readyState < 2) throw new Error('Inicie a câmera na aba Contagem primeiro.');
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  return await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.9));
}

async function refreshAdminStatus() {
  try {
    const data = await responseJson(await fetch('/api/admin/status'));
    const quantities = Object.entries(data.quantity_alert_at || {}).map(([name, value]) => `${name}: ${value || 'desativado'}`).join(', ') || 'nenhum';
    const heights = Object.entries(data.max_layers_allowed || {}).map(([name, value]) => `${name}: ${value || 'desativado'}`).join(', ') || 'nenhum';
    const roi = data.roi || {x: 0, y: 0, width: 1, height: 1};
    const activeConfidence = data.confidence === null ? 'não aplicável' : `${Math.round(data.confidence * 100)}%`;
    const samplesByClass = Object.entries(data.sample_counts || {})
      .map(([name, counts]) => `${name}: ${counts.train} treino / ${counts.val} validação`)
      .join('\n') || 'nenhuma classe';
    document.getElementById('adminStatus').textContent =
      `Modelo ativo: ${data.active_model}\nConfiança: ${activeConfidence}\nEstado: ${data.state}\n${data.message}\nClasses: ${data.classes.join(', ') || 'nenhuma'}\nAmostras: ${data.samples}\n${samplesByClass}\nMínimo por classe: 4 treino / 1 validação\nDisparo por quantidade: ${quantities}\nAltura máxima: ${heights}\nÁrea: X ${(roi.x * 100).toFixed(1)}%, Y ${(roi.y * 100).toFixed(1)}%, L ${(roi.width * 100).toFixed(1)}%, A ${(roi.height * 100).toFixed(1)}%`;
  } catch (error) {
    document.getElementById('adminStatus').textContent = error.message;
  }
}

const validatorFields = ['min_area_ratio', 'min_fill_ratio', 'max_aspect_ratio',
  'duplicate_iou', 'containment_ratio', 'max_fragment_ratio'];
function populateValidator(values) {
  document.getElementById('validatorEnabled').checked = values.enabled;
  for (const name of validatorFields) {
    const scale = name === 'max_aspect_ratio' ? 1 : 100;
    document.getElementById(name).value = Number((values[name] * scale).toFixed(6));
  }
}
async function loadValidator() {
  try {
    const data = await responseJson(await fetch('/api/admin/instance-validator'));
    populateValidator(data.instance_validator);
    document.getElementById('validatorMessage').textContent = '';
  } catch (error) { document.getElementById('validatorMessage').textContent = error.message; }
}
document.getElementById('reloadValidator').addEventListener('click', loadValidator);
document.getElementById('validatorForm').addEventListener('submit', async event => {
  event.preventDefault();
  const values = {enabled: document.getElementById('validatorEnabled').checked};
  for (const name of validatorFields) {
    values[name] = Number(document.getElementById(name).value) / (name === 'max_aspect_ratio' ? 1 : 100);
  }
  try {
    const data = await responseJson(await fetch('/api/admin/instance-validator', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(values)
    }));
    populateValidator(data.instance_validator);
    document.getElementById('validatorMessage').textContent = data.message;
  } catch (error) { document.getElementById('validatorMessage').textContent = error.message; }
});

document.getElementById('saveRules').addEventListener('click', async () => {
  try {
    await responseJson(await fetch('/api/admin/rules', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        class_name: document.getElementById('limitClass').value,
        quantity_alert_at: Number(document.getElementById('quantityAlertAt').value),
        max_layers_allowed: Number(document.getElementById('maxLayersAllowed').value)
      })
    }));
    await refreshAdminStatus();
  } catch (error) { alert(error.message); }
});

document.getElementById('saveRoi').addEventListener('click', async () => {
  try {
    await responseJson(await fetch('/api/admin/roi', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        x: Number(document.getElementById('roiX').value) / 100,
        y: Number(document.getElementById('roiY').value) / 100,
        width: Number(document.getElementById('roiWidth').value) / 100,
        height: Number(document.getElementById('roiHeight').value) / 100
      })
    }));
    await refreshAdminStatus();
  } catch (error) { alert(error.message); }
});

const annotationCanvas = document.getElementById('annotationCanvas');
const annotationContext = annotationCanvas.getContext('2d');
const annotationStatus = document.getElementById('annotationStatus');
let annotationImage = null;
let annotationPolygons = [];
let annotationCurrent = [];
let annotationSource = null;

function renderAnnotations() {
  annotationContext.clearRect(0, 0, annotationCanvas.width, annotationCanvas.height);
  if (annotationImage) annotationContext.drawImage(annotationImage, 0, 0, annotationCanvas.width, annotationCanvas.height);
  for (const [idx, poly] of [...annotationPolygons, annotationCurrent].entries()) {
    if (!poly.length) continue;
    annotationContext.beginPath();
    annotationContext.moveTo(poly[0][0] * annotationCanvas.width, poly[0][1] * annotationCanvas.height);
    for (const point of poly.slice(1)) annotationContext.lineTo(point[0] * annotationCanvas.width, point[1] * annotationCanvas.height);
    if (idx < annotationPolygons.length) annotationContext.closePath();
    annotationContext.strokeStyle = '#facc15';
    annotationContext.fillStyle = 'rgba(250,204,21,0.14)';
    annotationContext.lineWidth = 3;
    if (idx < annotationPolygons.length) annotationContext.fill();
    annotationContext.stroke();
    for (const [x, y] of poly) {
      annotationContext.beginPath();
      annotationContext.arc(x * annotationCanvas.width, y * annotationCanvas.height, 4, 0, Math.PI * 2);
      annotationContext.fillStyle = '#22c55e'; annotationContext.fill();
    }
  }
  annotationStatus.textContent = annotationPolygons.length + ' sacos finalizados; ' + annotationCurrent.length + ' pontos no atual.';
}
async function loadAnnotation(blob) {
  if (!blob) throw new Error('Imagem não disponível.');
  const bitmap = await createImageBitmap(blob);
  if (annotationImage && annotationImage.close) annotationImage.close();
  annotationImage = bitmap;
  annotationCanvas.width = bitmap.width; annotationCanvas.height = bitmap.height;
  annotationSource = blob;
  annotationPolygons = []; annotationCurrent = [];
  renderAnnotations();
}
annotationCanvas.addEventListener('pointerdown', event => {
  if (!annotationImage) return;
  const rect = annotationCanvas.getBoundingClientRect();
  const x = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
  const y = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
  annotationCurrent.push([x, y]); renderAnnotations();
});
document.getElementById('finishPolygon').addEventListener('click', () => {
  if (annotationCurrent.length < 3) return alert('Marque pelo menos três pontos.');
  annotationPolygons.push(annotationCurrent);
  annotationCurrent = []; renderAnnotations();
});
document.getElementById('undoAnnotation').addEventListener('click', () => {
  if (annotationCurrent.length) annotationCurrent.pop();
  else annotationPolygons.pop();
  renderAnnotations();
});
async function saveAnnotatedSample() {
  if (annotationCurrent.length) throw new Error('Finalize o polígono em edição.');
  if (!annotationPolygons.length || !annotationSource) throw new Error('Marque e finalize ao menos um saco.');
  const name = document.getElementById('trainClass').value;
  const url = '/api/admin/sample?class_name=' + encodeURIComponent(name);
  await responseJson(await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': annotationSource.type || 'image/jpeg', 'X-Polygons': JSON.stringify(annotationPolygons) },
    body: annotationSource
  }));
  await refreshAdminStatus();
}
document.getElementById('captureSample').addEventListener('click', async () => {
  try {
    if (!annotationImage) {
      await loadAnnotation(await currentFrameBlob());
    } else {
      await saveAnnotatedSample();
      if (stream) await loadAnnotation(await currentFrameBlob());
    }
  } catch (error) { alert(error.message); }
});
document.getElementById('captureSample').textContent = 'Capturar imagem / Salvar anotada';
document.getElementById('trainingImages').addEventListener('change', async () => {
  try {
    const file = document.getElementById('trainingImages').files[0];
    if (file) await loadAnnotation(file);
  } catch (error) { alert(error.message); }
});
document.getElementById('uploadImages').addEventListener('click', async () => {
  try {
    await saveAnnotatedSample();
    annotationSource = null; annotationImage = null;
    annotationPolygons = []; annotationCurrent = []; renderAnnotations();
  } catch (error) { alert(error.message); }
});
document.getElementById('uploadImages').textContent = 'Salvar imagem anotada';

document.getElementById('startTraining').addEventListener('click', async () => {
  try {
    await responseJson(await fetch('/api/admin/train', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ epochs: Number(document.getElementById('epochs').value), confidence: Number(document.getElementById('trainConfidence').value) })
    }));
    await refreshAdminStatus();
  } catch (error) { alert(error.message); }
});

document.getElementById('importH5').addEventListener('click', async () => {
  try {
    const model = document.getElementById('h5Model').files[0];
    const labels = document.getElementById('h5Labels').files[0];
    if (!model || !labels) throw new Error('Selecione o .h5 e o labels.txt.');
    const form = new FormData();
    form.append('model', model); form.append('labels', labels);
    form.append('class_mode', document.getElementById('h5ClassMode').value);
    form.append('selected_classes', document.getElementById('h5Classes').value);
    form.append('confidence', document.getElementById('h5Confidence').value);
    await responseJson(await fetch('/api/admin/import-h5', { method: 'POST', body: form }));
    await refreshAdminStatus();
  } catch (error) { alert(error.message); }
});

setInterval(() => {
  if (!document.getElementById('adminPanel').classList.contains('hidden')) refreshAdminStatus();
}, 3000);
loadDetectionSettings();
</script>
</body>
</html>"""


def get_local_ip() -> str:
    """Descobre o IPv4 usado para alcançar a rede local, sem enviar dados."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("8.8.8.8", 80))
        return str(probe.getsockname()[0])
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"
    finally:
        probe.close()


def create_mobile_app(detector: Any, project_root: str | Path | None = None):
    """Cria o aplicativo web; ``detector`` pode ser substituído nos testes."""
    try:
        from flask import Flask, jsonify, request
    except ImportError as exc:
        raise RuntimeError(
            "Flask não está instalado. Execute: pip install -r requirements.txt"
        ) from exc

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 128 * 1024 * 1024
    manager = detector if isinstance(detector, DetectorManager) else DetectorManager(detector)
    from monitoring_config import MonitoringConfig
    from instance_validator import validate_instances
    from pile_analyzer import PileAnalyzer
    from alert_stabilizer import AlertStabilizer
    from training_admin import TrainingAdmin

    root = Path(project_root or Path(__file__).resolve().parent)
    admin = TrainingAdmin(root, manager)
    monitoring = MonitoringConfig(root / "config" / "monitoring.json")
    pile_analyzer = PileAnalyzer()
    stabilizer = AlertStabilizer()

    @app.get("/")
    def index():
        return MOBILE_PAGE

    @app.post("/api/frame")
    def process_frame():
        if not request.data or len(request.data) > 8 * 1024 * 1024:
            return jsonify(error="Quadro ausente ou maior que 8 MB."), 400
        encoded = np.frombuffer(request.data, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify(error="Imagem JPEG inválida."), 400

        validator_config = monitoring.validator_config()
        validation = validate_instances(
            monitoring.filter_detections(manager.detect(frame), frame.shape),
            frame.shape,
            validator_config,
            min_confidence=manager.confidence,
        )
        detections = validation.detections
        pile_analysis = pile_analyzer.analyze(detections)
        evaluation = stabilizer.update(monitoring.evaluate(detections, pile_analysis),
            source=(request.remote_addr, request.headers.get('X-Camera-Session', '')[:128]),
            context=(monitoring.rules_snapshot(), monitoring.roi_snapshot(), manager.description, manager.confidence, validator_config))
        return jsonify(
            count=len(detections),
            instance_validation=validation.diagnostics(),
            detections=[
                {
                    "class_name": item.class_name,
                    "confidence": round(float(item.confidence), 4),
                    "bbox": list(item.bbox),
                    "mask": item.mask,
                    **pile_analysis["assignments"].get(index, {}),
                }
                for index, item in enumerate(detections)
            ],
            pile_analysis=pile_analysis,
            roi=monitoring.roi_snapshot(),
            **evaluation,
        )

    @app.get("/api/admin/status")
    def admin_status():
        return jsonify(
            **admin.summary(),
            active_model=manager.description,
            instance_validator=monitoring.validator_config().snapshot(),
            thresholds=monitoring.snapshot(),
            **monitoring.rules_snapshot(),
            roi=monitoring.roi_snapshot(),
            confidence=manager.confidence,
        )

    @app.get("/api/detection/confidence")
    def detection_confidence():
        return jsonify(confidence=manager.confidence)

    @app.post("/api/detection/confidence")
    def update_detection_confidence():
        try:
            payload = request.get_json(silent=True) or {}
            confidence = manager.set_confidence(float(payload.get("confidence", 0)))
            return jsonify(message="Confiança atualizada.", confidence=confidence)
        except (ValueError, TypeError) as exc:
            return jsonify(error=str(exc)), 400

    @app.post("/api/admin/threshold")
    def admin_threshold():
        try:
            payload = request.get_json(silent=True) or {}
            monitoring.set_threshold(
                str(payload.get("class_name", "")), int(payload.get("limit", 0))
            )
            return jsonify(
                message="Limite salvo.", thresholds=monitoring.snapshot()
            )
        except (ValueError, TypeError) as exc:
            return jsonify(error=str(exc)), 400

    @app.post("/api/admin/rules")
    def admin_rules():
        try:
            payload = request.get_json(silent=True) or {}
            class_name = str(payload.get("class_name", ""))
            monitoring.set_quantity_alert_at(
                class_name, int(payload.get("quantity_alert_at", 0))
            )
            monitoring.set_max_layers(
                class_name, int(payload.get("max_layers_allowed", 0))
            )
            return jsonify(message="Regras salvas.", **monitoring.rules_snapshot())
        except (ValueError, TypeError) as exc:
            return jsonify(error=str(exc)), 400

    @app.get("/api/admin/instance-validator")
    def get_instance_validator():
        return jsonify(instance_validator=monitoring.validator_config().snapshot())

    @app.post("/api/admin/instance-validator")
    def set_instance_validator():
        try:
            values = request.get_json(silent=True)
            return jsonify(message="Validador salvo.",
                           instance_validator=monitoring.set_validator(values))
        except (ValueError, TypeError) as exc:
            return jsonify(error=str(exc)), 400
        except OSError:
            return jsonify(error="Não foi possível salvar a configuração."), 500

    @app.post("/api/admin/roi")
    def admin_roi():
        try:
            payload = request.get_json(silent=True) or {}
            roi = monitoring.set_roi(
                payload.get("x", 0), payload.get("y", 0),
                payload.get("width", 1), payload.get("height", 1),
            )
            return jsonify(message="Área de monitoramento salva.", roi=roi)
        except (ValueError, TypeError) as exc:
            return jsonify(error=str(exc)), 400

    @app.post("/api/admin/sample")
    def admin_sample():
        try:
            class_name = request.args.get("class_name", "")
            polygons = request.headers.get("X-Polygons", "")
            if len(polygons) > 120000:
                raise ValueError("Anotações muito extensas.")
            import json
            path = admin.save_sample(request.data, class_name, json.loads(polygons) if polygons else None)
            summary = admin.summary()
            summary["message"] = f"Amostra salva: {path.name}"
            return jsonify(**summary)
        except (ValueError, RuntimeError) as exc:
            return jsonify(error=str(exc)), 400

    @app.post("/api/admin/images")
    def admin_images():
        try:
            class_name = request.form.get("class_name", "")
            files = request.files.getlist("images")
            if not files:
                raise ValueError("Selecione ao menos uma imagem.")
            raise ValueError("Use o editor para desenhar os polígonos de cada saco antes de salvar.")
            return jsonify(message=f"{len(saved)} imagens adicionadas.", files=saved)
        except (ValueError, RuntimeError) as exc:
            return jsonify(error=str(exc)), 400

    @app.post("/api/admin/train")
    def admin_train():
        try:
            payload = request.get_json(silent=True) or {}
            admin.start_training(
                int(payload.get("epochs", 50)), float(payload.get("confidence", 0.35))
            )
            return jsonify(message="Treinamento iniciado em segundo plano."), 202
        except (ValueError, RuntimeError) as exc:
            return jsonify(error=str(exc)), 400

    @app.post("/api/admin/import-h5")
    def admin_import_h5():
        try:
            model_file = request.files.get("model")
            labels_file = request.files.get("labels")
            if model_file is None or not model_file.filename.lower().endswith(".h5"):
                raise ValueError("Selecione o arquivo .h5 exportado.")
            if labels_file is None:
                raise ValueError("Selecione também o labels.txt exportado.")
            mode = request.form.get("class_mode", "all")
            raw_classes = request.form.get("selected_classes", "")
            selected = None
            if mode == "custom":
                selected = [
                    item.strip()
                    for item in re.split(r"[,\n;]+", raw_classes)
                    if item.strip()
                ]
                if not selected:
                    raise ValueError("Digite ao menos uma classe do modelo.")
            result = admin.import_teachable_machine(
                model_file,
                labels_file,
                selected,
                float(request.form.get("confidence", 0.70)),
            )
            return jsonify(message="Modelo .h5 importado e ativado.", **result)
        except (ValueError, RuntimeError, OSError) as exc:
            return jsonify(error=str(exc)), 400

    return app


def run_mobile_server(
    model_path: str,
    classes: Sequence[int],
    confidence: float,
    mode: str,
    min_area: int,
    port: int = 5000,
) -> int:
    """Inicia o servidor HTTPS e mostra o endereço para o smartphone."""
    if not 1 <= port <= 65535:
        raise ValueError("--porta deve estar entre 1 e 65535.")
    if mode == "yolo":
        from detectors.yolo_segmentation import YOLOSegmentationTracker

        detector = YOLOSegmentationTracker(model_path, classes, confidence)
        manager = DetectorManager(detector, f"YOLO Segment: {model_path}")
    else:
        from detectors.opencv_tracker import OpenCVTracker

        detector = OpenCVTracker(min_area=min_area)
        manager = DetectorManager(detector, "OpenCV por movimento")

    app = create_mobile_app(manager)
    local_ip = get_local_ip()
    url = f"https://{local_ip}:{port}"
    print("\nInterface móvel disponível na rede local:")
    print(f"  {url}")
    print("Abra esse endereço no smartphone conectado ao mesmo Wi-Fi.")
    print("Aceite o aviso do certificado local e permita o uso da câmera.\n")
    app.run(
        host="0.0.0.0",
        port=port,
        threaded=True,
        use_reloader=False,
        ssl_context="adhoc",
    )
    return 0


if __name__ == "__main__":
    run_mobile_server("yolov8n-seg.pt", [0], 0.35, "yolo", 1200)
