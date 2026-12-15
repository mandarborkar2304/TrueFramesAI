import type { AnalysisResponse } from '../types/analysis';
import { runOnnxTrueFrameNet } from './onnxInference';

function loadImageElement(file: File): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Could not decode image in browser.'));
    };
    img.src = url;
  });
}

function recompressJpeg(canvas: HTMLCanvasElement, quality: number): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to recompress image for ELA.'));
    img.src = canvas.toDataURL('image/jpeg', quality);
  });
}

/** Generate a clean authentic or spliced sample File for quick interactive testing. */
export async function createSyntheticSampleFile(kind: 'authentic' | 'spliced'): Promise<File> {
  const w = 320;
  const h = 240;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D unavailable.');

  const grad = ctx.createLinearGradient(0, 0, w, h);
  grad.addColorStop(0, '#e8eef5');
  grad.addColorStop(1, '#c5d3e3');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = '#334155';
  ctx.beginPath();
  ctx.arc(96, 120, 44, 0, Math.PI * 2);
  ctx.fill();

  const baseJpeg = await recompressJpeg(canvas, 0.85);
  ctx.drawImage(baseJpeg, 0, 0);

  if (kind === 'spliced') {
    const patch = document.createElement('canvas');
    patch.width = 96;
    patch.height = 96;
    const pCtx = patch.getContext('2d');
    if (pCtx) {
      pCtx.fillStyle = '#1a73e8';
      pCtx.fillRect(0, 0, 96, 96);
      for (let y = 0; y < 96; y += 6) {
        pCtx.fillStyle = y % 12 === 0 ? '#ffffff' : '#0f172a';
        pCtx.fillRect(10, y, 76, 3);
      }
      ctx.drawImage(patch, 180, 72);
    }
  }

  const blob = await new Promise<Blob>((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('Blob failed'))), 'image/jpeg', 0.96),
  );
  return new File([blob], `sample_${kind}.jpg`, { type: 'image/jpeg' });
}

/**
 * Client-side forensic engine: executes signal-level ELA + 8x8 block/noise forensics
 * and runs the exported PyTorch -> ONNX TrueFrameNet model in-browser when available.
 */
export async function analyzeImageInBrowser(file: File): Promise<AnalysisResponse> {
  const img = await loadImageElement(file);
  const origWidth = img.naturalWidth || img.width;
  const origHeight = img.naturalHeight || img.height;

  const scaleFactor = Math.min(1, 640 / Math.max(origWidth, origHeight, 1));
  const w = Math.max(32, Math.round(origWidth * scaleFactor));
  const h = Math.max(32, Math.round(origHeight * scaleFactor));

  const origCanvas = document.createElement('canvas');
  origCanvas.width = w;
  origCanvas.height = h;
  const origCtx = origCanvas.getContext('2d');
  if (!origCtx) throw new Error('Canvas 2D context unavailable.');
  origCtx.fillStyle = '#ffffff';
  origCtx.fillRect(0, 0, w, h);
  origCtx.drawImage(img, 0, 0, w, h);

  const origPixels = origCtx.getImageData(0, 0, w, h).data;
  const resavedImg = await recompressJpeg(origCanvas, 0.9);

  const elaCanvas = document.createElement('canvas');
  elaCanvas.width = w;
  elaCanvas.height = h;
  const elaCtx = elaCanvas.getContext('2d');
  if (!elaCtx) throw new Error('Canvas 2D context unavailable.');
  elaCtx.drawImage(resavedImg, 0, 0, w, h);
  const resavedPixels = elaCtx.getImageData(0, 0, w, h).data;

  const heatmapImgData = elaCtx.createImageData(w, h);
  const heatmapOut = heatmapImgData.data;

  const n = w * h;
  const maxDiffs = new Float32Array(n);
  const gray = new Float32Array(n);
  const gridSums = new Float64Array(16);
  const gridCounts = new Uint32Array(16);
  let diffSum = 0;
  let highErr = 0;

  for (let y = 0; y < h; y++) {
    const gy = Math.min(3, Math.floor((y * 4) / h));
    for (let x = 0; x < w; x++) {
      const p = y * w + x;
      const idx = p * 4;
      const dr = Math.abs(origPixels[idx] - resavedPixels[idx]);
      const dg = Math.abs(origPixels[idx + 1] - resavedPixels[idx + 1]);
      const db = Math.abs(origPixels[idx + 2] - resavedPixels[idx + 2]);
      const md = Math.max(dr, dg, db);
      maxDiffs[p] = md;
      diffSum += md;
      if (md > 15) highErr++;

      const gIdx = gy * 4 + Math.min(3, Math.floor((x * 4) / w));
      gridSums[gIdx] += md;
      gridCounts[gIdx]++;
      gray[p] = 0.299 * origPixels[idx] + 0.587 * origPixels[idx + 1] + 0.114 * origPixels[idx + 2];

      heatmapOut[idx] = Math.min(255, dr * 12);
      heatmapOut[idx + 1] = Math.min(255, dg * 12);
      heatmapOut[idx + 2] = Math.min(255, db * 12);
      heatmapOut[idx + 3] = 255;
    }
  }

  elaCtx.putImageData(heatmapImgData, 0, 0);
  const heatmapDataUri = elaCanvas.toDataURL('image/png');

  const elaMean = diffSum / n;
  let sqSum = 0;
  for (let i = 0; i < n; i++) sqSum += (maxDiffs[i] - elaMean) ** 2;
  const elaStd = Math.sqrt(sqSum / n);
  const elaP95 = Float32Array.from(maxDiffs).sort()[Math.min(n - 1, Math.floor(n * 0.95))];
  const highErrorRatio = highErr / n;

  const gridMeans = Array.from({ length: 16 }, (_, i) =>
    gridCounts[i] ? gridSums[i] / gridCounts[i] : 0,
  );
  const gridAvg = gridMeans.reduce((a, b) => a + b, 0) / 16;
  const spatialCv =
    Math.sqrt(gridMeans.reduce((a, v) => a + (v - gridAvg) ** 2, 0) / 16) / (gridAvg + 1e-5);

  const elaScore = Math.min(
    100,
    Math.max(0, spatialCv * 44 + highErrorRatio * 210 + Math.max(0, elaP95 - 12) * 1.4),
  );

  let xbSum = 0;
  let xbCnt = 0;
  let xiSum = 0;
  let xiCnt = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w - 1; x++) {
      const grad = Math.abs(gray[y * w + x + 1] - gray[y * w + x]);
      if ((x + 1) % 8 === 0) {
        xbSum += grad;
        xbCnt++;
      } else {
        xiSum += grad;
        xiCnt++;
      }
    }
  }
  const boundaryRatio = xbSum / Math.max(1, xbCnt) / (xiSum / Math.max(1, xiCnt) + 1e-4);
  const blockScore = Math.min(100, Math.max(0, (boundaryRatio - 1) * 120));

  const pSums = new Float64Array(16);
  const pSq = new Float64Array(16);
  const pCnt = new Uint32Array(16);
  for (let y = 1; y < h - 1; y++) {
    const gy = Math.min(3, Math.floor((y * 4) / h));
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      const lap = 4 * gray[p] - gray[p - w] - gray[p + w] - gray[p - 1] - gray[p + 1];
      const gIdx = gy * 4 + Math.min(3, Math.floor((x * 4) / w));
      pSums[gIdx] += lap;
      pSq[gIdx] += lap * lap;
      pCnt[gIdx]++;
    }
  }
  const pVars = Array.from({ length: 16 }, (_, i) => {
    if (!pCnt[i]) return 0;
    const m = pSums[i] / pCnt[i];
    return Math.max(0, pSq[i] / pCnt[i] - m * m);
  });
  const medianVar = [...pVars].sort((a, b) => a - b)[8] || 0;
  const meanVar = pVars.reduce((a, b) => a + b, 0) / 16;
  const noiseCv = Math.sqrt(pVars.reduce((a, v) => a + (v - meanVar) ** 2, 0) / 16) / (medianVar + 1e-4);
  const suspiciousRegions = pVars.filter((v) => v > medianVar * 2.5 + 1e-3).length;
  const noiseScore = Math.min(100, Math.max(0, noiseCv * 26 + suspiciousRegions * 6));

  const forensicProb = Math.min(
    0.99,
    Math.max(0.01, 0.5 * (elaScore / 100) + 0.25 * (blockScore / 100) + 0.25 * (noiseScore / 100)),
  );

  const onnxOut = await runOnnxTrueFrameNet(img, origWidth, origHeight);

  const combinedProb = onnxOut
    ? Math.min(0.99, Math.max(0.01, 0.75 * onnxOut.probability + 0.25 * forensicProb))
    : forensicProb;
  const threshold = onnxOut ? onnxOut.metadata.optimal_threshold : 0.5;
  const isForged = combinedProb >= threshold;
  const confidence = (isForged ? combinedProb : 1 - combinedProb) * 100;

  return {
    id: null,
    persisted: false,
    filename: file.name,
    created_at: null,
    image_url: null,
    is_forged: isForged,
    confidence: Number(confidence.toFixed(2)),
    forgery_probability: Number((combinedProb * 100).toFixed(2)),
    analysis_mode: onnxOut ? 'trained_cnn+forensics' : 'forensics_heuristic',
    model_version: onnxOut ? `${onnxOut.metadata.model_version} (ONNX Web)` : 'browser-forensics-v1',
    cnn_available: Boolean(onnxOut),
    cnn_score: onnxOut ? Number((onnxOut.probability * 100).toFixed(2)) : null,
    localization_map_uri: onnxOut ? onnxOut.localizationUri : null,
    modality_gates: onnxOut ? onnxOut.modalityGates : null,
    image_metadata: {
      width: origWidth,
      height: origHeight,
      format: (file.type.split('/')[1] || 'IMAGE').toUpperCase(),
    },
    ela: {
      score: Number(elaScore.toFixed(2)),
      mean_error: Number(elaMean.toFixed(3)),
      std_error: Number(elaStd.toFixed(3)),
      p95_error: Number(elaP95.toFixed(3)),
      high_error_ratio: Number((highErrorRatio * 100).toFixed(2)),
      spatial_cv: Number(spatialCv.toFixed(3)),
      scale_ratio: 1,
      heatmap_data_uri: heatmapDataUri,
    },
    block_noise: {
      block_score: Number(blockScore.toFixed(2)),
      block_grid_cv: Number(spatialCv.toFixed(3)),
      noise_score: Number(noiseScore.toFixed(2)),
      noise_cv: Number(noiseCv.toFixed(3)),
      cfa_score: 0,
      suspicious_regions: suspiciousRegions,
    },
    findings: [
      onnxOut
        ? `Executed PyTorch TrueFrameNet (${onnxOut.metadata.backbone}) in browser via ONNX Web + 2× TTA alongside signal forensics.`
        : 'Executed client-side Canvas ELA (Q90), 8×8 macroblock, and Laplacian noise forensics.',
      elaScore >= 55
        ? 'Localized JPEG recompression residual variance exceeds baseline threshold.'
        : 'JPEG recompression error levels appear spatially uniform.',
      ...(suspiciousRegions >= 3
        ? [`${suspiciousRegions}/16 spatial patches show divergent Laplacian noise variance.`]
        : []),
    ],
  };
}
