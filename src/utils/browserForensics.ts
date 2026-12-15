import type { AnalysisResponse } from '../types/analysis';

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

function encodeCanvasAsJpegImage(canvas: HTMLCanvasElement, quality: number): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const dataUrl = canvas.toDataURL('image/jpeg', quality);
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to recompress image for ELA.'));
    img.src = dataUrl;
  });
}

/**
 * Real client-side Canvas Error Level Analysis & 8x8 block/noise forensics fallback.
 * Used when the Django backend API is unreachable (e.g., static GitHub Pages preview).
 */
export async function analyzeImageInBrowser(file: File): Promise<AnalysisResponse> {
  const img = await loadImageElement(file);
  const origWidth = img.naturalWidth || img.width;
  const origHeight = img.naturalHeight || img.height;

  // Cap analysis canvas dimension to 640px for responsive in-browser pixel math.
  const maxDim = 640;
  const scaleFactor = Math.min(1, maxDim / Math.max(origWidth, origHeight, 1));
  const w = Math.max(32, Math.round(origWidth * scaleFactor));
  const h = Math.max(32, Math.round(origHeight * scaleFactor));

  const origCanvas = document.createElement('canvas');
  origCanvas.width = w;
  origCanvas.height = h;
  const origCtx = origCanvas.getContext('2d');
  if (!origCtx) {
    throw new Error('Canvas 2D context unavailable.');
  }
  origCtx.fillStyle = '#ffffff';
  origCtx.fillRect(0, 0, w, h);
  origCtx.drawImage(img, 0, 0, w, h);

  const origPixels = origCtx.getImageData(0, 0, w, h).data;
  const resavedImg = await encodeCanvasAsJpegImage(origCanvas, 0.9);

  const elaCanvas = document.createElement('canvas');
  elaCanvas.width = w;
  elaCanvas.height = h;
  const elaCtx = elaCanvas.getContext('2d');
  if (!elaCtx) {
    throw new Error('Canvas 2D context unavailable.');
  }
  elaCtx.drawImage(resavedImg, 0, 0, w, h);
  const resavedPixels = elaCtx.getImageData(0, 0, w, h).data;

  const heatmapImgData = elaCtx.createImageData(w, h);
  const heatmapOut = heatmapImgData.data;

  const totalPixels = w * h;
  const maxChannelDiffs = new Float32Array(totalPixels);
  const gray = new Float32Array(totalPixels);

  const gridSums = new Float64Array(16);
  const gridCounts = new Uint32Array(16);

  let diffSum = 0;
  let highErrCount = 0;

  for (let y = 0; y < h; y++) {
    const gy = Math.min(3, Math.floor((y * 4) / h));
    for (let x = 0; x < w; x++) {
      const p = y * w + x;
      const idx = p * 4;
      const dr = Math.abs(origPixels[idx] - resavedPixels[idx]);
      const dg = Math.abs(origPixels[idx + 1] - resavedPixels[idx + 1]);
      const db = Math.abs(origPixels[idx + 2] - resavedPixels[idx + 2]);

      const maxDiff = Math.max(dr, dg, db);
      maxChannelDiffs[p] = maxDiff;
      diffSum += maxDiff;
      if (maxDiff > 15) highErrCount++;

      const gx = Math.min(3, Math.floor((x * 4) / w));
      const gIdx = gy * 4 + gx;
      gridSums[gIdx] += maxDiff;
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

  const elaMean = diffSum / totalPixels;
  let sqDiffSum = 0;
  for (let i = 0; i < totalPixels; i++) {
    const d = maxChannelDiffs[i] - elaMean;
    sqDiffSum += d * d;
  }
  const elaStd = Math.sqrt(sqDiffSum / totalPixels);

  const sortedDiffs = Float32Array.from(maxChannelDiffs).sort();
  const elaP95 = sortedDiffs[Math.min(totalPixels - 1, Math.floor(totalPixels * 0.95))];
  const highErrorRatio = highErrCount / totalPixels;

  const gridMeans: number[] = [];
  for (let i = 0; i < 16; i++) {
    if (gridCounts[i] > 0) gridMeans.push(gridSums[i] / gridCounts[i]);
  }
  const gridAvg = gridMeans.reduce((a, b) => a + b, 0) / Math.max(1, gridMeans.length);
  const gridVar =
    gridMeans.reduce((acc, val) => acc + (val - gridAvg) ** 2, 0) / Math.max(1, gridMeans.length);
  const spatialCv = Math.sqrt(gridVar) / (gridAvg + 1e-5);

  const elaScore = Math.min(
    100,
    Math.max(0, spatialCv * 44 + highErrorRatio * 210 + Math.max(0, elaP95 - 12) * 1.4),
  );

  // 8x8 JPEG block boundary vs interior gradients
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

  // Local Laplacian noise variance across 4x4 grid
  const patchSums = new Float64Array(16);
  const patchSqSums = new Float64Array(16);
  const patchCounts = new Uint32Array(16);
  for (let y = 1; y < h - 1; y++) {
    const gy = Math.min(3, Math.floor((y * 4) / h));
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      const lap =
        4 * gray[p] - gray[p - w] - gray[p + w] - gray[p - 1] - gray[p + 1];
      const gx = Math.min(3, Math.floor((x * 4) / w));
      const gIdx = gy * 4 + gx;
      patchSums[gIdx] += lap;
      patchSqSums[gIdx] += lap * lap;
      patchCounts[gIdx]++;
    }
  }

  const patchVars: number[] = [];
  for (let i = 0; i < 16; i++) {
    if (patchCounts[i] > 0) {
      const m = patchSums[i] / patchCounts[i];
      patchVars.push(Math.max(0, patchSqSums[i] / patchCounts[i] - m * m));
    }
  }
  const sortedVars = [...patchVars].sort((a, b) => a - b);
  const medianVar = sortedVars[Math.floor(sortedVars.length / 2)] || 0;
  const meanVar = patchVars.reduce((a, b) => a + b, 0) / Math.max(1, patchVars.length);
  const varStd = Math.sqrt(
    patchVars.reduce((acc, v) => acc + (v - meanVar) ** 2, 0) / Math.max(1, patchVars.length),
  );
  const noiseCv = varStd / (medianVar + 1e-4);
  const suspiciousRegions = patchVars.filter((v) => v > medianVar * 2.5 + 1e-3).length;
  const noiseScore = Math.min(100, Math.max(0, noiseCv * 26 + suspiciousRegions * 6));

  const forensicProb = Math.min(
    0.99,
    Math.max(
      0.01,
      0.5 * (elaScore / 100) + 0.25 * (blockScore / 100) + 0.25 * (noiseScore / 100),
    ),
  );
  const isForged = forensicProb >= 0.5;
  const confidence = (isForged ? forensicProb : 1 - forensicProb) * 100;

  const format = (file.type.split('/')[1] || 'IMAGE').toUpperCase();

  return {
    id: null,
    persisted: false,
    filename: file.name,
    created_at: null,
    image_url: null,
    is_forged: isForged,
    confidence: Number(confidence.toFixed(2)),
    forgery_probability: Number((forensicProb * 100).toFixed(2)),
    analysis_mode: 'forensics_heuristic',
    model_version: 'browser-forensics-v1',
    cnn_available: false,
    cnn_score: null,
    image_metadata: {
      width: origWidth,
      height: origHeight,
      format,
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
      'Backend API unreachable; executed real client-side Canvas ELA (Q90), 8×8 block, and Laplacian noise forensics in your browser.',
      elaScore >= 55
        ? 'Elevated localized JPEG error-level differences observed.'
        : 'JPEG error levels appear relatively uniform across regions.',
      ...(suspiciousRegions >= 3
        ? [`${suspiciousRegions} of 16 regions exhibit divergent local noise variance.`]
        : []),
    ],
  };
}
