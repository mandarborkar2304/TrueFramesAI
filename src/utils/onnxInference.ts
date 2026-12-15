import * as ort from 'onnxruntime-web/wasm';

export interface OnnxModelMetadata {
  model_version: string;
  backbone: string;
  input_size: [number, number];
  optimal_threshold: number;
  temperature: number;
}

export interface OnnxPredictionResult {
  probability: number;
  localizationUri: string;
  modalityGates: {
    semantic_rgb: number;
    noise_srm_bayar: number;
    frequency_ela_dct: number;
  };
  metadata: OnnxModelMetadata;
}

let sessionPromise: Promise<{
  session: ort.InferenceSession;
  metadata: OnnxModelMetadata;
} | null> | null = null;

function baseUrl(): string {
  const raw = import.meta.env.BASE_URL || '/';
  return raw.endsWith('/') ? raw : `${raw}/`;
}

export function getOnnxBundle(): Promise<{
  session: ort.InferenceSession;
  metadata: OnnxModelMetadata;
} | null> {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      try {
        const root = baseUrl();
        ort.env.wasm.wasmPaths = `${root}ort/`;
        ort.env.wasm.numThreads = 1;

        const metaRes = await fetch(`${root}models/model_metadata.json`);
        if (!metaRes.ok) return null;
        const metadata = (await metaRes.json()) as OnnxModelMetadata;

        const session = await ort.InferenceSession.create(`${root}models/trueframenet.onnx`, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });
        return { session, metadata };
      } catch {
        return null;
      }
    })();
  }
  return sessionPromise;
}

function encodeLocalizationHeatmap(
  probMap: Float32Array,
  mapW: number,
  mapH: number,
  outW: number,
  outH: number,
): string {
  const small = document.createElement('canvas');
  small.width = mapW;
  small.height = mapH;
  const sCtx = small.getContext('2d');
  if (!sCtx) return '';

  const imgData = sCtx.createImageData(mapW, mapH);
  const out = imgData.data;
  for (let i = 0; i < mapW * mapH; i++) {
    const v = Math.min(1, Math.max(0, probMap[i]));
    const r = Math.min(255, Math.round(Math.min(1, v * 2.0) * 255));
    const g = Math.min(255, Math.round(Math.max(0, 1 - Math.abs(v - 0.5) * 2) * v * 255));
    const b = Math.min(255, Math.round(Math.max(0, (1 - v) * 0.6) * 255));
    const p = i * 4;
    out[p] = r;
    out[p + 1] = g;
    out[p + 2] = b;
    out[p + 3] = 255;
  }
  sCtx.putImageData(imgData, 0, 0);

  const scaled = document.createElement('canvas');
  const maxDim = 640;
  const scale = Math.min(1, maxDim / Math.max(outW, outH, 1));
  scaled.width = Math.max(32, Math.round(outW * scale));
  scaled.height = Math.max(32, Math.round(outH * scale));
  const dCtx = scaled.getContext('2d');
  if (!dCtx) return small.toDataURL('image/png');
  dCtx.drawImage(small, 0, 0, scaled.width, scaled.height);
  return scaled.toDataURL('image/png');
}

function imageToResizedRgbData(img: HTMLImageElement, targetW: number, targetH: number): Uint8ClampedArray {
  const c = document.createElement('canvas');
  c.width = targetW;
  c.height = targetH;
  const ctx = c.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D unavailable.');
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, targetW, targetH);
  ctx.drawImage(img, 0, 0, targetW, targetH);
  return ctx.getImageData(0, 0, targetW, targetH).data;
}

export async function runOnnxTrueFrameNet(
  img: HTMLImageElement,
  origW: number,
  origH: number,
): Promise<OnnxPredictionResult | null> {
  const bundle = await getOnnxBundle();
  if (!bundle) return null;

  const { session, metadata } = bundle;
  const [h, w] = metadata.input_size || [224, 224];

  const rgbRgba = imageToResizedRgbData(img, w, h);

  // Re-encode resized RGB at JPEG Q90 to compute matching 224x224 ELA tensor
  const tmpCanvas = document.createElement('canvas');
  tmpCanvas.width = w;
  tmpCanvas.height = h;
  const tmpCtx = tmpCanvas.getContext('2d');
  if (!tmpCtx) return null;
  tmpCtx.fillStyle = '#ffffff';
  tmpCtx.fillRect(0, 0, w, h);
  tmpCtx.drawImage(img, 0, 0, w, h);

  const resavedImg = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('ELA recompression failed'));
    el.src = tmpCanvas.toDataURL('image/jpeg', 0.9);
  });
  const resavedRgba = imageToResizedRgbData(resavedImg, w, h);

  // Build 2x TTA batch [2, 3, H, W]: original + horizontally flipped
  const planeSize = h * w;
  const rgbData = new Float32Array(2 * 3 * planeSize);
  const elaData = new Float32Array(2 * 3 * planeSize);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const px = y * w + x;
      const flipPx = y * w + (w - 1 - x);
      const rgbaIdx = px * 4;

      for (let c = 0; c < 3; c++) {
        const rgbVal = rgbRgba[rgbaIdx + c] / 255.0;
        const elaVal = Math.min(
          1.0,
          (Math.abs(rgbRgba[rgbaIdx + c] - resavedRgba[rgbaIdx + c]) * 12.0) / 255.0,
        );
        // Sample 0 (original)
        rgbData[c * planeSize + px] = rgbVal;
        elaData[c * planeSize + px] = elaVal;
        // Sample 1 (horizontal flip)
        rgbData[3 * planeSize + c * planeSize + flipPx] = rgbVal;
        elaData[3 * planeSize + c * planeSize + flipPx] = elaVal;
      }
    }
  }

  const rgbTensor = new ort.Tensor('float32', rgbData, [2, 3, h, w]);
  const elaTensor = new ort.Tensor('float32', elaData, [2, 3, h, w]);

  const outputs = await session.run({ rgb: rgbTensor, ela: elaTensor });
  const probs = outputs.probability.data as Float32Array;
  const locMaps = outputs.localization_map.data as Float32Array;
  const gates = outputs.modality_gates.data as Float32Array;

  const avgProb = Math.min(0.999, Math.max(0.001, (probs[0] + probs[1]) / 2));

  // Un-flip sample 1 localization map and average
  const avgLoc = new Float32Array(planeSize);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx0 = y * w + x;
      const idx1 = planeSize + y * w + (w - 1 - x);
      avgLoc[idx0] = 0.5 * (locMaps[idx0] + locMaps[idx1]);
    }
  }

  const localizationUri = encodeLocalizationHeatmap(avgLoc, w, h, origW, origH);

  return {
    probability: avgProb,
    localizationUri,
    modalityGates: {
      semantic_rgb: Number(((gates[0] + gates[3]) / 2).toFixed(3)),
      noise_srm_bayar: Number(((gates[1] + gates[4]) / 2).toFixed(3)),
      frequency_ela_dct: Number(((gates[2] + gates[5]) / 2).toFixed(3)),
    },
    metadata,
  };
}
