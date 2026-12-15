import { cpSync, existsSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const rootDir = join(dirname(fileURLToPath(import.meta.url)), '..');
const srcDir = join(rootDir, 'node_modules', 'onnxruntime-web', 'dist');
const dstDir = join(rootDir, 'public', 'ort');

const files = [
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.mjs',
];

mkdirSync(dstDir, { recursive: true });
for (const file of files) {
  const from = join(srcDir, file);
  if (existsSync(from)) {
    cpSync(from, join(dstDir, file));
  }
}
