import * as path from 'path';
import { fileURLToPath } from 'url';
import { defineConfig } from 'vitest/config';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  resolve: {
    alias: {
      '@wshard/core': path.resolve(__dirname, '../js/src/index.ts'),
      '@bokuweb/zstd-wasm': path.resolve(__dirname, 'node_modules/@bokuweb/zstd-wasm'),
      'xxhash-wasm': path.resolve(__dirname, 'node_modules/xxhash-wasm'),
    },
  },
  test: {
    include: ['tests/**/*.test.ts'],
  },
});
