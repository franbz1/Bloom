import { fileURLToPath } from "url";
import { dirname } from "path";

const __dirname = dirname(fileURLToPath(import.meta.url));

/** @type {import('next').NextConfig} */
const nextConfig = {
  // Self-contained server bundle for Docker (`node server.js`).
  output: "standalone",
  // Pin the workspace root to this folder; a parent dir (the user's home) also
  // has a pnpm lockfile, which would otherwise be inferred as the root.
  outputFileTracingRoot: __dirname,
  experimental: {
    serverActions: {
      bodySizeLimit: "10mb",
    },
  },
};

export default nextConfig;
