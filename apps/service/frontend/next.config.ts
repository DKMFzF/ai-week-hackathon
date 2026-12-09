import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Статический экспорт: next build создаёт каталог out/ без Node.js-сервера.
  // cacheComponents и partialPrefetching несовместимы с output: "export".
  output: "export",
  trailingSlash: true,
  images: {
    unoptimized: true,
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
