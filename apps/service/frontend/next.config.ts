import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Динамические маршруты объектов и версий создаются во время выполнения,
  // поэтому приложение работает как обычный Next.js-сервер, а не static export.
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
