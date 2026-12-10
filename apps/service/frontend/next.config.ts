import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Фронтенд публикуется как статика в Yandex Object Storage (S3),
  // поэтому собираем полностью статический экспорт в out/.
  // Динамических сегментов в маршрутах нет: идентификаторы объектов и версий
  // передаются query-параметрами, иначе static export не сможет их сгенерировать.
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
