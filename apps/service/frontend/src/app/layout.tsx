import type { Metadata } from "next";

import "@gravity-ui/uikit/styles/fonts.css";
import "@gravity-ui/uikit/styles/styles.css";
import "./globals.css";

import { Providers } from "./providers";

export const metadata: Metadata = {
  title: "Платформа СВЧ — кейс 02",
  description:
    "Извлечение эквивалентных параметров СВЧ-фильтра: матрица связи, добротность и проверки качества.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="ru">
      <body className="g-root g-root_theme_light">
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
