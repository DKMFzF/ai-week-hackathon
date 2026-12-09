import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Платформа СВЧ — кейс 02",
  description:
    "Извлечение эквивалентных параметров СВЧ-фильтра: матрица связи, добротность и проверки качества.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="ru">
      <body className="antialiased">{children}</body>
    </html>
  );
}
