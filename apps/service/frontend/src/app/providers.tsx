"use client";

import { Provider } from "@gravity-ui/uikit";
import type { ReactNode } from "react";

export function Providers({ children }: { children: ReactNode }) {
  return (
    <Provider theme="light" lang="ru">
      {children}
    </Provider>
  );
}
