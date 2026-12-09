import type { ReactNode } from "react";

import { AppHeader } from "@/components/app-header";
import { AppSidebar } from "@/components/app-sidebar";

export default function AppLayout({ children }: { children: ReactNode }) {
  return (
    <div className="app-shell">
      <AppHeader />
      <div className="app-body">
        <AppSidebar />
        <main className="app-main">{children}</main>
      </div>
    </div>
  );
}
