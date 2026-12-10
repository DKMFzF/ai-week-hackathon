"use client";

import { Books, Boxes3, ChevronLeft, ChevronRight, Cpu } from "@gravity-ui/icons";
import { Icon, type IconData } from "@gravity-ui/uikit";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";

type NavItem = {
  href: string;
  label: string;
  icon: IconData;
  /** Префиксы пути, при которых пункт считается активным. */
  matches: string[];
};

const NAV_ITEMS: NavItem[] = [
  { href: "/", label: "Объекты", icon: Boxes3, matches: ["/", "/objects"] },
  { href: "/models", label: "Модели", icon: Cpu, matches: ["/models"] },
  { href: "/journals", label: "Журналы", icon: Books, matches: ["/journals"] },
];

function isActive(pathname: string, item: NavItem): boolean {
  return item.matches.some((prefix) =>
    prefix === "/" ? pathname === "/" : pathname === prefix || pathname.startsWith(`${prefix}/`),
  );
}

export function AppSidebar() {
  const pathname = usePathname();
  const [collapsed, setCollapsed] = useState(false);

  return (
    <aside className={collapsed ? "app-sidebar app-sidebar_collapsed" : "app-sidebar"}>
      <nav className="app-sidebar__nav">
        {NAV_ITEMS.map((item) => {
          const active = isActive(pathname, item);
          return (
            <Link
              key={item.href}
              href={item.href}
              className={active ? "app-sidebar__link app-sidebar__link_active" : "app-sidebar__link"}
              aria-current={active ? "page" : undefined}
              title={collapsed ? item.label : undefined}
            >
              <Icon data={item.icon} size={16} />
              {/* Подпись всегда в разметке: на мобильных навигация снизу показывает её
                  даже в свёрнутом состоянии, скрывает только CSS. */}
              <span className="app-sidebar__label">{item.label}</span>
            </Link>
          );
        })}
      </nav>

      <button
        type="button"
        className="app-sidebar__toggle"
        onClick={() => setCollapsed((value) => !value)}
        aria-label={collapsed ? "Показать панель" : "Скрыть панель"}
        aria-pressed={collapsed}
      >
        <Icon data={collapsed ? ChevronRight : ChevronLeft} size={16} />
      </button>
    </aside>
  );
}
