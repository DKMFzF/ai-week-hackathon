"use client";

import { Avatar, Flex, Text } from "@gravity-ui/uikit";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Fragment } from "react";

import { getObject } from "@/lib/mock";

/** Дефолтная фотография пользователя (mock) и её оффлайн-запас на случай недоступности сети. */
const AVATAR_URL = "https://i.pravatar.cc/150?img=13";
const AVATAR_FALLBACK =
  "data:image/svg+xml,%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%2064%2064'%3E%3Crect%20width='64'%20height='64'%20fill='%23e8eaed'/%3E%3Ccircle%20cx='32'%20cy='25'%20r='12'%20fill='%239aa4b1'/%3E%3Cpath%20d='M8%2062c0-13%2011-21%2024-21s24%208%2024%2021z'%20fill='%239aa4b1'/%3E%3C/svg%3E";

type Crumb = { label: string; href?: string };

function buildCrumbs(pathname: string): Crumb[] {
  if (pathname === "/") {
    return [{ label: "Объекты" }];
  }
  if (pathname.startsWith("/objects/")) {
    const segments = pathname.split("/").filter(Boolean);
    const id = segments[1] ?? "";
    const object = getObject(id);
    const crumbs: Crumb[] = [
      { label: "Объекты", href: "/" },
      { label: object?.title ?? "Объект", href: `/objects/${id}` },
    ];
    if (segments[2] === "versions" && segments[3]) {
      if (segments[3] === "new") {
        crumbs.push({ label: "Новая версия" });
      } else {
        const version = object?.versions.find((item) => item.id === segments[3]);
        crumbs.push({ label: version?.label ?? "Версия" });
      }
    } else if (segments[2] === "compare" && segments[3] && segments[4]) {
      const from = object?.versions.find((item) => item.id === segments[3]);
      const to = object?.versions.find((item) => item.id === segments[4]);
      crumbs.push({ label: `${from?.label ?? "Версия"} → ${to?.label ?? "Версия"}` });
    }
    return crumbs;
  }
  if (pathname.startsWith("/models")) {
    return [{ label: "Модели" }];
  }
  if (pathname.startsWith("/journals")) {
    return [{ label: "Журнал" }];
  }
  return [{ label: "Объекты", href: "/" }];
}

export function AppHeader() {
  const pathname = usePathname();
  const crumbs = buildCrumbs(pathname);

  return (
    <header className="app-header">
      <div className="app-header__brand">
        <span className="brand-mark">СВЧ</span>
        <Flex direction="column">
          <Text variant="subheader-1">Платформа СВЧ</Text>
        </Flex>
      </div>

      <nav className="app-breadcrumbs" aria-label="Хлебные крошки">
        {crumbs.map((crumb, index) => (
          <Fragment key={`${crumb.label}-${index}`}>
            {index > 0 && (
              <span className="app-breadcrumbs__sep" aria-hidden>
                /
              </span>
            )}
            {crumb.href ? (
              <Link className="app-breadcrumbs__link" href={crumb.href}>
                {crumb.label}
              </Link>
            ) : (
              <span className="app-breadcrumbs__current" aria-current="page">
                {crumb.label}
              </span>
            )}
          </Fragment>
        ))}
      </nav>

      <Avatar
        className="app-header__avatar"
        imgUrl={AVATAR_URL}
        fallbackImgUrl={AVATAR_FALLBACK}
        size="m"
        shape="circle"
        title="Инженер · пользователь"
        aria-label="Пользователь"
      />
    </header>
  );
}
