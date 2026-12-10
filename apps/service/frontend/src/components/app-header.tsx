"use client";

import { Avatar, Flex, Text } from "@gravity-ui/uikit";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Fragment, useEffect, useState } from "react";

import { getObject, getVersion } from "@/lib/api";
import {
  COMPARE_ROUTE,
  NEW_VERSION_ROUTE,
  OBJECT_DETAIL_ROUTE,
  VERSION_DETAIL_ROUTE,
  normalizePath,
  objectHref,
} from "@/lib/routes";

/** Дефолтная фотография пользователя (mock) и её оффлайн-запас на случай недоступности сети. */
const AVATAR_URL = "https://i.pravatar.cc/150?img=13";
const AVATAR_FALLBACK =
  "data:image/svg+xml,%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%2064%2064'%3E%3Crect%20width='64'%20height='64'%20fill='%23e8eaed'/%3E%3Ccircle%20cx='32'%20cy='25'%20r='12'%20fill='%239aa4b1'/%3E%3Cpath%20d='M8%2062c0-13%2011-21%2024-21s24%208%2024%2021z'%20fill='%239aa4b1'/%3E%3C/svg%3E";

type Crumb = { label: string; href?: string };
type Names = { object?: string; objectId?: string; version?: string };

const OBJECT_DETAIL_PATH = normalizePath(OBJECT_DETAIL_ROUTE);
const NEW_VERSION_PATH = normalizePath(NEW_VERSION_ROUTE);
const VERSION_DETAIL_PATH = normalizePath(VERSION_DETAIL_ROUTE);
const COMPARE_PATH = normalizePath(COMPARE_ROUTE);

function buildCrumbs(pathname: string, names: Names): Crumb[] {
  const path = normalizePath(pathname);
  if (path === "/") {
    return [{ label: "Объекты" }];
  }
  if (path.startsWith("/objects")) {
    const crumbs: Crumb[] = [
      { label: "Объекты", href: "/" },
      {
        label: names.object ?? "Объект",
        href: names.objectId ? objectHref(names.objectId) : undefined,
      },
    ];
    if (path === NEW_VERSION_PATH) {
      crumbs.push({ label: "Новая версия" });
    } else if (path === VERSION_DETAIL_PATH) {
      crumbs.push({ label: names.version ?? "Версия" });
    } else if (path === COMPARE_PATH) {
      crumbs.push({ label: "Сравнение версий" });
    }
    return crumbs;
  }
  if (path.startsWith("/models")) {
    return [{ label: "Модели" }];
  }
  if (path.startsWith("/journals")) {
    return [{ label: "Журнал" }];
  }
  return [{ label: "Объекты", href: "/" }];
}

export function AppHeader() {
  const pathname = usePathname();
  const [loaded, setLoaded] = useState<{ pathname: string; names: Names }>({
    pathname,
    names: {},
  });
  const names = loaded.pathname === pathname ? loaded.names : {};
  const crumbs = buildCrumbs(pathname, names);

  useEffect(() => {
    const path = normalizePath(pathname);
    const search = new URLSearchParams(window.location.search);
    const objectId =
      path === OBJECT_DETAIL_PATH
        ? search.get("id")
        : path === NEW_VERSION_PATH
          ? search.get("object")
          : null;
    const versionId = path === VERSION_DETAIL_PATH ? search.get("id") : null;
    let active = true;

    const apply = (patch: Names) => {
      if (!active) {
        return;
      }
      setLoaded((current) => ({
        pathname,
        names: { ...(current.pathname === pathname ? current.names : {}), ...patch },
      }));
    };

    if (objectId) {
      getObject(objectId)
        .then((object) => apply({ objectId, object: object.name }))
        .catch(() => undefined);
    } else if (versionId) {
      getVersion(versionId)
        .then((version) =>
          apply({
            objectId: version.object_id,
            object: version.object.name,
            version: version.label,
          }),
        )
        .catch(() => undefined);
    } else if (path === COMPARE_PATH) {
      const fromId = search.get("from");
      const toId = search.get("to");
      if (fromId && toId) {
        Promise.all([getVersion(fromId), getVersion(toId)])
          .then(([from, to]) =>
            apply({
              objectId: to.object_id,
              object: to.object.name,
              version: `${from.label} → ${to.label}`,
            }),
          )
          .catch(() => undefined);
      }
    }

    return () => {
      active = false;
    };
  }, [pathname]);

  return (
    <header className="app-header">
      <div className="app-header__brand">
        <span className="brand-mark">СВЧ</span>
        <Flex className="app-header__brand-text" direction="column">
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
