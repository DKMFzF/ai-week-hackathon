/**
 * Маршруты приложения для статического экспорта (S3).
 *
 * `output: "export"` требует, чтобы все параметры динамических сегментов были
 * известны на этапе сборки, а объекты и версии создаются в рантайме. Поэтому
 * идентификаторы передаются query-параметрами, а сами маршруты остаются
 * статическими страницами.
 */

export const OBJECT_DETAIL_ROUTE = "/objects/detail/";
export const NEW_VERSION_ROUTE = "/objects/version/new/";
export const VERSION_DETAIL_ROUTE = "/objects/version/";
export const COMPARE_ROUTE = "/objects/compare/";

/** Страница объекта: `/objects/detail/?id=<objectId>`. */
export function objectHref(objectId: string): string {
  return `${OBJECT_DETAIL_ROUTE}?id=${encodeURIComponent(objectId)}`;
}

/** Форма создания версии: `/objects/version/new/?object=<objectId>`. */
export function newVersionHref(objectId: string, method?: string): string {
  const query = new URLSearchParams({ object: objectId });
  if (method) query.set("method", method);
  return `${NEW_VERSION_ROUTE}?${query.toString()}`;
}

/** Страница анализа версии: `/objects/version/?id=<versionId>`. */
export function versionHref(versionId: string): string {
  return `${VERSION_DETAIL_ROUTE}?id=${encodeURIComponent(versionId)}`;
}

/** Сравнение версий: `/objects/compare/?from=<id>&to=<id>`. */
export function compareHref(fromId: string, toId: string): string {
  return `${COMPARE_ROUTE}?from=${encodeURIComponent(fromId)}&to=${encodeURIComponent(toId)}`;
}

/**
 * Приводит путь из `usePathname()` к виду без завершающего слэша,
 * чтобы константы выше можно было сравнивать напрямую.
 */
export function normalizePath(pathname: string): string {
  const normalized = pathname.replace(/\/+$/, "");
  return normalized === "" ? "/" : normalized;
}
