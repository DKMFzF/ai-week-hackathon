import { redirect } from "next/navigation";

/** Старый маршрут создания объекта: теперь используется модальное окно. */
export default function LegacyNewObjectPage() {
  redirect("/");
}
