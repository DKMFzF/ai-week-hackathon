"use client";

import { Flex, Label, Select, Text } from "@gravity-ui/uikit";
import Link from "next/link";
import { useEffect, useState } from "react";

import { PageError, PageLoading } from "@/components/page-state";
import { listJournal, listObjects } from "@/lib/api";
import { JOURNAL_KIND_META, TRUST_META, formatEventTime } from "@/lib/format";
import type { FilterObject, JournalEntry } from "@/lib/types";

type LoadState = {
  key: string;
  entries?: JournalEntry[];
  objects?: FilterObject[];
  error?: string;
};

function trustWord(entry: JournalEntry): string {
  return entry.trust
    ? TRUST_META[entry.trust].label.replace("Доверие ", "").toLowerCase()
    : "—";
}

function provenanceTone(version: FilterObject["versions"][number]): string {
  if (version.status === "error") {
    return "journal__node_warning";
  }
  if (version.trust === "green") {
    return "journal__node_success";
  }
  if (version.trust === "yellow") {
    return "journal__node_warning";
  }
  return "journal__node_muted";
}

export default function JournalsPage() {
  const [filter, setFilter] = useState("");
  const key = filter || "all";
  const [state, setState] = useState<LoadState>({ key });

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      listObjects(controller.signal),
      listJournal(filter || undefined, controller.signal),
    ])
      .then(([objects, entries]) => {
        if (!controller.signal.aborted) {
          setState({ key, objects, entries });
        }
      })
      .catch((caught: unknown) => {
        if (!controller.signal.aborted) {
          setState({
            key,
            error: caught instanceof Error ? caught.message : "Не удалось загрузить журнал",
          });
        }
      });
    return () => controller.abort();
  }, [filter, key]);

  const current = state.key === key ? state : null;
  if (current?.error) {
    return <PageError message={current.error} />;
  }

  const objects = current?.objects ?? [];
  const entries = current?.entries ?? [];
  const chains = objects.filter((object) => object.versions.length > 0).slice(0, 6);

  return (
    <div className="journal">
      <Flex alignItems="flex-end" justifyContent="space-between" gap="spacing-4" wrap>
        <Flex direction="column" gap="spacing-1">
          <Text as="h1" variant="display-2">
            Журнал
          </Text>
          <Text variant="body-2" color="secondary">
            Полная история: объекты, версии, загрузки, расчёты и решения
          </Text>
        </Flex>
        <Flex alignItems="center" gap="spacing-3" wrap>
          {current && (
            <Text variant="body-1" color="secondary">
              {entries.length} событий
            </Text>
          )}
          <Select
            size="l"
            width={280}
            value={[filter || "all"]}
            options={[
              { value: "all", content: "Все объекты" },
              ...objects.map((object) => ({ value: object.id, content: object.name })),
            ]}
            onUpdate={(value) => setFilter(value[0] === "all" ? "" : value[0])}
          />
        </Flex>
      </Flex>

      {!current && <PageLoading label="Загружаем историю…" />}

      {current && (
        <div className="journal__grid">
          <div className="surface surface_white journal__events">
            {entries.length === 0 && (
              <Text variant="body-1" color="secondary">
                Событий пока нет. Создайте объект или загрузите версию — история появится здесь.
              </Text>
            )}
            {entries.map((entry) => {
              const meta = JOURNAL_KIND_META[entry.kind] ?? {
                label: entry.kind,
                theme: "unknown" as const,
              };
              return (
                <div key={entry.id} className="journal__event">
                  <Text variant="body-1" className="journal__time">
                    {formatEventTime(entry.created_at)}
                  </Text>
                  <Flex direction="column" gap="spacing-1">
                    <Flex alignItems="center" gap="spacing-2" wrap>
                      <Label theme={meta.theme} size="s">
                        {meta.label}
                      </Label>
                      <Text variant="body-1" className="journal__text">
                        {entry.title}
                      </Text>
                    </Flex>
                    {entry.description && (
                      <Text variant="body-1" color="secondary">
                        {entry.description}
                      </Text>
                    )}
                    <Flex alignItems="center" gap="spacing-3" wrap>
                      {entry.object_id && (
                        <Link className="journal__link" href={`/objects/${entry.object_id}`}>
                          {entry.object_name ?? "Объект"}
                        </Link>
                      )}
                      {entry.object_id && entry.version_id && (
                        <Link
                          className="journal__link"
                          href={`/objects/${entry.object_id}/versions/${entry.version_id}`}
                        >
                          {entry.version_label ?? "Версия"}
                        </Link>
                      )}
                      {entry.trust && (
                        <Text variant="caption-2" color="secondary">
                          доверие: {trustWord(entry)}
                        </Text>
                      )}
                    </Flex>
                  </Flex>
                </div>
              );
            })}
          </div>

          <div className="surface surface_white journal__provenance">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              Граф происхождения
            </Text>

            {chains.length === 0 && (
              <Text variant="body-1" color="secondary">
                Появится после создания объекта и первой версии.
              </Text>
            )}

            {chains.map((object) => {
              const latest = object.versions[object.versions.length - 1];
              return (
                <div key={object.id} className="journal__row">
                  <Link
                    className="journal__node journal__node_strong"
                    href={`/objects/${object.id}`}
                  >
                    {object.name}
                  </Link>
                  <span className="journal__arrow" aria-hidden>
                    →
                  </span>
                  <Link
                    className="journal__node journal__node_current"
                    href={`/objects/${object.id}/versions/${latest.id}`}
                  >
                    {latest.label}
                  </Link>
                  <span className="journal__arrow" aria-hidden>
                    →
                  </span>
                  <span className={`journal__node ${provenanceTone(latest)}`}>
                    {latest.status === "error"
                      ? "ошибка расчёта"
                      : latest.trust
                        ? `M и Q · доверие ${TRUST_META[latest.trust].label
                            .replace("Доверие ", "")
                            .toLowerCase()}`
                        : "нет расчёта"}
                  </span>
                </div>
              );
            })}

            <Text variant="body-1" color="secondary">
              жёлтым и красным: версия с замечаниями или без результата расчёта
            </Text>
          </div>
        </div>
      )}
    </div>
  );
}

