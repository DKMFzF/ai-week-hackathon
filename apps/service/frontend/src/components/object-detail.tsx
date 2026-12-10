"use client";

import { Button, Card, Col, Flex, Label, Row, Spin, Text } from "@gravity-ui/uikit";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { VersionTimeline } from "@/components/version-timeline";
import {
  ASSEMBLY_LABELS,
  SOURCE_LABELS,
  STATUS_META,
  TRUST_META,
  formatDate,
} from "@/lib/format";
import type { FilterObject, VersionSummary } from "@/lib/types";

function versionDescription(version: VersionSummary): string {
  const parts = [
    version.source ? SOURCE_LABELS[version.source] : "Источник не указан",
    version.sample_no ? `образец ${version.sample_no}` : "без номера образца",
    version.assembly_state ? ASSEMBLY_LABELS[version.assembly_state].toLowerCase() : null,
    version.change_note,
    version.s2p_filename ? `файл ${version.s2p_filename}` : "файл .s2p не сохранён",
  ].filter(Boolean);
  return parts.join(" · ");
}

/**
 * Карточка объекта. Создать версию можно только узлом «Новая версия» на
 * таймлайне; drag&drop и загрузка файла живут на отдельной странице версии.
 * Если у объекта ещё нет версий, интерфейс сразу открывает её создание.
 */
export function ObjectDetail({ object }: { object: FilterObject }) {
  const router = useRouter();
  const latest = object.versions[object.versions.length - 1];
  const [selectedId, setSelectedId] = useState(latest?.id ?? "");
  const selected = object.versions.find((version) => version.id === selectedId) ?? latest;

  useEffect(() => {
    if (object.versions.length === 0) {
      router.replace(`/objects/${object.id}/versions/new`);
    }
  }, [object.id, object.versions.length, router]);

  if (!selected) {
    return (
      <Flex alignItems="center" gap="spacing-3" className="object-detail">
        <Spin size="m" />
        <Text variant="body-1" color="secondary">
          У объекта пока нет версий — открываем создание первой версии…
        </Text>
      </Flex>
    );
  }

  return (
    <div className="object-detail">
      <Flex className="object-detail__head" direction="column" gap="spacing-2">
        <Flex alignItems="center" gap="spacing-3" wrap>
          <Text as="h1" variant="display-2">
            {object.name}
          </Text>
          <Label theme={STATUS_META[object.status].theme} size="s">
            {STATUS_META[object.status].label}
          </Label>
        </Flex>
        <Text variant="body-2" color="secondary">
          {object.summary}
        </Text>
      </Flex>

      <VersionTimeline
        versions={object.versions}
        activeId={selected.id}
        onSelect={setSelectedId}
        onOpen={(versionId) => router.push(`/objects/${object.id}/versions/${versionId}`)}
        onCreate={() => router.push(`/objects/${object.id}/versions/new`)}
      />

      <Row className="object-detail__sectors" gap="spacing-4">
        <Col size={[12, { m: 6 }]}>
          <Card view="outlined" padding="spacing-5" height="100%">
            <Flex direction="column" gap="spacing-4" height="100%">
              <Flex alignItems="center" justifyContent="space-between" gap="spacing-3" wrap>
                <Flex direction="column" gap="spacing-1">
                  <Text variant="caption-2" color="secondary" className="eyebrow">
                    Данные версии
                  </Text>
                  <Text variant="subheader-2">{selected.label}</Text>
                </Flex>
                {selected.trust && (
                  <Label theme={TRUST_META[selected.trust].theme} size="s">
                    {TRUST_META[selected.trust].label}
                  </Label>
                )}
              </Flex>

              <Text variant="body-1">{versionDescription(selected)}</Text>

              <div className="object-detail__fields">
                <Flex className="object-detail__field" justifyContent="space-between" gap="spacing-3">
                  <Text variant="body-1" color="secondary">
                    Источник
                  </Text>
                  <Text variant="body-1">
                    {selected.source ? SOURCE_LABELS[selected.source] : "—"}
                  </Text>
                </Flex>
                <Flex className="object-detail__field" justifyContent="space-between" gap="spacing-3">
                  <Text variant="body-1" color="secondary">
                    Номер образца
                  </Text>
                  <Text variant="body-1">{selected.sample_no ?? "—"}</Text>
                </Flex>
                <Flex className="object-detail__field" justifyContent="space-between" gap="spacing-3">
                  <Text variant="body-1" color="secondary">
                    Состояние сборки
                  </Text>
                  <Text variant="body-1">
                    {selected.assembly_state
                      ? ASSEMBLY_LABELS[selected.assembly_state]
                      : "—"}
                  </Text>
                </Flex>
                <Flex className="object-detail__field" justifyContent="space-between" gap="spacing-3">
                  <Text variant="body-1" color="secondary">
                    Что изменили
                  </Text>
                  <Text variant="body-1">{selected.change_note ?? "—"}</Text>
                </Flex>
                <Flex className="object-detail__field" justifyContent="space-between" gap="spacing-3">
                  <Text variant="body-1" color="secondary">
                    Файл .s2p
                  </Text>
                  <Text variant="body-1">{selected.s2p_filename ?? "—"}</Text>
                </Flex>
                <Flex className="object-detail__field" justifyContent="space-between" gap="spacing-3">
                  <Text variant="body-1" color="secondary">
                    Создана
                  </Text>
                  <Text variant="body-1">{formatDate(selected.created_at)}</Text>
                </Flex>
              </div>

              <Flex className="object-detail__actions" justifyContent="flex-end" gap="spacing-2">
                <Button
                  component={Link}
                  href={`/objects/${object.id}/versions/${selected.id}`}
                  view="action"
                >
                  Открыть анализ версии
                </Button>
              </Flex>
            </Flex>
          </Card>
        </Col>

        <Col size={[12, { m: 6 }]}>
          <Card view="outlined" padding="spacing-5" height="100%">
            <Flex direction="column" gap="spacing-3" height="100%">
              <Flex direction="column" gap="spacing-1">
                <Text variant="caption-2" color="secondary" className="eyebrow">
                  ИИ-агент · следующий шаг
                </Text>
                <Text variant="subheader-2">Не подключён</Text>
                <Text variant="body-1" color="secondary">
                  Сейчас работают создание версий, проверка .s2p и статичный расчёт M и Q.
                  Рекомендации LLM появятся в следующем этапе.
                </Text>
              </Flex>
            </Flex>
          </Card>
        </Col>
      </Row>
    </div>
  );
}
