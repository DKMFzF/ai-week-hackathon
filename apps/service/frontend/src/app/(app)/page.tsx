"use client";

import { CirclePlus } from "@gravity-ui/icons";
import { Alert, Button, Card, Flex, Icon, Label, Text } from "@gravity-ui/uikit";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { NewObjectDialog } from "@/components/new-object-dialog";
import { PageLoading } from "@/components/page-state";
import { listObjects } from "@/lib/api";
import { CONFIRMATION_META, TRUST_META } from "@/lib/format";
import { newVersionHref, objectHref } from "@/lib/routes";
import type { FilterObject } from "@/lib/types";

function versionsLabel(count: number): string {
  if (count === 0) {
    return "нет версий";
  }
  const word = count === 1 ? "версия" : count < 5 ? "версии" : "версий";
  return `${count} ${word}`;
}

export default function ObjectsPage() {
  const router = useRouter();
  const [objects, setObjects] = useState<FilterObject[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [createOpen, setCreateOpen] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    listObjects(controller.signal)
      .then((value) => {
        if (!controller.signal.aborted) {
          setObjects(value);
        }
      })
      .catch((caught: unknown) => {
        if (!controller.signal.aborted) {
          setError(caught instanceof Error ? caught.message : "Не удалось получить объекты");
        }
      });
    return () => controller.abort();
  }, []);

  return (
    <div className="app-page">
      <Flex
        className="page-heading"
        alignItems="center"
        justifyContent="space-between"
        gap="spacing-4"
        wrap
      >
        <Flex direction="column" gap="spacing-1">
          <Text as="h1" variant="display-2">
            Объекты
          </Text>
          <Text variant="body-2" color="secondary">
            Каждый фильтр с текущей версией и уровнем доверия
          </Text>
        </Flex>
        {/* <Button view="action" size="l" onClick={() => setCreateOpen(true)}>
          <Button.Icon>
            <Icon data={CirclePlus} />
          </Button.Icon>
          Новый объект
        </Button> */}
      </Flex>

      {error && <Alert theme="danger" title="API недоступен" message={error} />}

      {!objects && !error && <PageLoading label="Загружаем объекты…" />}

      {objects && objects.length === 0 && (
        <Alert
          theme="info"
          title="Объектов пока нет"
          message="Создайте объект — после этого интерфейс сразу предложит загрузить файл .s2p и создать первую версию."
        />
      )}

      {objects && objects.length > 0 && (
        <div className="objects-grid">
          {objects.map((object) => {
            const status = CONFIRMATION_META[object.confirmed ? "confirmed" : "pending"];
            const trust = object.last_trust ? TRUST_META[object.last_trust] : null;
            return (
              <Link key={object.id} href={objectHref(object.id)} className="objects-grid__item">
                <Card view="outlined" padding="spacing-5" height="100%" className="object-card">
                  <Flex direction="column" gap="spacing-3" height="100%">
                    <Flex alignItems="flex-start" justifyContent="space-between" gap="spacing-2">
                      <Text variant="subheader-2">{object.name}</Text>
                      <Label theme={status.theme} size="s">
                        {status.label}
                      </Label>
                    </Flex>
                    <Text variant="body-1" color="secondary" className="object-card__text">
                      {object.summary}
                    </Text>
                    <Flex className="object-card__tags" gap="spacing-2" wrap>
                      <Label theme="normal" size="s">
                        {versionsLabel(object.versions.length)}
                      </Label>
                      {trust && (
                        <Label theme={trust.theme} size="s">
                          {trust.label.toLowerCase()}
                        </Label>
                      )}
                      {object.channel_no && (
                        <Label theme="normal" size="s">
                          канал {object.channel_no}
                        </Label>
                      )}
                    </Flex>
                  </Flex>
                </Card>
              </Link>
            );
          })}

          <button
            type="button"
            className="objects-grid__item objects-grid__create"
            onClick={() => setCreateOpen(true)}
          >
            <Flex
              direction="column"
              alignItems="center"
              justifyContent="center"
              gap="spacing-2"
              height="100%"
            >
              <Icon data={CirclePlus} size={24} />
              <Text variant="subheader-1">Новый объект</Text>
              <Text variant="body-1" color="secondary">
                Создать объект и первую версию
              </Text>
            </Flex>
          </button>
        </div>
      )}

      <NewObjectDialog
        open={createOpen}
        onOpenChange={setCreateOpen}
        onCreated={(object) => router.push(newVersionHref(object.id))}
      />
    </div>
  );
}
