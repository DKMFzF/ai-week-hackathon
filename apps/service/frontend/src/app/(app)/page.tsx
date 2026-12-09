"use client";

import { CirclePlus } from "@gravity-ui/icons";
import { Button, Card, Flex, Icon, Label, Text } from "@gravity-ui/uikit";
import Link from "next/link";

import { MOCK_OBJECTS } from "@/lib/mock";
import type { ObjectProcessingStatus } from "@/lib/types";

const STATUS_META: Record<
  ObjectProcessingStatus,
  { label: string; theme: "success" | "info" | "danger" | "unknown" }
> = {
  ready: { label: "обработан", theme: "success" },
  running: { label: "в работе", theme: "info" },
  error: { label: "ошибка", theme: "danger" },
  draft: { label: "черновик", theme: "unknown" },
};

export default function ObjectsPage() {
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
        <Button view="action" size="l">
          <Button.Icon>
            <Icon data={CirclePlus} />
          </Button.Icon>
          Новый объект
        </Button>
      </Flex>

      <div className="objects-grid">
        {MOCK_OBJECTS.map((object) => {
          const status = STATUS_META[object.status];
          return (
            <Link key={object.id} href={`/objects/${object.id}`} className="objects-grid__item">
              <Card view="outlined" padding="spacing-5" height="100%" className="object-card">
                <Flex direction="column" gap="spacing-3" height="100%">
                  <Flex alignItems="flex-start" justifyContent="space-between" gap="spacing-2">
                    <Text variant="subheader-2">{object.title}</Text>
                    <Label theme={status.theme} size="s">
                      {status.label}
                    </Label>
                  </Flex>
                  <Text variant="body-1" color="secondary" className="object-card__text">
                    {object.description}
                  </Text>
                  <Flex className="object-card__tags" gap="spacing-2" wrap>
                    {object.tags.map((tag) => (
                      <Label key={tag} theme="normal" size="s">
                        {tag}
                      </Label>
                    ))}
                  </Flex>
                </Flex>
              </Card>
            </Link>
          );
        })}

        <button type="button" className="objects-grid__item objects-grid__create">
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
    </div>
  );
}
