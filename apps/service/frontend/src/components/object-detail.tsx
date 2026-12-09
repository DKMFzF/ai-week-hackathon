"use client";

import { Button, Card, Col, FileDropZone, Flex, Row, Text } from "@gravity-ui/uikit";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { VersionTimeline } from "@/components/version-timeline";
import type { FilterObject } from "@/lib/types";

export function ObjectDetail({ object }: { object: FilterObject }) {
  const router = useRouter();
  const [targetVersionId, setTargetVersionId] = useState(object.activeVersionId);

  // Первый клик переносит отметку на версию, повторный — открывает анализ версии.
  function handleSelectVersion(id: string) {
    if (id === targetVersionId) {
      router.push(`/objects/${object.id}/versions/${id}`);
      return;
    }
    setTargetVersionId(id);
  }

  return (
    <div className="object-detail">
      <Flex className="object-detail__head" direction="column" gap="spacing-2">
        <Text as="h1" variant="display-2">
          {object.title}
        </Text>
        <Text variant="body-2" color="secondary">
          {object.summary}
        </Text>
      </Flex>

      <VersionTimeline
        versions={object.versions}
        activeId={targetVersionId}
        onSelect={handleSelectVersion}
        onCreate={() => router.push(`/objects/${object.id}/versions/new`)}
      />

      <Row className="object-detail__sectors" gap="spacing-4">
        <Col size={[12, { m: 3 }]}>
          <Card view="outlined" padding="spacing-5" height="100%">
            <Flex direction="column" gap="spacing-2">
              <Text variant="caption-2" color="secondary">
                Данные версии
              </Text>
              <Text variant="body-1" color="secondary">
                Источник, номер образца, что изменили, файл .s2p
              </Text>
            </Flex>
          </Card>
        </Col>

        <Col size={[12, { m: 6 }]}>
          <FileDropZone
            className="object-detail__drop"
            accept={[".s2p"]}
            multiple={false}
            title="Перетащите .s2p"
            description="анализ запустится автоматически"
          />
        </Col>

        <Col size={[12, { m: 3 }]}>
          <Card view="outlined" padding="spacing-5" height="100%">
            <Flex direction="column" gap="spacing-3" height="100%">
              <Flex direction="column" gap="spacing-1">
                <Text variant="caption-2" color="secondary">
                  ИИ-агент · следующий шаг
                </Text>
                <Text variant="subheader-2">{object.nextStep}</Text>
                <Text variant="body-1" color="secondary">
                  Почему: расстройка M33 устойчива, график совпал, доверие высокое
                </Text>
              </Flex>
              <Flex className="object-detail__actions" gap="spacing-2" wrap>
                <Button view="action">Принять</Button>
                <Button view="normal">Другое</Button>
              </Flex>
            </Flex>
          </Card>
        </Col>
      </Row>
    </div>
  );
}
