"use client";

import { CircleCheck } from "@gravity-ui/icons";
import {
  Card,
  Col,
  Container,
  Flex,
  Icon,
  Label,
  Link,
  Row,
  Text,
} from "@gravity-ui/uikit";

import { BackendStatus } from "@/components/backend-status";
import { StoragesStatus } from "@/components/storages-status";
import { API_BASE_URL } from "@/lib/api";

const capabilities = [
  {
    title: "Матрица связи M",
    text: "14×14 после согласования знаков вместе со схемой связей.",
  },
  {
    title: "Добротность Q",
    text: "Скалярная оценка по отклику фильтра и MAPE на синтетике.",
  },
  {
    title: "Проверки и доверие",
    text: "Паспорт, диапазон, совпадение отклика и устойчивость.",
  },
];

const scenario = [
  "Создать объект и версию фильтра",
  "Загрузить S2P и запустить анализ",
  "Открыть M, Q и наложение S‑параметров",
  "Принять решение и сохранить в истории",
];

export default function Home() {
  return (
    <div className="page-shell">
      <header className="page-header">
        <Container size="l" gutters="spacing-6">
          <Flex
            className="page-header__row"
            alignItems="center"
            justifyContent="space-between"
            gap="spacing-4"
            wrap
          >
            <Flex alignItems="center" gap="spacing-3">
              <span className="brand-mark">СВЧ</span>
              <Flex direction="column">
                <Text variant="subheader-2">Платформа СВЧ</Text>
                <Text variant="caption-2" color="secondary">
                  Кейс 02 · эквивалентные параметры
                </Text>
              </Flex>
            </Flex>
            <Label size="m" theme="utility">
              MVP
            </Label>
          </Flex>
        </Container>
      </header>

      <main className="page-main">
        <Container size="l" gutters="spacing-6" rowGap="spacing-6">
          <Flex direction="column" gap="spacing-3">
            <Text variant="caption-2" color="brand">
              КЕЙС 02 · 12 РЕЗОНАТОРОВ
            </Text>
            <Text as="h1" variant="display-2">
              Извлечение M и Q из отклика фильтра
            </Text>
            <Text as="p" variant="body-2" color="secondary" className="hero-text">
              Инженер загружает S2P, получает матрицу связи, добротность и восстановленный
              отклик. Проверки показывают, можно ли доверять результату, а решение сохраняется в
              истории версий.
            </Text>
          </Flex>

          <Row gap="spacing-6">
            <Col size={[12, { l: 7 }]}>
              <Flex direction="column" gap="spacing-4">
                <BackendStatus />
                <StoragesStatus />
              </Flex>
            </Col>
            <Col size={[12, { l: 5 }]}>
              <Card view="outlined" padding="spacing-5" height="100%">
                <Flex direction="column" gap="spacing-4">
                  <Text variant="subheader-2">Сценарий MVP</Text>
                  <Flex direction="column" gap="spacing-3">
                    {scenario.map((step, index) => (
                      <Flex key={step} alignItems="flex-start" gap="spacing-3">
                        <Label size="s" theme="normal">
                          {index + 1}
                        </Label>
                        <Text variant="body-1" color="secondary">
                          {step}
                        </Text>
                      </Flex>
                    ))}
                  </Flex>
                </Flex>
              </Card>
            </Col>
          </Row>

          <Row gap="spacing-4">
            {capabilities.map((item) => (
              <Col key={item.title} size={[12, { s: 6, l: 4 }]}>
                <Card view="outlined" padding="spacing-5" height="100%">
                  <Flex direction="column" gap="spacing-2">
                    <Flex alignItems="center" gap="spacing-2">
                      <Icon data={CircleCheck} size={16} />
                      <Text variant="subheader-1">{item.title}</Text>
                    </Flex>
                    <Text variant="body-1" color="secondary">
                      {item.text}
                    </Text>
                  </Flex>
                </Card>
              </Col>
            ))}
          </Row>
        </Container>
      </main>

      <footer className="page-footer">
        <Container size="l" gutters="spacing-6">
          <Flex
            className="page-footer__row"
            alignItems="center"
            justifyContent="space-between"
            gap="spacing-3"
            wrap
          >
            <Text variant="caption-2" color="secondary">
              API: FastAPI · UI: Next.js + Gravity UI · статическая сборка
            </Text>
            <Link href={`${API_BASE_URL}/docs`} target="_blank" rel="noreferrer" view="primary">
              Открыть Swagger
            </Link>
          </Flex>
        </Container>
      </footer>
    </div>
  );
}
