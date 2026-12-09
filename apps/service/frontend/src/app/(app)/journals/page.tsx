"use client";

import { Flex, Text } from "@gravity-ui/uikit";
import { Fragment } from "react";

type NodeTone = "strong" | "current" | "success" | "warning" | "muted";

type ProvenanceNode = { label: string; tone: NodeTone };

const EVENTS = [
  { time: "10:42", text: "Ку-12 канал 1, версия 4: номиналы вне паспорта" },
  { time: "10:43", text: "Модель v1.3 вне паспорта" },
  { time: "10:43", text: "3 результата помечены «устарел»" },
  { time: "10:44", text: "Ступень 2: дообучение, модель v1.4" },
  { time: "09:15", text: "Версия 3: замер, доверие высокое" },
];

const PROVENANCE: { muted: boolean; nodes: ProvenanceNode[] }[] = [
  {
    muted: false,
    nodes: [
      { label: "Версия 3", tone: "strong" },
      { label: "Запуск v1.3", tone: "current" },
      { label: "Матрица M", tone: "success" },
    ],
  },
  {
    muted: true,
    nodes: [
      { label: "Версия 4", tone: "warning" },
      { label: "Запуск v1.3", tone: "muted" },
      { label: "Матрица M · устарел", tone: "muted" },
    ],
  },
];

export default function JournalsPage() {
  return (
    <div className="journal">
      <Flex direction="column" gap="spacing-1">
        <Text as="h1" variant="display-2">
          Журнал
        </Text>
        <Text variant="body-2" color="secondary">
          События и происхождение результатов
        </Text>
      </Flex>

      <div className="journal__grid">
        <div className="surface surface_white journal__events">
          {EVENTS.map((event) => (
            <div key={`${event.time}-${event.text}`} className="journal__event">
              <Text variant="body-1" className="journal__time">
                {event.time}
              </Text>
              <Text variant="body-1" className="journal__text">
                {event.text}
              </Text>
            </div>
          ))}
        </div>

        <div className="surface surface_white journal__provenance">
          <Text variant="caption-2" color="secondary" className="eyebrow">
            Граф происхождения
          </Text>

          {PROVENANCE.map((row) => (
            <div key={row.nodes[0].label} className="journal__row">
              {row.nodes.map((node, nodeIndex) => (
                <Fragment key={node.label}>
                  {nodeIndex > 0 && (
                    <span
                      className={row.muted ? "journal__arrow journal__arrow_muted" : "journal__arrow"}
                      aria-hidden
                    >
                      →
                    </span>
                  )}
                  <span className={`journal__node journal__node_${node.tone}`}>{node.label}</span>
                </Fragment>
              ))}
            </div>
          ))}

          <Text variant="body-1" color="secondary">
            серым: результат устарел после смены версии
          </Text>
        </div>
      </div>
    </div>
  );
}
