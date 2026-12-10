"use client";

import { Tooltip } from "@gravity-ui/uikit";
import { Fragment } from "react";

import type { VersionSummary } from "@/lib/types";

type VersionTimelineProps = {
  versions: VersionSummary[];
  /** Версия, на которой сейчас стоит отметка таймлайна. */
  activeId: string;
  onSelect: (id: string) => void;
  /** Повторный клик по отмеченной версии (открыть анализ). */
  onOpen?: (id: string) => void;
  onCreate?: () => void;
};

/**
 * Горизонтальный таймлайн версий фильтра: узлы-точки на общей линии,
 * подписи и пояснения под ними, справа — узел создания новой версии.
 * Отмеченная версия выделена крупным пунктирным кружком без заливки; при
 * наведении на неё показывается подсказка о повторном клике. Клик по узлу
 * делегируется наружу через `onSelect` (перемещение отметки или переход на
 * страницу анализа решает родитель).
 */
export function VersionTimeline({ versions, activeId, onSelect, onOpen, onCreate }: VersionTimelineProps) {
  return (
    <div className="version-timeline">
      <div className="version-timeline__track">
        <span className="version-timeline__line" aria-hidden />
        <div className="version-timeline__nodes">
          {versions.map((version) => {
            const active = version.id === activeId;
            const node = (
              <button
                type="button"
                className={
                  active ? "version-timeline__node version-timeline__node_active" : "version-timeline__node"
                }
                onClick={() => (active && onOpen ? onOpen(version.id) : onSelect(version.id))}
                aria-pressed={active}
              >
                <span className="version-timeline__marker">
                  <span className="version-timeline__dot" />
                </span>
                <span className="version-timeline__label">{version.label}</span>
                <span className="version-timeline__note">{version.note}</span>
              </button>
            );

            return (
              <Fragment key={version.id}>
                {active ? (
                  <Tooltip
                    content="Нажмите ещё раз, чтобы открыть анализ версии"
                    placement="top"
                    openDelay={0}
                    closeDelay={0}
                    rest={0}
                  >
                    {node}
                  </Tooltip>
                ) : (
                  node
                )}
              </Fragment>
            );
          })}

          <button
            type="button"
            className="version-timeline__node version-timeline__node_add"
            onClick={onCreate}
          >
            <span className="version-timeline__marker">
              <span className="version-timeline__dot version-timeline__dot_add" aria-hidden>
              </span>
            </span>
            <span className="version-timeline__label">+</span>
            <span className="version-timeline__note">Новая версия</span>
          </button>
        </div>
      </div>
    </div>
  );
}
