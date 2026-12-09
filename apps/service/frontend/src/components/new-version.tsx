"use client";

import { Button, FileDropZone, Flex, Text, TextInput } from "@gravity-ui/uikit";
import { useState } from "react";

import type { FilterObject } from "@/lib/types";

/**
 * Страница создания новой версии фильтра. Форма источника/образца и зона
 * загрузки .s2p. Кнопка «Создать и запустить анализ» недоступна, пока файл
 * не загружен. Данные — заглушка до подключения API.
 */
export function NewVersion({ object }: { object: FilterObject }) {
  const [source, setSource] = useState("Замер на стенде");
  const [sample, setSample] = useState("№4");
  const [assembly, setAssembly] = useState("Отдельно");
  const [changes, setChanges] = useState("Винт резонатора 3, +1/4 оборота");
  const [fileName, setFileName] = useState<string | null>(null);

  const baseVersion =
    object.versions.find((version) => version.id === object.activeVersionId) ?? object.versions[0];
  const baseNumber = baseVersion.label.replace(/\D/g, "") || baseVersion.label;

  return (
    <div className="jv">
      <Flex direction="column" gap="spacing-1">
        <Text as="h1" variant="display-2">
          Новая версия
        </Text>
        <Text variant="body-2" color="secondary">
          от версии {baseNumber} · {object.title}
        </Text>
      </Flex>

      <div className="jv__grid">
        <div className="surface surface_white jv__form">
          <div className="jv__field">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              Источник
            </Text>
            <TextInput size="l" value={source} onUpdate={setSource} />
          </div>
          <div className="jv__field">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              Номер образца
            </Text>
            <TextInput size="l" value={sample} onUpdate={setSample} />
          </div>
          <div className="jv__field">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              Состояние сборки
            </Text>
            <TextInput size="l" value={assembly} onUpdate={setAssembly} />
          </div>
          <div className="jv__field">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              Что изменили
            </Text>
            <TextInput size="l" value={changes} onUpdate={setChanges} />
          </div>
        </div>

        <div className="jv__right">
          <FileDropZone
            className="jv__drop"
            accept={[".s2p"]}
            multiple={false}
            onUpdateAccepted={(items) => setFileName(items[0]?.name ?? null)}
          >
            <div className="jv__drop-content">
              <Text variant="subheader-2">Файл .s2p</Text>
              <Text variant="body-1" color="secondary">
                проверим формат, единицы частоты и сетку
              </Text>
              {fileName && (
                <Text variant="caption-2" color="secondary">
                  Выбран: {fileName}
                </Text>
              )}
            </div>
          </FileDropZone>

          <Flex className="jv__actions" justifyContent="flex-end">
            <Button view="contrast" size="l" disabled={!fileName}>
              Создать и запустить анализ
            </Button>
          </Flex>
        </div>
      </div>
    </div>
  );
}
