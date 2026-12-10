"use client";

import {
  Alert,
  Button,
  FileDropZone,
  Flex,
  Select,
  Text,
  TextArea,
  TextInput,
} from "@gravity-ui/uikit";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { createVersion, errorIssues, listMlMethods } from "@/lib/api";
import { SOURCE_LABELS } from "@/lib/format";
import { objectHref, versionHref } from "@/lib/routes";
import type {
  AssemblyState,
  FilterObject,
  MlMethod,
  VersionCreateFields,
  VersionSource,
} from "@/lib/types";

const SAMPLE_URL = "/samples/ku-12-channel-3.s2p";
const STATIC_METHOD = "static-m12-v1";

/**
 * Страница создания версии объекта. Форма источника и образца, описание
 * изменений, выбор метода и загрузка .s2p для расчёта M и Q.
 */
export function NewVersion({ object }: { object: FilterObject }) {
  const router = useRouter();
  const isFirstVersion = object.versions.length === 0;
  const [fields, setFields] = useState<VersionCreateFields>({
    source: "bench",
    sample_no: "",
    assembly_state: "standalone",
    change_note: "",
  });
  const [file, setFile] = useState<File | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [submitting, setSubmitting] = useState(false);
  const [methods, setMethods] = useState<MlMethod[] | null>(null);
  const [methodsError, setMethodsError] = useState<string | null>(null);
  const [selectedMethod, setSelectedMethod] = useState("");
  const [methodsAttempt, setMethodsAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    listMlMethods(controller.signal)
      .then((items) => {
        if (!controller.signal.aborted) setMethods(items);
      })
      .catch((caught: unknown) => {
        if (!controller.signal.aborted) {
          setMethodsError(caught instanceof Error ? caught.message : "Ошибка загрузки");
        }
      });
    return () => controller.abort();
  }, [methodsAttempt]);

  const method = selectedMethod || methods?.find((item) => item.available)?.id || "";
  const methodAvailable = methods?.some((item) => item.id === method && item.available) ?? false;
  const incompatibleSource = method !== "" && method !== STATIC_METHOD && fields.source === "bench";

  function update<K extends keyof VersionCreateFields>(
    key: K,
    value: VersionCreateFields[K],
  ) {
    setFields((current) => ({ ...current, [key]: value }));
  }

  async function handleSubmit() {
    if (!file || !fields.change_note.trim() || !methodAvailable || incompatibleSource) {
      return;
    }
    setSubmitting(true);
    setError(null);
    const form = new FormData();
    form.set("source", fields.source);
    form.set("sample_no", fields.sample_no);
    form.set("assembly_state", fields.assembly_state);
    form.set("change_note", fields.change_note.trim());
    form.set("method", method);
    form.set("file", file);

    try {
      const created = await createVersion(object.id, form);
      router.push(versionHref(created.id));
    } catch (caught) {
      setError(caught);
      setSubmitting(false);
    }
  }

  const issues = errorIssues(error);
  const canSubmit = Boolean(file && fields.change_note.trim() && methodAvailable && !incompatibleSource) && !submitting;

  return (
    <div className="jv">
      <Flex direction="column" gap="spacing-1">
        <Text as="h1" variant="display-2">
          {isFirstVersion ? "Первая версия" : "Новая версия"}
        </Text>
        <Text variant="body-2" color="secondary">
          {isFirstVersion
            ? object.name
            : `от ${object.versions[object.versions.length - 1].label} · ${object.name}`}
        </Text>
      </Flex>

      <div className="jv__grid">
        <div className="surface surface_white jv__form">
          <div className="jv__field">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              Метод расчёта
            </Text>
            {methodsError ? (
              <Alert
                theme="danger"
                title="Не удалось загрузить методы"
                message={
                  <Flex direction="column" gap="spacing-2">
                    <Text variant="body-1">{methodsError}</Text>
                    <Button onClick={() => { setMethodsError(null); setMethodsAttempt((n) => n + 1); }}>
                      Повторить
                    </Button>
                  </Flex>
                }
              />
            ) : (
              <Select
                size="l"
                width="max"
                value={method ? [method] : []}
                disabled={!methods || submitting}
                placeholder={!methods ? "Загрузка методов…" : "Нет доступных методов"}
                onUpdate={(value) => setSelectedMethod(value[0] ?? "")}
              >
                {methods?.map((item) => (
                  <Select.Option key={item.id} value={item.id} disabled={!item.available}>
                    {item.title}{!item.available && item.reason ? ` — ${item.reason}` : ""}
                  </Select.Option>
                ))}
              </Select>
            )}
          </div>
          <div className="jv__field">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              Источник
            </Text>
            <Select
              size="l"
              width="max"
              value={[fields.source]}
              onUpdate={(value) => update("source", value[0] as VersionSource)}
            >
              {(Object.keys(SOURCE_LABELS) as VersionSource[]).map((source) => (
                <Select.Option key={source} value={source}>
                  {SOURCE_LABELS[source]}
                </Select.Option>
              ))}
            </Select>
            {incompatibleSource && (
              <Alert
                theme="warning"
                title="Источник не поддерживается выбранной моделью"
                message="Для ML-моделей выберите синтетические данные или расчёт CST. Данные стенда доступны для статичного расчёта."
              />
            )}
          </div>

          <div className="jv__field">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              Номер образца
            </Text>
            <TextInput
              size="l"
              value={fields.sample_no}
              placeholder="например, №4"
              onUpdate={(value) => update("sample_no", value)}
            />
          </div>

          <div className="jv__field">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              Состояние сборки
            </Text>
            <Select
              size="l"
              width="max"
              value={[fields.assembly_state]}
              onUpdate={(value) => update("assembly_state", value[0] as AssemblyState)}
            >
              <Select.Option value="standalone">Отдельно</Select.Option>
              <Select.Option value="in_assembly">В сборке</Select.Option>
            </Select>
          </div>

          <div className="jv__field">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              Что изменили
            </Text>
            <TextArea
              size="l"
              minRows={3}
              value={fields.change_note}
              placeholder="например, винт резонатора 3, +1/4 оборота"
              onUpdate={(value) => update("change_note", value)}
            />
          </div>
        </div>

        <div className="jv__right">
          <FileDropZone
            className="jv__drop"
            accept={[".s2p"]}
            multiple={false}
            disabled={submitting}
            onUpdateAccepted={(items) => setFile(items[0] ?? null)}
          >
            <div className="jv__drop-content">
              <Text variant="subheader-2">Файл .s2p</Text>
              <Text variant="body-1" color="secondary">
                проверим формат, единицы частоты и сетку
              </Text>
              {file && (
                <Text variant="caption-2" color="secondary">
                  Выбран: {file.name} · {(file.size / 1024).toFixed(1).replace(".", ",")} КБ
                </Text>
              )}
            </div>
          </FileDropZone>

          <div className="surface surface_gray jv__sample">
            <Flex direction="column" gap="spacing-2">
              <Text variant="caption-2" color="secondary" className="eyebrow">
                Демонстрационный файл
              </Text>
              <Text variant="body-1">
                12 резонаторов · f0 12,73 ГГц · полоса 36 МГц. Проходит проверку и статичный
                расчёт.
              </Text>
              <Link className="jv__sample-link" href={SAMPLE_URL} download>
                Скачать пример .s2p
              </Link>
            </Flex>
          </div>

          {error != null && (
            <Alert
              theme="danger"
              title="Версия не создана"
              message={
                <Flex direction="column" gap="spacing-1">
                  <Text variant="body-1">
                    {error instanceof Error ? error.message : "Не удалось создать версию"}
                  </Text>
                  {issues.map((issue) => (
                    <Text key={issue} variant="caption-2" color="secondary">
                      • {issue}
                    </Text>
                  ))}
                </Flex>
              }
            />
          )}

          <Flex className="jv__actions" justifyContent="flex-end" gap="spacing-2">
            <Button
              component={Link}
              href={objectHref(object.id)}
              view="normal"
              size="l"
              disabled={submitting}
            >
              Отмена
            </Button>
            <Button
              view="contrast"
              size="l"
              disabled={!canSubmit}
              loading={submitting}
              onClick={handleSubmit}
            >
              Создать и запустить расчёт
            </Button>
          </Flex>
        </div>
      </div>
    </div>
  );
}
