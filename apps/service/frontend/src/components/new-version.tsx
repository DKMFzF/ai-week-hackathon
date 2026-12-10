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
const SYNTHETIC_SAMPLE_URL = "/samples/case02-synthetic.s2p";
const STATIC_METHOD = "static-m12-v1";
const TOP_METHODS = [
  { id: "jax_m2", label: "M2 · CNN + LM" },
  { id: "jax_m4s", label: "M4′ · выбор лучшего уточнения" },
  { id: "jax_m3", label: "M3 · ансамбль + LM" },
  { id: "jax_m4", label: "M4 · гомотопия" },
  { id: "jax_m2a", label: "M2a · CNN + Adam" },
] as const;
const CASE02_EDGES = new Set([
  ...Array.from({ length: 11 }, (_, i) => `${i + 1}-${i + 2}`),
  "2-11", "3-10", "4-9", "5-8",
]);

function hasCase02Passport(object: FilterObject): boolean {
  const edges = new Set(object.topology.map(([a, b]) => `${Math.min(a, b)}-${Math.max(a, b)}`));
  return object.n_resonators === 12
    && Math.abs(object.f0_hz - 12.73e9) <= 1
    && Math.abs(object.bw_hz - 41e6) <= 1
    && edges.size === CASE02_EDGES.size
    && [...CASE02_EDGES].every((edge) => edges.has(edge));
}

/**
 * Страница создания версии объекта. Форма источника и образца, описание
 * изменений и загрузка .s2p. Файл проверяется бэкендом, после чего сразу
 * выполняется статичный расчёт M и Q.
 */
export function NewVersion({ object, suggestedMethod }: { object: FilterObject; suggestedMethod?: string | null }) {
  const router = useRouter();
  const isFirstVersion = object.versions.length === 0;
  const [fields, setFields] = useState<VersionCreateFields>({
    source: "bench",
    sample_no: "",
    assembly_state: "standalone",
    change_note: "",
  });
  const [file, setFile] = useState<File | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [submitting, setSubmitting] = useState(false);
  const [methods, setMethods] = useState<MlMethod[] | null>(null);
  const [methodsError, setMethodsError] = useState<string | null>(null);
  const [selectedMethod, setSelectedMethod] = useState(() =>
    TOP_METHODS.some((method) => method.id === suggestedMethod) ? suggestedMethod ?? "" : "",
  );
  const [methodsAttempt, setMethodsAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    listMlMethods(controller.signal)
      .then((items) => {
        if (!controller.signal.aborted) setMethods(items);
      })
      .catch((caught: unknown) => {
        if (!controller.signal.aborted) {
          setMethodsError(caught instanceof Error ? caught.message : "Не удалось загрузить методы");
        }
      });
    return () => controller.abort();
  }, [methodsAttempt]);

  const methodById = new Map((methods ?? []).map((item) => [item.id, item]));
  const extraMethods = (methods ?? []).filter(
    (item) =>
      item.available &&
      item.id !== STATIC_METHOD &&
      !TOP_METHODS.some((method) => method.id === item.id),
  );
  const methodLabel = (id: string) =>
    TOP_METHODS.find((method) => method.id === id)?.label ?? methodById.get(id)?.title ?? id;
  const selectedIsML = selectedMethod !== "" && selectedMethod !== STATIC_METHOD;
  const passportMatches = hasCase02Passport(object);
  const sourceSupportsML = fields.source === "synthetic" || fields.source === "cst";
  const selectedIsAvailable = selectedMethod === STATIC_METHOD
    || methodById.get(selectedMethod)?.available === true;
  const canUseSelectedMethod = selectedIsAvailable
    && (!selectedIsML || (passportMatches && sourceSupportsML));

  function update<K extends keyof VersionCreateFields>(
    key: K,
    value: VersionCreateFields[K],
  ) {
    setFields((current) => ({ ...current, [key]: value }));
  }

  async function handleSubmit() {
    if (!file || !fields.change_note.trim() || !selectedMethod || !canUseSelectedMethod) {
      return;
    }
    setSubmitting(true);
    setError(null);
    const form = new FormData();
    form.set("source", fields.source);
    form.set("sample_no", fields.sample_no);
    form.set("assembly_state", fields.assembly_state);
    form.set("change_note", fields.change_note.trim());
    form.set("method", selectedMethod);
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
  const canSubmit = Boolean(file && selectedMethod && fields.change_note.trim() && canUseSelectedMethod) && !submitting;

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
          {suggestedMethod && selectedMethod && !file && (
            <Alert
              theme="info"
              title="Метод перенесён из рекомендации"
              message={`Предложен ${methodLabel(selectedMethod)}. Загрузите файл и выберите источник, чтобы продолжить.`}
            />
          )}
          {file && (
            <div className="jv__field">
              <Text variant="caption-2" color="secondary" className="eyebrow">
                Метод расчёта
              </Text>
              {!passportMatches && (
                <Alert
                  theme="warning"
                  title="Паспорт объекта не подходит для пяти ML-методов"
                  message="Создайте объект с топологией «Кейс 02», 12 резонаторами, частотой 12,73 ГГц и полосой 41 МГц. Для текущего объекта доступен статический расчёт."
                />
              )}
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
                  placeholder="Выберите метод расчёта"
                  value={selectedMethod ? [selectedMethod] : []}
                  options={[
                    ...TOP_METHODS.map((method) => {
                      const actual = methodById.get(method.id);
                      const available = actual?.available === true;
                      const compatible = passportMatches && sourceSupportsML;
                      const reason = !available
                        ? actual?.reason ?? "Метод недоступен на сервере"
                        : !passportMatches
                          ? "нужен паспорт кейса 02: 12,73 ГГц, 41 МГц и заданная топология"
                          : !sourceSupportsML
                            ? "для ML выберите синтетику или расчёт CST"
                            : null;
                      return {
                        value: method.id,
                        content: reason ? `${method.label} — ${reason}` : method.label,
                        disabled: !available || !compatible || submitting,
                      };
                    }),
                    ...extraMethods.map((item) => {
                      const reason = !passportMatches
                        ? "нужен паспорт кейса 02: 12,73 ГГц, 41 МГц и заданная топология"
                        : !sourceSupportsML
                          ? "для ML выберите синтетику или расчёт CST"
                          : null;
                      return {
                        value: item.id,
                        content: reason ? `${item.title} — ${reason}` : item.title,
                        disabled: reason !== null || submitting,
                      };
                    }),
                    {
                      value: STATIC_METHOD,
                      content: "Статический расчёт M и Q",
                      disabled: submitting,
                    },
                  ]}
                  onUpdate={(value) => setSelectedMethod(value[0] ?? "")}
                  disabled={submitting}
                />
              )}
              <Text variant="caption-2" color="secondary">
                Первые пять методов — рекомендуемые для кейса 02; статический расчёт доступен
                всегда, ML-методы требуют паспорт объекта и источник «Синтетика» или «Расчёт CST».
              </Text>
              {!sourceSupportsML && (
                <Alert
                  theme="info"
                  title="Выберите источник файла"
                  message="Для пяти ML-методов выберите ниже источник «Синтетика» или «Расчёт CST». Для стендового замера доступен статический расчёт."
                />
              )}
              {selectedIsML && canUseSelectedMethod && (
                <Text variant="body-1">
                  Выбран метод: {methodLabel(selectedMethod)}.
                </Text>
              )}
              {selectedIsML && !canUseSelectedMethod && (
                <Alert
                  theme="warning"
                  title="Метод не подходит к паспорту или источнику"
                  message={!passportMatches
                    ? "Выберите для объекта топологию кейса 02, f0 12,73 ГГц и полосу 41 МГц."
                    : "Для ML-метода укажите источник «Синтетика» или «Расчёт CST»."}
                />
              )}
            </div>
          )}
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
            onUpdateAccepted={(items) => {
              setFile(items[0] ?? null);
              setFileError(null);
            }}
            onUpdateRejected={() => {
              setFile(null);
              setFileError("Выберите один файл с расширением .s2p.");
            }}
          >
            <div className="jv__drop-content">
              <Text variant="subheader-2">Файл .s2p</Text>
              <Text variant="body-1" color="secondary">
                Нажмите здесь или перетащите файл. Проверим формат и сетку частот.
              </Text>
              {file && (
                <Text variant="caption-2" color="secondary">
                  Выбран: {file.name} · {(file.size / 1024).toFixed(1).replace(".", ",")} КБ
                </Text>
              )}
            </div>
          </FileDropZone>
          {fileError && <Alert theme="danger" title="Файл не выбран" message={fileError} />}

          <div className="surface surface_gray jv__sample">
            <Flex direction="column" gap="spacing-2">
              <Text variant="caption-2" color="secondary" className="eyebrow">
                Примеры файлов
              </Text>
              <Text variant="body-1">
                Для пяти ML-методов: синтетика, 12 резонаторов, топология «Кейс 02»,
                f0 12,73 ГГц и полоса 41 МГц. После загрузки выберите источник «Синтетика».
              </Text>
              <Link className="jv__sample-link" href={SYNTHETIC_SAMPLE_URL} download>
                Скачать пример для ML · 41 МГц
              </Link>
              <Text variant="body-1">
                Для статического расчёта: 12 резонаторов, f0 12,73 ГГц и полоса 36 МГц.
              </Text>
              <Link className="jv__sample-link" href={SAMPLE_URL} download>
                Скачать пример для статического расчёта · 36 МГц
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
