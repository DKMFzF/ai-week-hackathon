"use client";

import { Alert, Dialog, Flex, Select, Text, TextInput } from "@gravity-ui/uikit";
import { useState } from "react";

import { createObject } from "@/lib/api";
import type { FilterObject } from "@/lib/types";

type FormState = {
  name: string;
  n_resonators: string;
  f0_ghz: string;
  bw_mhz: string;
  channel_no: string;
  parent_assembly_id: string;
  topology: "chain" | "case02";
};

const INITIAL: FormState = {
  name: "",
  n_resonators: "12",
  f0_ghz: "12,73",
  bw_mhz: "41",
  channel_no: "",
  parent_assembly_id: "",
  topology: "case02",
};

function parseNumber(value: string): number {
  return Number.parseFloat(value.replace(",", "."));
}

/**
 * Модальное окно создания объекта. Содержит все поля паспорта, нужные
 * статичному расчёту, и после создания передаёт объект наружу — карточка
 * сразу открывает создание первой версии.
 */
export function NewObjectDialog({
  open,
  onOpenChange,
  onCreated,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onCreated: (object: FilterObject) => void;
}) {
  const [form, setForm] = useState<FormState>(INITIAL);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  function update<K extends keyof FormState>(key: K, value: FormState[K]) {
    setForm((current) => ({ ...current, [key]: value }));
  }

  function handleOpenChange(next: boolean) {
    if (!next) {
      setForm(INITIAL);
      setError(null);
      setSubmitting(false);
    }
    onOpenChange(next);
  }

  const nResonators = Number.parseInt(form.n_resonators, 10);
  const f0Hz = parseNumber(form.f0_ghz) * 1e9;
  const bwHz = parseNumber(form.bw_mhz) * 1e6;
  const valid =
    form.name.trim().length > 0 &&
    Number.isFinite(nResonators) &&
    nResonators >= 2 &&
    Number.isFinite(f0Hz) &&
    f0Hz > 0 &&
    Number.isFinite(bwHz) &&
    bwHz > 0 &&
    bwHz < f0Hz / 2;

  async function handleSubmit() {
    if (!valid || submitting) {
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const created = await createObject({
        name: form.name.trim(),
        n_resonators: nResonators,
        f0_hz: f0Hz,
        bw_hz: bwHz,
        channel_no: form.channel_no ? Number.parseInt(form.channel_no, 10) : null,
        parent_assembly_id: form.parent_assembly_id.trim() || null,
        ...(form.topology === "case02"
          ? {
              topology: [
                ...Array.from({ length: 11 }, (_, i) => [i + 1, i + 2]),
                [2, 11], [3, 10], [4, 9], [5, 8],
              ],
            }
          : {}),
      });
      setForm(INITIAL);
      setSubmitting(false);
      onOpenChange(false);
      onCreated(created);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Не удалось создать объект");
      setSubmitting(false);
    }
  }

  return (
    <Dialog
      open={open}
      onOpenChange={handleOpenChange}
      maxWidth="l"
      hasCloseButton
      disableOutsideClick={submitting}
      disableEscapeKeyDown={submitting}
    >
      <Dialog.Header caption="Новый объект" />
      <Dialog.Body>
        <Flex direction="column" gap="spacing-4">
          <Text variant="body-1" color="secondary">
            Паспорт фильтра: топология, центральная частота и полоса. После создания
            откроется форма первой версии.
          </Text>

          <div className="jv__field">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              Название объекта
            </Text>
            <TextInput
              size="l"
              value={form.name}
              placeholder="например, Ку-12 канал 3"
              onUpdate={(value) => update("name", value)}
            />
          </div>

          <div className="jv__row">
            <div className="jv__field">
              <Text variant="caption-2" color="secondary" className="eyebrow">
                Число резонаторов
              </Text>
              <TextInput
                size="l"
                type="number"
                value={form.n_resonators}
                onUpdate={(value) => setForm((current) => ({
                  ...current,
                  n_resonators: value,
                  topology: Number(value) === 12 ? current.topology : "chain",
                }))}
              />
            </div>
            <div className="jv__field">
              <Text variant="caption-2" color="secondary" className="eyebrow">
                Номер канала
              </Text>
              <TextInput
                size="l"
                type="number"
                value={form.channel_no}
                placeholder="необязательно"
                onUpdate={(value) => update("channel_no", value)}
              />
            </div>
          </div>

          <div className="jv__row">
            <div className="jv__field">
              <Text variant="caption-2" color="secondary" className="eyebrow">
                Центральная частота, ГГц
              </Text>
              <TextInput
                size="l"
                value={form.f0_ghz}
                onUpdate={(value) => update("f0_ghz", value)}
              />
            </div>
            <div className="jv__field">
              <Text variant="caption-2" color="secondary" className="eyebrow">
                Полоса, МГц
              </Text>
              <TextInput
                size="l"
                value={form.bw_mhz}
                onUpdate={(value) => update("bw_mhz", value)}
              />
            </div>
          </div>

          <div className="jv__field">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              Родительская сборка
            </Text>
            <TextInput
              size="l"
              value={form.parent_assembly_id}
              placeholder="необязательно"
              onUpdate={(value) => update("parent_assembly_id", value)}
            />
          </div>

          {nResonators !== 12 && (
            <Alert
              theme="warning"
              title="Статичный модуль рассчитан на 12 резонаторов"
              message="Объект можно создать, но при загрузке версии расчёт остановится с причиной «топология не поддерживается»."
            />
          )}

          {nResonators === 12 && (
            <div className="jv__field">
              <Text variant="caption-2" color="secondary" className="eyebrow">
                Топология
              </Text>
              <Select
                size="l"
                width="max"
                value={[form.topology]}
                onUpdate={(value) => {
                  const topology = value[0] === "case02" ? "case02" : "chain";
                  setForm((current) => ({
                    ...current,
                    topology,
                    ...(topology === "case02" ? { f0_ghz: "12,73", bw_mhz: "41" } : {}),
                  }));
                }}
              >
                <Select.Option value="chain">Цепочка</Select.Option>
                <Select.Option value="case02">Кейс 02: цепочка и перекрёстные связи</Select.Option>
              </Select>
              {form.topology === "case02" && (
                <Text variant="caption-2" color="secondary">
                  Для методов кейса 02: f0 12,73 ГГц, полоса 41 МГц, связи 2–11, 3–10, 4–9 и 5–8.
                </Text>
              )}
            </div>
          )}

          {error && <Alert theme="danger" title="Объект не создан" message={error} />}
          {!valid && form.name.trim().length === 0 && (
            <Text variant="caption-2" color="secondary">
              Заполните название и корректные параметры фильтра.
            </Text>
          )}
        </Flex>
      </Dialog.Body>
      <Dialog.Footer
        onClickButtonApply={handleSubmit}
        onClickButtonCancel={() => handleOpenChange(false)}
        textButtonApply="Создать и перейти к версии"
        textButtonCancel="Отмена"
        loading={submitting}
        propsButtonApply={{
          view: "contrast",
          size: "l",
          disabled: !valid || submitting,
        }}
        propsButtonCancel={{ view: "normal", size: "l", disabled: submitting }}
      />
    </Dialog>
  );
}

