import { notFound } from "next/navigation";

import { VersionCompare } from "@/components/version-compare";
import { MOCK_OBJECTS, getObject } from "@/lib/mock";

export function generateStaticParams() {
  return MOCK_OBJECTS.flatMap((object) => {
    const params: { id: string; from: string; to: string }[] = [];
    for (let i = 0; i < object.versions.length; i += 1) {
      for (let j = i + 1; j < object.versions.length; j += 1) {
        params.push({ id: object.id, from: object.versions[i].id, to: object.versions[j].id });
      }
    }
    return params;
  });
}

export default async function ComparePage({
  params,
}: {
  params: Promise<{ id: string; from: string; to: string }>;
}) {
  const { id, from, to } = await params;
  const object = getObject(id);
  const fromVersion = object?.versions.find((item) => item.id === from);
  const toVersion = object?.versions.find((item) => item.id === to);

  if (!object || !fromVersion || !toVersion) {
    notFound();
  }

  return <VersionCompare object={object} fromVersion={fromVersion} toVersion={toVersion} />;
}
