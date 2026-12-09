import { notFound } from "next/navigation";

import { VersionAnalysis } from "@/components/version-analysis";
import { MOCK_OBJECTS, getObject } from "@/lib/mock";

export function generateStaticParams() {
  return MOCK_OBJECTS.flatMap((object) =>
    object.versions.map((version) => ({ id: object.id, versionId: version.id })),
  );
}

export default async function VersionPage({
  params,
}: {
  params: Promise<{ id: string; versionId: string }>;
}) {
  const { id, versionId } = await params;
  const object = getObject(id);
  const version = object?.versions.find((item) => item.id === versionId);

  if (!object || !version) {
    notFound();
  }

  return <VersionAnalysis object={object} version={version} />;
}
