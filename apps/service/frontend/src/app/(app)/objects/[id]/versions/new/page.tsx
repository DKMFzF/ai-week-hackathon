import { notFound } from "next/navigation";

import { NewVersion } from "@/components/new-version";
import { MOCK_OBJECTS, getObject } from "@/lib/mock";

export function generateStaticParams() {
  return MOCK_OBJECTS.map((object) => ({ id: object.id }));
}

export default async function NewVersionPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const object = getObject(id);

  if (!object) {
    notFound();
  }

  return <NewVersion object={object} />;
}
