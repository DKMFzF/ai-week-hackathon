import { notFound } from "next/navigation";

import { ObjectDetail } from "@/components/object-detail";
import { MOCK_OBJECTS, getObject } from "@/lib/mock";

export function generateStaticParams() {
  return MOCK_OBJECTS.map((object) => ({ id: object.id }));
}

export default async function ObjectPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const object = getObject(id);

  if (!object) {
    notFound();
  }

  return <ObjectDetail object={object} />;
}
