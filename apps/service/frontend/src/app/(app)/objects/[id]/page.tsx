import { ObjectPage } from "@/components/object-page";

export default async function ObjectDetailPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  return <ObjectPage objectId={id} />;
}
