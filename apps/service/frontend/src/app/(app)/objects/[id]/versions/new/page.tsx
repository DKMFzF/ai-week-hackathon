import { NewVersionPage } from "@/components/new-version-page";

export default async function NewVersionRoute({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  return <NewVersionPage objectId={id} />;
}
