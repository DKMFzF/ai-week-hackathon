import { VersionPage } from "@/components/version-page";

export default async function VersionRoute({
  params,
}: {
  params: Promise<{ id: string; versionId: string }>;
}) {
  const { versionId } = await params;
  return <VersionPage versionId={versionId} />;
}
