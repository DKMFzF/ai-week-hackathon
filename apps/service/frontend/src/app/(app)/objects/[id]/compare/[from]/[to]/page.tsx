import { ComparePage } from "@/components/compare-page";

export default async function CompareRoute({
  params,
}: {
  params: Promise<{ id: string; from: string; to: string }>;
}) {
  const { from, to } = await params;
  return <ComparePage fromId={from} toId={to} />;
}
