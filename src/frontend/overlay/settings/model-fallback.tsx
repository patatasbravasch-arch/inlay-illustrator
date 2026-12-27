/** Backup analyzer models (Pi addition): the connections tried in order when the main analyzer connection fails. */
import { useEffect, useRef, useState } from "preact/hooks";
import type { AnalysisFallback, AnalysisFallbackSettings, LlmConnectionSummary } from "../../../shared/contract/rpc.js";
import { useApp, useRpcQuery } from "../../state/app-state.js";
import { toRpcError } from "../../rpc/client.js";
import { Button, ChevronDownIcon, ChevronUpIcon, IconButton, Select, Switch, TrashIcon } from "../ui/index.js";
import { PlugIcon, PlusIcon, SpinnerIcon } from "./icons.js";
import { COMMON_LABELS as C, FALLBACK_LABELS as F } from "./labels.js";
import { llmConnectionOptions, modelOptions, testErrorMessage } from "./model.js";
import { Card } from "./parts.js";

/** A row keeps its key while it moves; a new row has no connection yet and is not saved. */
type Row = AnalysisFallback & { key: number };

export function FallbackCard({ connections }: { connections: readonly LlmConnectionSummary[] }) {
  const app = useApp();
  const saved = useRpcQuery("analysisFallback.get", {});
  const [enabled, setEnabled] = useState(true);
  const [rows, setRows] = useState<Row[] | null>(null);
  const [error, setError] = useState("");
  const nextKey = useRef(0);
  /** Saves run one after another, so the last change wins. */
  const saves = useRef<Promise<unknown>>(Promise.resolve());

  const show = (settings: AnalysisFallbackSettings) => {
    setEnabled(settings.enabled);
    setRows(settings.fallbacks.map((f) => ({ ...f, key: nextKey.current++ })));
  };
  useEffect(() => {
    if (saved.data && !rows) show(saved.data.settings);
  }, [saved.data]);

  const save = (nextEnabled: boolean, nextRows: Row[]) => {
    setEnabled(nextEnabled);
    setRows(nextRows);
    const settings = { enabled: nextEnabled, fallbacks: nextRows.filter((r) => r.connectionId).map(({ connectionId, model }) => ({ connectionId, model })) };
    saves.current = saves.current.then(() => app.call("analysisFallback.set", { settings })).then(() => setError(""), (e) => setError(C.saveFailed(toRpcError(e).message)));
  };
  const move = (index: number, by: number) => {
    const next = [...rows!];
    const [row] = next.splice(index, 1);
    next.splice(index + by, 0, row!);
    save(enabled, next);
  };

  return (
    <Card title={F.title} data-model-fallbacks=""
      end={<Switch aria-label={F.toggle} checked={enabled} disabled={!rows} onCheckedChange={(on) => save(on, rows!)} />}>
      <p class="text-xs leading-relaxed text-muted-foreground">{!enabled ? F.off : rows && !rows.length ? F.empty : F.description}</p>
      {rows && enabled ? rows.map((row, i) => (
        <FallbackRow key={row.key} row={row} position={i + 1} last={i === rows.length - 1} connections={connections}
          onChange={(patch) => save(enabled, rows.map((r) => (r === row ? { ...r, ...patch } : r)))}
          onMove={(by) => move(i, by)} onRemove={() => save(enabled, rows.filter((r) => r !== row))} />
      )) : null}
      {rows && enabled ? (
        <div>
          <Button variant="subtle" size="sm" onClick={() => setRows([...rows, { connectionId: "", model: "", key: nextKey.current++ }])}>
            <PlusIcon className="size-3.5" />{F.add}
          </Button>
        </div>
      ) : null}
      {error || saved.error ? <p role="alert" class="text-xs text-destructive">{error || F.loadFailed}</p> : null}
    </Card>
  );
}

function FallbackRow({ row, position, last, connections, onChange, onMove, onRemove }: {
  row: Row;
  position: number;
  last: boolean;
  connections: readonly LlmConnectionSummary[];
  onChange: (patch: Partial<AnalysisFallback>) => void;
  onMove: (by: number) => void;
  onRemove: () => void;
}) {
  const app = useApp();
  const connection = connections.find((c) => c.id === row.connectionId);
  const models = useRpcQuery("connections.listLlmModels", connection ? { connectionId: connection.id } : null);
  const [test, setTest] = useState<{ status: "idle" | "loading" | "ok" | "failed"; text: string }>({ status: "idle", text: "" });
  /** A result for an earlier choice is dropped. */
  const run = useRef(0);
  useEffect(() => {
    run.current += 1;
    setTest({ status: "idle", text: "" });
  }, [row.connectionId, row.model]);

  const runTest = async () => {
    const id = ++run.current;
    setTest({ status: "loading", text: F.testing });
    const timeoutMs = Math.max(60_000, (app.state.config?.analysis.timeoutMs ?? 0) + 15_000);
    const result = await app.call("analyzer.testMessage", { analysis: { connectionId: row.connectionId, model: row.model } }, { timeoutMs })
      .catch((e) => ({ ok: false, latencyMs: 0, error: toRpcError(e) }));
    if (id !== run.current) return;
    setTest(result.ok ? { status: "ok", text: F.works((result.latencyMs / 1000).toFixed(1)) } : { status: "failed", text: testErrorMessage(result.error) });
  };

  const options = [{ value: "", label: F.choose }, ...llmConnectionOptions(connections, row.connectionId).slice(1)];
  return (
    <div class="grid min-w-0 gap-2 rounded-md bg-surface-prompt-field p-3" data-model-fallback={position}>
      <div class="flex items-center justify-between gap-2">
        <span class="text-xs font-bold tabular-nums">{position}</span>
        <div class="flex items-center gap-1">
          <IconButton label={F.up(position)} disabled={position === 1} onClick={() => onMove(-1)}><ChevronUpIcon /></IconButton>
          <IconButton label={F.down(position)} disabled={last} onClick={() => onMove(1)}><ChevronDownIcon /></IconButton>
          <IconButton label={F.remove(position)} onClick={onRemove}><TrashIcon /></IconButton>
        </div>
      </div>
      <div class="grid min-w-0 gap-2 md:grid-cols-2">
        <Select aria-label={F.connection(position)} value={row.connectionId} options={options} onValueChange={(connectionId) => onChange({ connectionId, model: "" })} />
        <Select aria-label={F.model(position)} value={row.model} disabled={!row.connectionId}
          options={modelOptions(models.data?.models ?? [], row.model, connection?.model ?? "")} onValueChange={(model) => onChange({ model })} />
      </div>
      <div class="flex min-w-0 flex-wrap items-center gap-3">
        <Button variant="subtle" size="sm" disabled={!row.connectionId || test.status === "loading"} onClick={() => void runTest()}>
          {test.status === "loading" ? <SpinnerIcon className="size-3.5" /> : <PlugIcon className="size-3.5" />}{F.test}
        </Button>
        <span role="status" class={`min-w-0 text-xs [overflow-wrap:anywhere] ${test.status === "failed" ? "text-destructive" : test.status === "ok" ? "text-success" : "text-muted-foreground"}`}>{test.text}</span>
      </div>
    </div>
  );
}
