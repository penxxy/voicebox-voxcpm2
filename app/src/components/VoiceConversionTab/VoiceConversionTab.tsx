import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  ArrowRight,
  Download,
  FileAudio,
  LoaderCircle,
  Play,
  SlidersHorizontal,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { Progress } from '@/components/ui/progress';
import { Slider } from '@/components/ui/slider';
import { useToast } from '@/components/ui/use-toast';
import { apiClient } from '@/lib/api/client';
import type { VoiceConversionResponse } from '@/lib/api/types';
import { convertToWav } from '@/lib/utils/audio';
import { cn } from '@/lib/utils/cn';
import { usePlayerStore } from '@/stores/playerStore';

type SourceKind = 'upload' | 'capture' | 'generation';
type TargetKind = 'profile' | 'upload';
type Mode = 'timbre' | 'timbre_and_style';
type Quality = 'fast' | 'balanced' | 'fine';

const selectClass =
  'h-10 w-full rounded-md border border-input bg-background px-3 text-sm outline-none focus:ring-2 focus:ring-ring';

async function normalizeUpload(file: File): Promise<File> {
  if (file.name.toLowerCase().endsWith('.wav')) return file;
  const wav = await convertToWav(file);
  const stem = file.name.replace(/\.[^.]+$/, '') || 'audio';
  return new File([wav], `${stem}.wav`, { type: 'audio/wav' });
}

function FilePicker({
  file,
  onChange,
  label,
}: {
  file: File | null;
  onChange: (file: File | null) => void;
  label: string;
}) {
  return (
    <label className="flex h-24 cursor-pointer items-center justify-between gap-4 rounded-md border border-dashed border-border px-4 transition-colors hover:border-accent/60 hover:bg-muted/30">
      <span className="flex min-w-0 items-center gap-3">
        <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-muted">
          {file ? <FileAudio className="h-4 w-4" /> : <Upload className="h-4 w-4" />}
        </span>
        <span className="min-w-0">
          <span className="block text-sm font-medium">{file ? file.name : label}</span>
          <span className="block truncate text-xs text-muted-foreground">
            WAV、MP3、FLAC、M4A，最大 300 MB
          </span>
        </span>
      </span>
      {file && (
        <button
          type="button"
          className="shrink-0 rounded-full p-2 text-muted-foreground hover:bg-muted"
          title="移除文件"
          onClick={(event) => {
            event.preventDefault();
            onChange(null);
          }}
        >
          <X className="h-4 w-4" />
        </button>
      )}
      <input
        type="file"
        accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a,.aac,.webm"
        className="hidden"
        onChange={(event) => onChange(event.target.files?.[0] ?? null)}
      />
    </label>
  );
}

function Segmented<T extends string>({
  value,
  options,
  onChange,
}: {
  value: T;
  options: Array<{ value: T; label: string }>;
  onChange: (value: T) => void;
}) {
  return (
    <div className="inline-flex rounded-md border border-border bg-muted/40 p-1">
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          onClick={() => onChange(option.value)}
          className={cn(
            'h-8 rounded px-3 text-xs font-medium transition-colors',
            value === option.value
              ? 'bg-background text-foreground shadow-sm'
              : 'text-muted-foreground hover:text-foreground',
          )}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

function ConversionRow({
  item,
  onPlay,
  onCancel,
  onDelete,
}: {
  item: VoiceConversionResponse;
  onPlay: (item: VoiceConversionResponse, role: 'source' | 'output') => void;
  onCancel: (id: string) => void;
  onDelete: (id: string) => void;
}) {
  const created = new Date(item.created_at).toLocaleString();
  const running = item.status === 'queued' || item.status === 'running';
  return (
    <div className="border-b border-border py-4 last:border-b-0">
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <div className="flex items-center gap-2 text-sm font-medium">
            <span>{item.mode === 'timbre_and_style' ? '音色与表达' : '仅替换音色'}</span>
            <span className="text-xs font-normal text-muted-foreground">{created}</span>
          </div>
          {running && (
            <div className="mt-2 flex items-center gap-3">
              <Progress value={item.progress} className="h-1.5 w-44" />
              <span className="text-xs text-muted-foreground">
                {item.stage === 'loading_model' ? '加载模型' : item.stage === 'converting' ? '转换中' : '排队中'}
              </span>
            </div>
          )}
          {item.status === 'failed' && (
            <p className="mt-1 line-clamp-2 text-xs text-destructive">{item.error}</p>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-1">
          <Button variant="outline" size="sm" title="播放转换前的原音频" onClick={() => onPlay(item, 'source')}>
            <Play className="h-4 w-4" />
            原声
          </Button>
          {item.status === 'completed' && (
            <>
              <Button variant="outline" size="sm" title="播放转换后的音频" onClick={() => onPlay(item, 'output')}>
                <ArrowRight className="h-4 w-4" />
                结果
              </Button>
              <Button variant="ghost" size="icon" title="下载转换结果" asChild>
                <a href={apiClient.getVoiceConversionAudioUrl(item.id)} download>
                  <Download className="h-4 w-4" />
                </a>
              </Button>
            </>
          )}
          {running && (
            <Button variant="ghost" size="icon" title="取消转换" onClick={() => onCancel(item.id)}>
              <X className="h-4 w-4" />
            </Button>
          )}
          {!running && (
            <Button variant="ghost" size="icon" title="删除记录" onClick={() => onDelete(item.id)}>
              <Trash2 className="h-4 w-4" />
            </Button>
          )}
        </div>
      </div>
    </div>
  );
}

export function VoiceConversionTab() {
  const { t } = useTranslation();
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const play = usePlayerStore((state) => state.setAudioWithAutoPlay);
  const [sourceKind, setSourceKind] = useState<SourceKind>('upload');
  const [sourceFile, setSourceFile] = useState<File | null>(null);
  const [sourceId, setSourceId] = useState('');
  const [targetKind, setTargetKind] = useState<TargetKind>('profile');
  const [targetFile, setTargetFile] = useState<File | null>(null);
  const [profileId, setProfileId] = useState('');
  const [sampleId, setSampleId] = useState('');
  const [mode, setMode] = useState<Mode>('timbre');
  const [quality, setQuality] = useState<Quality>('balanced');
  const [similarity, setSimilarity] = useState(0.7);
  const [intelligibility, setIntelligibility] = useState(0);
  const [lengthAdjust, setLengthAdjust] = useState(1);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const profiles = useQuery({ queryKey: ['profiles'], queryFn: () => apiClient.listProfiles() });
  const samples = useQuery({
    queryKey: ['profileSamples', profileId],
    queryFn: () => apiClient.listProfileSamples(profileId),
    enabled: !!profileId,
  });
  const captures = useQuery({
    queryKey: ['captures', 'conversion-source'],
    queryFn: () => apiClient.listCaptures(50, 0),
    enabled: sourceKind === 'capture',
  });
  const generations = useQuery({
    queryKey: ['history', 'conversion-source'],
    queryFn: () => apiClient.listHistory({ limit: 50 }),
    enabled: sourceKind === 'generation',
  });
  const conversions = useQuery({
    queryKey: ['voiceConversions'],
    queryFn: () => apiClient.listVoiceConversions(),
    refetchInterval: (query) =>
      query.state.data?.items.some((item) => item.status === 'queued' || item.status === 'running')
        ? 1000
        : 5000,
  });

  useEffect(() => {
    if (!sampleId && samples.data?.length) {
      setSampleId(samples.data[0].id);
    }
  }, [sampleId, samples.data]);

  const selectedSample = samples.data?.find((sample) => sample.id === sampleId);

  const sourceOptions = useMemo(() => {
    if (sourceKind === 'capture') {
      return captures.data?.items.map((item) => ({
        id: item.id,
        label: item.transcript_refined || item.transcript_raw || `捕获 ${item.id.slice(0, 8)}`,
      })) ?? [];
    }
    if (sourceKind === 'generation') {
      return generations.data?.items.map((item) => ({
        id: item.id,
        label: item.text || `生成 ${item.id.slice(0, 8)}`,
      })) ?? [];
    }
    return [];
  }, [captures.data, generations.data, sourceKind]);

  const create = useMutation({
    mutationFn: async () => {
      const data = new FormData();
      const [normalizedSource, normalizedTarget] = await Promise.all([
        sourceKind === 'upload' && sourceFile ? normalizeUpload(sourceFile) : null,
        targetKind === 'upload' && targetFile ? normalizeUpload(targetFile) : null,
      ]);
      if (normalizedSource) data.append('source_file', normalizedSource);
      if (sourceKind !== 'upload') {
        data.append('source_kind', sourceKind);
        data.append('source_id', sourceId);
      }
      if (normalizedTarget) data.append('target_file', normalizedTarget);
      if (targetKind === 'profile') data.append('target_sample_id', sampleId);
      data.append('mode', mode);
      data.append('quality', quality);
      data.append('similarity', String(similarity));
      data.append('intelligibility', String(intelligibility));
      data.append('length_adjust', String(lengthAdjust));
      return apiClient.createVoiceConversion(data);
    },
    onSuccess: async () => {
      setSourceFile(null);
      await queryClient.invalidateQueries({ queryKey: ['voiceConversions'] });
      toast({ title: '转换任务已开始', description: '第一次使用会先加载模型。' });
    },
    onError: (error: Error) =>
      toast({ title: '无法开始转换', description: error.message, variant: 'destructive' }),
  });

  const remove = useMutation({
    mutationFn: (id: string) => apiClient.deleteVoiceConversion(id),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['voiceConversions'] }),
  });

  const cancel = useMutation({
    mutationFn: (id: string) => apiClient.cancelVoiceConversion(id),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['voiceConversions'] }),
  });

  const ready =
    (sourceKind === 'upload' ? !!sourceFile : !!sourceId) &&
    (targetKind === 'upload' ? !!targetFile : !!sampleId);

  const handlePlay = (item: VoiceConversionResponse, role: 'source' | 'output') => {
    play(
      apiClient.getVoiceConversionAudioUrl(item.id, role),
      `conversion-${item.id}-${role}`,
      item.target_profile_id ?? null,
      role === 'source' ? '转换前' : '转换后',
    );
  };

  const handlePlayTargetSample = () => {
    if (!selectedSample) return;
    play(
      apiClient.getSampleUrl(selectedSample.id),
      `profile-sample-${selectedSample.id}`,
      profileId,
      '目标参考录音',
    );
  };

  return (
    <div className="flex h-full min-h-0 flex-col overflow-hidden">
      <header className="shrink-0 border-b border-border py-5">
        <h1 className="text-xl font-semibold">{t('conversion.title', '声音转换')}</h1>
        <p className="mt-1 text-sm text-muted-foreground">
          {t('conversion.subtitle', '保留原音频的内容，把声音换成另一种音色。')}
        </p>
      </header>

      <div className="grid min-h-0 flex-1 grid-cols-1 gap-8 overflow-y-auto py-6 xl:grid-cols-[minmax(0,1fr)_420px]">
        <div className="min-w-0 space-y-7">
          <section>
            <div className="mb-3 flex items-center justify-between gap-4">
              <div>
                <h2 className="text-sm font-semibold">1. 选择要换声音的音频</h2>
                <p className="mt-1 text-xs text-muted-foreground">内容、停顿和时长主要来自这里。</p>
              </div>
              <Segmented
                value={sourceKind}
                onChange={(value) => {
                  setSourceKind(value);
                  setSourceId('');
                }}
                options={[
                  { value: 'upload', label: '上传' },
                  { value: 'capture', label: '捕获' },
                  { value: 'generation', label: '生成记录' },
                ]}
              />
            </div>
            {sourceKind === 'upload' ? (
              <FilePicker file={sourceFile} onChange={setSourceFile} label="选择原音频" />
            ) : (
              <select className={selectClass} value={sourceId} onChange={(event) => setSourceId(event.target.value)}>
                <option value="">请选择一条音频</option>
                {sourceOptions.map((option) => (
                  <option key={option.id} value={option.id}>{option.label.slice(0, 100)}</option>
                ))}
              </select>
            )}
          </section>

          <section>
            <div className="mb-3 flex items-center justify-between gap-4">
              <div>
                <h2 className="text-sm font-semibold">2. 选择目标音色</h2>
                <p className="mt-1 text-xs text-muted-foreground">建议使用 5–20 秒、干净且单人说话的样本。</p>
              </div>
              <Segmented
                value={targetKind}
                onChange={(value) => {
                  setTargetKind(value);
                  setSampleId('');
                }}
                options={[
                  { value: 'profile', label: '声音档案' },
                  { value: 'upload', label: '临时上传' },
                ]}
              />
            </div>
            {targetKind === 'upload' ? (
              <FilePicker file={targetFile} onChange={setTargetFile} label="选择目标音色样本" />
            ) : (
              <div className="space-y-3">
                <div className={cn('grid grid-cols-1 gap-3', samples.data && samples.data.length > 1 && 'md:grid-cols-2')}>
                  <select
                    className={selectClass}
                    value={profileId}
                    onChange={(event) => {
                      setProfileId(event.target.value);
                      setSampleId('');
                    }}
                  >
                    <option value="">选择声音档案</option>
                    {profiles.data?.filter((profile) => profile.sample_count > 0).map((profile) => (
                      <option key={profile.id} value={profile.id}>{profile.name}</option>
                    ))}
                  </select>
                  {samples.data && samples.data.length > 1 && (
                    <select className={selectClass} value={sampleId} onChange={(event) => setSampleId(event.target.value)} disabled={!profileId}>
                      <option value="">选择目标参考录音</option>
                      {samples.data.map((sample, index) => (
                        <option key={sample.id} value={sample.id}>参考录音 {index + 1}</option>
                      ))}
                    </select>
                  )}
                </div>
                {selectedSample && (
                  <div className="flex items-center justify-between gap-3 rounded-md border border-border bg-muted/20 px-3 py-2">
                    <p className="min-w-0 text-xs text-muted-foreground">
                      {samples.data?.length === 1 ? '已自动使用该声音档案中的参考录音' : '当前选择的录音将决定转换后的目标音色'}
                    </p>
                    <Button type="button" variant="ghost" size="sm" className="shrink-0" onClick={handlePlayTargetSample}>
                      <Play className="h-4 w-4" />
                      试听
                    </Button>
                  </div>
                )}
              </div>
            )}
          </section>

          <section className="border-t border-border pt-6">
            <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
              <div>
                <div className="mb-2 text-sm font-semibold">转换方式</div>
                <Segmented
                  value={mode}
                  onChange={setMode}
                  options={[
                    { value: 'timbre', label: '仅替换音色' },
                    { value: 'timbre_and_style', label: '音色与表达' },
                  ]}
                />
              </div>
              <div>
                <div className="mb-2 text-sm font-semibold">质量</div>
                <Segmented
                  value={quality}
                  onChange={setQuality}
                  options={[
                    { value: 'fast', label: '快速' },
                    { value: 'balanced', label: '均衡' },
                    { value: 'fine', label: '精细' },
                  ]}
                />
              </div>
            </div>

            <button
              type="button"
              className="mt-5 flex items-center gap-2 text-xs text-muted-foreground hover:text-foreground"
              onClick={() => setAdvancedOpen((open) => !open)}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              高级参数
            </button>
            {advancedOpen && (
              <div className="mt-4 grid grid-cols-1 gap-5 border-l-2 border-border pl-4 md:grid-cols-3">
                {[
                  ['音色相似度', similarity, setSimilarity, 0, 1],
                  ['发音清晰度增强', intelligibility, setIntelligibility, 0, 1],
                  ['时长倍率', lengthAdjust, setLengthAdjust, 0.5, 2],
                ].map(([label, value, setter, min, max]) => (
                  <label key={String(label)} className="space-y-3 text-xs">
                    <span className="flex justify-between"><span>{String(label)}</span><span>{Number(value).toFixed(2)}</span></span>
                    <Slider
                      value={[Number(value)]}
                      min={Number(min)}
                      max={Number(max)}
                      step={0.05}
                      onValueChange={([next]) => (setter as (value: number) => void)(next)}
                    />
                  </label>
                ))}
              </div>
            )}
          </section>

          <Button className="w-full md:w-auto" size="lg" disabled={!ready || create.isPending} onClick={() => create.mutate()}>
            {create.isPending ? <LoaderCircle className="animate-spin" /> : <ArrowRight />}
            开始转换
          </Button>
        </div>

        <aside className="min-w-0 border-t border-border pt-6 xl:border-l xl:border-t-0 xl:pl-8 xl:pt-0">
          <div className="mb-2 flex items-center justify-between">
            <h2 className="text-sm font-semibold">最近转换</h2>
            <span className="text-xs text-muted-foreground">{conversions.data?.total ?? 0} 条</span>
          </div>
          {conversions.isLoading ? (
            <div className="flex h-32 items-center justify-center text-muted-foreground"><LoaderCircle className="animate-spin" /></div>
          ) : conversions.data?.items.length ? (
            <div>
              {conversions.data.items.map((item) => (
                <ConversionRow
                  key={item.id}
                  item={item}
                  onPlay={handlePlay}
                  onCancel={(id) => cancel.mutate(id)}
                  onDelete={(id) => remove.mutate(id)}
                />
              ))}
            </div>
          ) : (
            <div className="flex h-36 flex-col items-center justify-center text-center text-muted-foreground">
              <FileAudio className="mb-3 h-6 w-6" />
              <p className="text-sm">转换结果会保存在这里</p>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
