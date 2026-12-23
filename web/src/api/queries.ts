import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { request } from './client';
import type {
  CalibrationParams,
  CalibrationStep,
  ComparisonReport,
  DepthCheck,
  GrowthSettings,
  PartInfo,
  PartOverview,
  PartRow,
  ScanJobState,
  SliceImage,
  StoredScan,
  ThermalView,
  TrackResponse,
} from './types';

// Query keys are stable arrays of ids; every list and card keeps its previous data while
// refetching (placeholderData: keepPreviousData is also the client-wide default).

export const keys = {
  partsOverview: ['parts-overview'] as const,
  partOverview: (partId: string) => ['part-overview', partId] as const,
  scan: (scanId: string) => ['scan', scanId] as const,
  slice: (scanId: string) => ['slice', scanId] as const,
  thermal: (scanId: string) => ['thermal', scanId] as const,
  comparison: (partId: string, scanId: string) => ['comparison', partId, scanId] as const,
  track: (partId: string, xMm: number, depthMm: number) => ['track', partId, xMm, depthMm] as const,
  growthSettings: ['growth-settings'] as const,
  calibration: ['calibration'] as const,
  depthCheck: ['depth-check'] as const,
  job: (jobId: string) => ['scan-job', jobId] as const,
  jobSlice: (jobId: string) => ['scan-job-slice', jobId] as const,
};

const enc = encodeURIComponent;

export function usePartsOverview() {
  return useQuery({
    queryKey: keys.partsOverview,
    queryFn: () => request<PartRow[]>('GET', '/parts-overview'),
    placeholderData: keepPreviousData,
  });
}

export function usePartOverview(partId: string) {
  return useQuery({
    queryKey: keys.partOverview(partId),
    queryFn: () => request<PartOverview>('GET', `/parts/${enc(partId)}/overview`),
    placeholderData: keepPreviousData,
  });
}

export function useScan(scanId: string) {
  return useQuery({
    queryKey: keys.scan(scanId),
    queryFn: () => request<StoredScan>('GET', `/scans/${enc(scanId)}`),
    placeholderData: keepPreviousData,
  });
}

/** Stored slices never change: fetched once. */
export function useSlice(scanId: string | null) {
  return useQuery({
    queryKey: keys.slice(scanId ?? ''),
    queryFn: () => request<SliceImage>('GET', `/scans/${enc(scanId ?? '')}/slice`),
    enabled: scanId !== null,
    staleTime: Infinity,
    placeholderData: keepPreviousData,
  });
}

/** Stored thermal frames never change: fetched once, only for scans that have one. */
export function useThermal(scanId: string | null) {
  return useQuery({
    queryKey: keys.thermal(scanId ?? ''),
    queryFn: () => request<ThermalView>('GET', `/scans/${enc(scanId ?? '')}/thermal`),
    enabled: scanId !== null,
    staleTime: Infinity,
    placeholderData: keepPreviousData,
  });
}

export function useComparison(partId: string | null, scanId: string | null) {
  return useQuery({
    queryKey: keys.comparison(partId ?? '', scanId ?? ''),
    queryFn: () =>
      request<ComparisonReport>('GET', `/parts/${enc(partId ?? '')}/comparison/${enc(scanId ?? '')}`),
    enabled: partId !== null && scanId !== null,
    placeholderData: keepPreviousData,
  });
}

export function useTrack(partId: string | null, point: { x_mm: number; depth_mm: number } | null) {
  return useQuery({
    queryKey: keys.track(partId ?? '', point?.x_mm ?? 0, point?.depth_mm ?? 0),
    queryFn: () =>
      request<TrackResponse>(
        'GET',
        `/parts/${enc(partId ?? '')}/track?x_mm=${point?.x_mm ?? 0}&depth_mm=${point?.depth_mm ?? 0}`,
      ),
    enabled: partId !== null && point !== null,
    placeholderData: keepPreviousData,
  });
}

export function useGrowthSettings() {
  return useQuery({
    queryKey: keys.growthSettings,
    queryFn: () => request<GrowthSettings>('GET', '/settings/ultrasound'),
    staleTime: Infinity,
  });
}

export function useCalibration() {
  return useQuery({
    queryKey: keys.calibration,
    queryFn: () => request<CalibrationParams>('GET', '/calibration'),
    placeholderData: keepPreviousData,
  });
}

export function useDepthCheck(enabled: boolean) {
  return useQuery({
    queryKey: keys.depthCheck,
    queryFn: () => request<DepthCheck>('GET', '/calibration/depth-check'),
    enabled,
    placeholderData: keepPreviousData,
  });
}

/** The only polling in the app: 1 s while the job runs, off afterwards. */
export function useScanJob(jobId: string) {
  return useQuery({
    queryKey: keys.job(jobId),
    queryFn: () => request<ScanJobState>('GET', `/scan-jobs/${enc(jobId)}`),
    refetchInterval: (query) => (query.state.data?.status === 'running' ? 1000 : false),
    placeholderData: keepPreviousData,
  });
}

export function useJobSlice(jobId: string, ready: boolean) {
  return useQuery({
    queryKey: keys.jobSlice(jobId),
    queryFn: () => request<SliceImage>('GET', `/scan-jobs/${enc(jobId)}/slice`),
    enabled: ready,
    staleTime: Infinity,
  });
}

export function useCreatePart() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (part: PartInfo) => request<PartInfo>('POST', '/parts', part),
    onSuccess: () => client.invalidateQueries({ queryKey: keys.partsOverview }),
  });
}

export function useSetBaseline(partId: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (scanId: string) =>
      request<StoredScan>('PUT', `/parts/${enc(partId)}/baseline/${enc(scanId)}`),
    onSuccess: async () => {
      await Promise.all([
        client.invalidateQueries({ queryKey: keys.partOverview(partId) }),
        client.invalidateQueries({ queryKey: keys.partsOverview }),
        client.invalidateQueries({ queryKey: ['comparison', partId] }),
      ]);
    },
  });
}

export function useStartScan(partId: string) {
  return useMutation({
    mutationFn: () => request<ScanJobState>('POST', `/parts/${enc(partId)}/scan-sim`),
  });
}

export function useCancelJob(jobId: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: () => request<ScanJobState>('POST', `/scan-jobs/${enc(jobId)}/cancel`),
    onSuccess: (state) => client.setQueryData(keys.job(jobId), state),
  });
}

export function useCalibrationStep(step: CalibrationStep) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: () => request<CalibrationParams>('POST', `/calibration/${step}`),
    onSuccess: async (params) => {
      client.setQueryData(keys.calibration, params);
      await client.invalidateQueries({ queryKey: keys.depthCheck });
    },
  });
}

export function invalidateAfterScan(client: ReturnType<typeof useQueryClient>, partId: string) {
  return Promise.all([
    client.invalidateQueries({ queryKey: keys.partOverview(partId) }),
    client.invalidateQueries({ queryKey: keys.partsOverview }),
  ]);
}
