// Hand-written mirror of the backend contracts (src/aerosafe/contracts) and server models.
// Datetimes travel as ISO strings.

export type RecordingSource = 'file' | 'sim' | 'hardware';
export type Verdict = 'ok' | 'watch' | 'stop';
export type MatchStatus = 'stable' | 'growing' | 'new' | 'gone';
export type ComparisonIssue = 'no_scans' | 'baseline_missing' | 'grid_mismatch';

export interface PartInfo {
  part_id: string;
  description: string;
  created_at: string;
}

export interface Defect {
  id: string;
  x_mm: number;
  depth_mm: number;
  size_mm: number;
  peak_amplitude: number;
  risk_score: number;
}

export interface DetectionResult {
  defects: Defect[];
  image_ref: string;
  detected_at: string;
}

export interface CalibrationParams {
  sound_speed_m_s: number;
  electronics_delay_s: number;
  detection_threshold: number;
  repeatability_cv: number | null;
  calibrated_at: string;
  source: string;
}

export interface StoredScan {
  scan_id: string;
  part_id: string;
  scanned_at: string;
  position_index: number;
  source: RecordingSource;
  ambient_temp_c: number | null;
  is_baseline: boolean;
  notes: string;
  detection: DetectionResult;
  calibration: CalibrationParams;
  processing_json: string;
  has_fmc: boolean;
  has_thermal: boolean;
  channels_agree: boolean | null;
  thermal_confirms: Record<string, boolean> | null;
}

/** Hot region of a thermal frame: pixel box, excess over the air, centre x on the part (no depth). */
export interface ThermalZone {
  row_px: number;
  col_px: number;
  height_px: number;
  width_px: number;
  n_px: number;
  max_delta_c: number;
  max_temp_c: number;
  x_mm: number;
}

export interface DefectThermalCheck {
  defect_id: string;
  confirmed: boolean;
  nearest_zone_mm: number | null;
}

/** GET /scans/{id}/thermal: frame in excess over the air, rows by columns. */
export interface ThermalView {
  scan_id: string;
  captured_at: string;
  ambient_temp_c: number;
  deltas_c: number[][];
  scale_mm_per_px: number;
  offset_x_mm: number;
  agree_radius_mm: number;
  zones: ThermalZone[];
  checks: DefectThermalCheck[];
  channels_agree: boolean;
}

export interface SliceImage {
  amplitudes: number[][];
  x_grid_mm: number[];
  z_grid_mm: number[];
  position_index: number;
}

export interface MatchedDefect {
  baseline_defect: Defect | null;
  current_defect: Defect | null;
  distance_mm: number | null;
  status: MatchStatus;
}

export interface TrackPoint {
  scan_id: string;
  scanned_at: string;
  size_mm: number;
  peak_amplitude: number;
  risk_score: number;
}

export interface GrowthForecast {
  slope_mm_per_scan: number;
  scans_to_critical: number | null;
  n_points: number;
  reason: string;
}

export interface ComparisonReport {
  part_id: string;
  baseline_scan_id: string;
  current_scan_id: string;
  shift_x_mm: number;
  shift_z_mm: number;
  registration_applied: boolean;
  matches: MatchedDefect[];
  verdict: Verdict;
}

export interface TrackResponse {
  points: TrackPoint[];
  forecast: GrowthForecast;
}

export interface GrowthSettings {
  critical_size_mm: number;
  growth_min_delta_mm: number;
  growth_significance_factor: number;
  forecast_min_points: number;
  max_match_distance_mm: number;
}

export interface PartRow {
  part: PartInfo;
  scan_count: number;
  last_scan_at: string | null;
  last_defect_count: number | null;
  baseline_scanned_at: string | null;
  verdict: Verdict | null;
  comparison_issue: ComparisonIssue | null;
}

export interface ScanRow {
  scan: StoredScan;
  defect_count: number;
  max_risk: number;
  verdict: Verdict | null;
}

export interface FocusDefect {
  x_mm: number;
  depth_mm: number;
  points: TrackPoint[];
  forecast: GrowthForecast;
}

export interface PartOverview {
  part: PartInfo;
  scans: ScanRow[];
  baseline_scan_id: string | null;
  latest_comparison: ComparisonReport | null;
  comparison_issue: ComparisonIssue | null;
  comparison_message: string | null;
  growth_since_baseline_mm: number | null;
  focus: FocusDefect | null;
}

export type JobStatus = 'running' | 'done' | 'cancelled' | 'failed';
export type JobStage = 'queued' | 'acquire' | 'tfm' | 'detect' | 'save' | 'finished';

export interface ScanJobState {
  job_id: string;
  part_id: string;
  status: JobStatus;
  stage: JobStage;
  stages_done: number;
  stages_total: number;
  scan_id: string | null;
  has_live_slice: boolean;
  crack_points: number;
  calibrated_at: string;
  started_at: string;
  error: string | null;
}

export interface DepthCheck {
  reference_mm: number;
  measured_mm: number;
  error_mm: number;
  tolerance_mm: number;
  passed: boolean;
  calibrated_at: string;
}

export type CalibrationStep = 'two-plates' | 'threshold' | 'repeatability';
