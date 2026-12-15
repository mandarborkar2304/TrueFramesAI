export type Page = 'detect' | 'about';

export interface User {
  id: number;
  username: string;
  email: string;
}

export interface HealthStatus {
  status: string;
  cnn_available: boolean;
  tri_stream: boolean;
  model_version: string;
  analysis_mode: 'trained_cnn+forensics' | 'forensics_heuristic';
  max_upload_bytes: number;
}

export interface ElaMetrics {
  score: number;
  mean_error: number;
  std_error: number;
  p95_error: number;
  high_error_ratio: number;
  spatial_cv: number;
  scale_ratio: number;
  heatmap_data_uri: string;
}

export interface BlockNoiseMetrics {
  block_score: number;
  block_grid_cv: number;
  noise_score: number;
  noise_cv: number;
  cfa_score: number;
  suspicious_regions: number;
}

export interface AnalysisResponse {
  id: number | null;
  persisted: boolean;
  filename: string;
  created_at: string | null;
  image_url: string | null;
  is_forged: boolean;
  confidence: number;
  forgery_probability: number;
  analysis_mode: 'trained_cnn+forensics' | 'forensics_heuristic';
  model_version: string;
  cnn_available: boolean;
  cnn_score: number | null;
  localization_map_uri: string | null;
  modality_gates: {
    semantic_rgb: number;
    noise_srm_bayar: number;
    frequency_ela_dct: number;
  } | null;
  image_metadata: {
    width: number;
    height: number;
    format: string;
  };
  ela: ElaMetrics;
  block_noise: BlockNoiseMetrics;
  findings: string[];
}

export interface AnalysisHistoryItem {
  id: number;
  filename: string;
  image_format: string;
  image_width: number;
  image_height: number;
  is_forged: boolean;
  confidence: number;
  analysis_mode: string;
  model_version: string;
  ela_score: number;
  block_score: number;
  noise_score: number;
  cfa_score: number;
  cnn_score: number | null;
  image_url: string | null;
  created_at: string;
}
