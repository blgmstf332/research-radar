export type View = 'overview' | 'explore' | 'catalog' | 'radar' | 'rising-cs' | 'rising-global';
export type RisingScope = 'computer-science' | 'global';
export type YearPoint = { year: number; publication_count: number; growth_pct?: number | null };
export type Topic = { topic_id: string; topic_name: string; domain?: string };
export type RadarRow = { topic_id: string; topic_name: string; domain: string; score: number; expert?: string };
export type ResearchResult = {
  match_type?: string;
  title_search_scope?: 'title_exact_phrase' | 'title_abstract_all_terms' | null;
  search_terms?: string[] | null;
  topic_name?: string;
  topic_id?: string | null;
  keyword_id?: string | null;
  query?: string;
  total_publications?: number;
  active_years?: number;
  latest_growth_pct?: number | null;
  data_status?: string;
  message?: string;
  yearly_data?: YearPoint[];
  source_note?: string;
};
export type CitationSample = {
  works?: number;
  velocity_2025_mean?: number;
  velocity_2025_median?: number;
  early_citation_mean?: number;
};
export type ShapFeature = {feature: string; value: number; contribution: number};
export type ShapExplanation = {
  status: 'ok' | 'unavailable'; reason?: string; method?: string; positive_class?: number;
  base_value?: number; model_score?: number; expert?: string | null; features?: ShapFeature[];
};
export type PredictionV7 = {
  automatic_gate_passed?: boolean; manual_activation?: {note?: string};
  threshold?: number; uses_citations?: boolean; prior_peak?: number; required_next_count?: number; validation?: {method?:string; seen?:{ap?:number;p20?:number;precision?:number;recall?:number;n?:number}; heldout?:{ap?:number;p20?:number;precision?:number;recall?:number;n?:number}};
  explanation?: ShapExplanation | null;
  prediction_available?: boolean;
  reason?: string;
  model_score?: number;
  candidate_status?: string;
  inference_source?: string;
  observed_trend?: {publication_count_2024?: number; publication_count_2025?: number; growth_2025_pct?: number};
  citation_sample?: CitationSample;
  warning?: string;
};
export type PredictionV6 = { explanation?: ShapExplanation | null; status?: string; score?: number | null; expert?: string; reason?: string; model?: string };
export type SuggestedTopic = { kind: 'topic' | 'keyword'; id: string; name: string; matched_component?: string; name_similarity?: number; source?: 'name_similarity' | 'works_aggregation'; matched_works?: number; matched_share?: number | null; prediction?: SavedPrediction };
export type SavedPrediction = { available: boolean; model?: 'V6' | 'V8'; score?: number; rank?: number; pool?: number; threshold?: number | null; label?: 'strong_candidate' | 'rising_candidate' | 'lower_signal' | 'unlabeled'; label_text?: string; basis?: string; reason?: string };
export type RisingItem = { id: string; name: string; label?: string; rank: number; pool: number };
export type Suggestions = { query: string; components: { component: string; source?: string; options: SuggestedTopic[] }[]; notice?: string; works_search?: { search_terms: string[]; relaxed: boolean; matched_works: number } | null; predictions?: { available: boolean; rising_topics: RisingItem[]; rising_keywords: RisingItem[]; note?: string | null }; keyword_verdict?: KeywordVerdict };
export type KeywordVerdict = { available: boolean; basis?: 'keyword_v8_saved' | 'keyword_v8_live' | 'topic_v6_saved' | null; header?: string; note?: string; live_keyword_ids?: string[]; verdict: 'rising' | 'weak' | 'mixed' | 'unavailable'; text: string; detail: string; positive?: number; evaluated?: number; mean_rank_percentile?: number; keywords?: { id: string; name: string; label: string; rank: number; pool: number }[] };

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) { super(message); this.name = 'ApiError'; this.status = status; }
}

const BASE = import.meta.env.VITE_API_BASE || '/api';

export async function request<T>(path: string, params?: Record<string, string | number>, timeout = 30000, signal?: AbortSignal): Promise<T> {
  const pathUrl = new URL(`${BASE}${path}`, window.location.origin);
  Object.entries(params || {}).forEach(([key, value]) => pathUrl.searchParams.set(key, String(value)));
  const aborter = new AbortController();
  const timer = window.setTimeout(() => aborter.abort(), timeout);
  const onAbort = () => aborter.abort();
  signal?.addEventListener('abort', onAbort, {once:true});
  try {
    const resp = await fetch(pathUrl.toString(), {signal: aborter.signal, headers: {Accept: 'application/json'}});
    if (!resp.ok) {
      let msg = `Sunucu yanıtı: HTTP ${resp.status}`;
      try { const payload = await resp.json(); if (typeof payload?.detail === 'string') msg = payload.detail; } catch { /* preserve HTTP status */ }
      throw new ApiError(resp.status, msg);
    }
    return await resp.json() as T;
  } catch (error) {
    if (error instanceof Error && error.name === 'AbortError') throw new Error('İstek zaman aşımına uğradı veya iptal edildi.');
    throw error;
  } finally {
    window.clearTimeout(timer);
    signal?.removeEventListener('abort', onAbort);
  }
}

export const getHealth = () => request<Record<string, unknown>>('/health', undefined, 5000);
export const getTopics = () => request<{topics: Topic[]}>('/topics', undefined, 45000);
export const getTrend = (id: string) => request<{yearly_data: YearPoint[]}>(`/trends/${encodeURIComponent(id)}`);
export const resolveQuery = (query: string) => request<ResearchResult>('/research/resolve', {query}, 120000);
export const getV6 = (id: string) => request<PredictionV6>(`/predictions/v6/${encodeURIComponent(id)}`);
export const predictNewV6 = (id: string) => request<PredictionV6>('/research/predict-topic-v6', {topic_id: id}, 180000);
export const getV7 = (id: string) => request<PredictionV7>(`/predictions/v8/keywords/${encodeURIComponent(id)}`, undefined, 180000);
export const getSuggestions = (query: string) => request<Suggestions>('/research/related', {query}, 150000);
export const getLiveKeywordVerdict = (ids: string) => request<KeywordVerdict>('/research/keyword-verdict/live', {ids}, 300000);
export const getRelatedSeries = (kind: string, entity_id: string) => request<ResearchResult>('/research/related/series', {kind,entity_id}, 120000);
export const getRadar = async (): Promise<RadarRow[]> => {
  const resp = await fetch('/radar-v6.json', {cache:'no-store'});
  if (!resp.ok) throw new Error('Radar verisi bulunamadı. Kurulum dosyasını yeniden çalıştırın.');
  const data = await resp.json() as {predictions?: RadarRow[]};
  return Array.isArray(data.predictions) ? data.predictions : [];
};

export function normalizeTrend(years: YearPoint[]): YearPoint[] {
  return years.filter((row) => Number.isFinite(Number(row.year)) && Number.isFinite(Number(row.publication_count)))
    .map(row => ({year:Number(row.year), publication_count: Number(row.publication_count), growth_pct:row.growth_pct}))
    .sort((a,b)=>a.year-b.year);
}
export function fromTopic(t: Topic, yearly_data: YearPoint[]): ResearchResult {
  const years = normalizeTrend(yearly_data).filter(row => row.year>=2016 && row.year <=2025);
  const current = years.find(row => row.year === 2025)?.publication_count;
  const prev = years.find(row => row.year === 2024)?.publication_count;
  return {match_type:'local_topic',topic_id:t.topic_id,topic_name:t.topic_name,query:t.topic_name,
    yearly_data:years,total_publications:years.reduce((a,b)=>a+b.publication_count,0),active_years:years.filter(y=>y.publication_count>0).length,
    latest_growth_pct: (current != null && prev != null && prev > 0) ? ((current-prev)/prev)*100 : null};
}
export type V7RadarRow = {threshold?:number; keyword_id: string; keyword_name: string; model_score: number; candidate_status: string; observed_trend?: {growth_2025_pct?:number}};
export const getV7Radar = () => request<{predictions: V7RadarRow[]}>('/predictions/v8/keywords', {limit:400}, 60000);
export type RisingTopic = {
  rank: number; topic_id: string; topic_name: string; domain?: string | null; field?: string | null; subfield?: string | null;
  score: number; expert?: string | null; prediction?: number | null;
  publication_count_2024?: number | null; publication_count_2025?: number | null; growth_2025_pct?: number | null; growth_3y_pct?: number | null;
};
export type RisingTopics = {
  scope: RisingScope; scope_label: string; scope_definition: string; model: string; target: string;
  feature_year: number; target_year: number; score_type: string; score_calibrated: boolean;
  candidate_pool: number; coverage_note: string; note: string; returned: number; items: RisingTopic[];
};
export const getRisingTopics = (scope: RisingScope, limit = 10) => request<RisingTopics>('/rankings/v6/rising-topics', {scope, limit}, 30000);
export type RisingKeyword = V7RadarRow & {
  rank: number; prior_peak?: number; required_next_count?: number;
  observed_trend?: {publication_count_2024?: number; publication_count_2025?: number; growth_2025_pct?: number};
};
export type RisingKeywords = {
  scope: RisingScope; scope_label: string; scope_definition: string; model: string; target: string;
  feature_year: number; target_year: number; threshold: number; score_type: string; score_calibrated: boolean;
  candidate_pool: number; note: string; returned: number; items: RisingKeyword[];
};
export const getRisingKeywords = (scope: RisingScope, limit = 10) => request<RisingKeywords>('/rankings/v8/rising-keywords', {scope, limit}, 60000);
