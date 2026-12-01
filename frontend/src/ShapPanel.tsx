import { BarChart3 } from 'lucide-react';
import type { ShapExplanation } from './lib/api';
import { fixed } from './lib/format';

const labels: Record<string, string> = {
  peak_gap_pct:'Son üç yıl zirvesine uzaklık', trend_log_slope:'Dört yıllık log trend eğimi', trend_log_residual:'Trendden sapma', trend_positive_fraction:'Pozitif büyüme dönemlerinin payı', recent_vs_prior_pct:'Son iki yıl / önceki iki yıl', citation_mean_median_gap:'Atıf ortalama-medyan log farkı', citation_coverage:'Atıf örneklem kapsaması', early_to_next_citation_ratio:'Erken ve sonraki atıf log farkı',
  publication_count: '2025 yayın sayısı', log_publication_count: 'Logaritmik yayın sayısı',
  growth_1y_pct: '1 yıllık yayın büyümesi', growth_2y_pct: '2 yıllık yayın büyümesi',
  growth_3y_pct: '3 yıllık yayın büyümesi', growth_acceleration: 'Büyüme ivmesi',
  growth_stability: 'Büyüme değişkenliği', citation_sample_size: 'Atıf örneklem büyüklüğü',
  citation_velocity_1y: '2025 ortalama atıf', citation_velocity_median: '2025 medyan atıf',
  early_citation_mean: 'Erken atıf ortalaması', domain_growth_percentile: 'Alan içi büyüme yüzdeliği',
};
const label = (name: string) => labels[name] || name;
const signed = (value: number) => `${value>0?'+':''}${fixed(value,5)}`;
function inputValue(name: string, value: number) {
  if (name.endsWith('_pct')) return `${fixed(value,2)}%`;
  if (name==='domain_growth_percentile') return `${fixed(value*100,2)}%`;
  if (name==='publication_count'||name==='citation_sample_size') return fixed(value,0);
  return fixed(value,3);
}

export function ShapPanel({explanation,score,threshold=.5}:{explanation?:ShapExplanation|null;score:number;threshold?:number}) {
  const base=explanation?.base_value, final=explanation?.model_score;
  const features=explanation?.features;
  if(explanation?.status!=='ok'||base==null||final==null||!Number.isFinite(base)||!Number.isFinite(final)||!features?.length||
     !features.every(f=>Number.isFinite(f.value)&&Number.isFinite(f.contribution))||
     Math.abs(final-score)>1e-6||Math.abs(base+features.reduce((a,f)=>a+f.contribution,0)-final)>1e-6) {
    return <section className="shap-panel"><div className="panel-title"><BarChart3 size={16}/>Model bu kararı neden verdi?</div><p className="panel-sub">{explanation?.reason||'Bu tahmin için doğrulanmış SHAP açıklaması mevcut değil. Model skoru tek başına gösteriliyor.'}</p></section>;
  }
  const sorted=[...features].sort((a,b)=>Math.abs(b.contribution)-Math.abs(a.contribution));
  let running=base;
  const steps=sorted.map(f=>{const start=running;running+=f.contribution;return {...f,start,end:running}});
  const low=Math.min(0,base,final,...steps.flatMap(f=>[f.start,f.end]));
  const high=Math.max(1,base,final,...steps.flatMap(f=>[f.start,f.end]));
  const position=(v:number)=>100*(v-low)/(high-low);
  const positive=sorted.filter(f=>f.contribution>1e-8).slice(0,2);
  const negative=sorted.filter(f=>f.contribution< -1e-8).slice(0,2);
  return <section className="shap-panel">
    <div className="panel-title"><BarChart3 size={17} color="#81b5fc"/>Model bu kararı neden verdi?</div>
    <p className="panel-sub">{explanation.method || 'SHAP'} · {explanation.method?.startsWith('Sampled')?'Yayın atılımı':'Güçlü göreli büyüme'} · {features.length} model girdisi</p>
    <div className="shap-summary"><div><small>Referans skor</small><strong>{fixed(base,4)}</strong></div><div><small>Toplam katkı</small><strong className={final-base>=0?'shap-positive':'shap-negative'}>{signed(final-base)}</strong></div><div><small>Model skoru</small><strong>{fixed(final,4)}</strong></div></div>
    <div className="shap-insight">{positive.length?<p><span className="shap-positive">Skoru en çok artıran:</span> {positive.map(f=>label(f.feature)).join(', ')}.</p>:null}{negative.length?<p><span className="shap-negative">Skoru en çok azaltan:</span> {negative.map(f=>label(f.feature)).join(', ')}.</p>:null}{!positive.length&&!negative.length?<p>Özellik katkıları yaklaşık sıfırdır.</p>:null}</div>
    <div className="shap-legend"><span><i className="shap-up"/>Skoru artıran</span><span><i className="shap-down"/>Skoru azaltan</span><span>Mutlak etkiye göre sıralandı</span></div>
    <div className="shap-table" role="table" aria-label="SHAP waterfall katkıları">
      <div className="shap-row shap-head" role="row"><span role="columnheader">Özellik / gerçek girdi</span><span role="columnheader">Waterfall · birikimli skor</span><span role="columnheader">Katkı</span></div>
      <div className="shap-row" role="row"><span role="cell">Başlangıç</span><div className="shap-track" role="cell"><i className="shap-marker" style={{left:`${position(base)}%`}}/></div><span role="cell">{fixed(base,5)}</span></div>
      {steps.map(f=><div className="shap-row" role="row" key={f.feature}><div role="cell" title={f.feature}><strong>{label(f.feature)}</strong><small>{inputValue(f.feature,f.value)}</small></div><div className="shap-track" role="cell" aria-label={`${fixed(f.start,5)} → ${fixed(f.end,5)}`}><i className="shap-guide" style={{left:`${position(threshold)}%`}}/><i className={f.contribution>=0?'shap-up shap-segment':'shap-down shap-segment'} style={{left:`${position(Math.min(f.start,f.end))}%`,width:`${Math.abs(position(f.end)-position(f.start))}%`}} title={`${fixed(f.start,5)} → ${fixed(f.end,5)}`}/><i className="shap-marker" style={{left:`${position(f.end)}%`}}/></div><span role="cell" className={f.contribution>0?'shap-positive':f.contribution<0?'shap-negative':''}>{signed(f.contribution)}</span></div>)}
      <div className="shap-row shap-final" role="row"><span role="cell">Nihai skor</span><div className="shap-track" role="cell"><i className="shap-marker" style={{left:`${position(final)}%`}}/></div><span role="cell">{fixed(final,5)}</span></div>
      <div className="shap-row shap-axis" role="row"><span role="cell"/><div role="cell" className="shap-axis-scale"><span>{fixed(low,2)}</span><span style={{left:`${position(threshold)}%`}}>{fixed(threshold,2)} eşik</span><span>{fixed(high,2)}</span></div><span role="cell"/></div>
    </div>
    <p className="panel-sub shap-foot">{explanation.method?.startsWith('Sampled')?'Referans skor, eğitimden seçilen arka plan örneklerinin ortalama model skorudur; katkılar 64 örneklenmiş özellik sıralamasına dayanır.':'Referans skor, modelin ağaçlarındaki eğitim örneklerinin ağırlıklı dağılımına dayanır.'}{explanation.expert?' Bu açıklama yalnızca seçilen uzmanı kapsar; uzman yönlendirme kararını açıklamaz.':''} Katkılar neden-sonuç ilişkisi, kalibre edilmiş olasılık veya model doğruluğu değildir. Yuvarlama nedeniyle görüntülenen toplamda küçük fark olabilir.</p>
  </section>;
}
