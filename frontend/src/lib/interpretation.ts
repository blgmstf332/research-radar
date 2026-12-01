// Presentation only. No change to model scores, targets or training.
export type HistoryPoint = {year:number; publication_count:number};
export type Tone = 'positive'|'negative'|'uncertain'|'neutral';
export type History = {state:'rising'|'declining'|'stable'|'mixed'|'unknown'; title:string; detail:string; small:boolean};
const num=(n:number)=>new Intl.NumberFormat('tr-TR').format(n);
const pct=(n:number)=>`${n>0?'+':n<0?'−':''}%${new Intl.NumberFormat('tr-TR',{maximumFractionDigits:2,minimumFractionDigits:2}).format(Math.abs(n))}`;
function valid(n:number|null|undefined):n is number {return typeof n==='number'&&Number.isFinite(n);}
export function describeHistory(rows:HistoryPoint[]=[]):History {
  const values=new Map<number,number>();
  for(const row of rows) if(valid(row.year)&&valid(row.publication_count)&&row.publication_count>=0&&Number.isInteger(row.publication_count)) values.set(row.year,row.publication_count);
  const a=values.get(2023),b=values.get(2024),c=values.get(2025);
  const small=c!=null&&c<50;
  const last=b!=null&&c!=null?`2024: ${num(b)} → 2025: ${num(c)} yayın${b>0?` (${pct((c-b)/b*100)})`:''}.`:'';
  if(a==null||b==null||c==null||a===0||b===0) return {state:'unknown',title:'Geçmiş eğilim için sınırlı veri',detail:last||'Son üç yılın karşılaştırılabilir yayın sayıları bulunmuyor.',small};
  const overall=(c-a)/a*100, one=(c-b)/b*100, previous=(b-a)/a*100;
  const detail=`2023: ${num(a)}, 2024: ${num(b)}, 2025: ${num(c)} yayın. Son yıl ${pct(one)}; 2023’e göre ${pct(overall)} değişim.`;
  // Small changes are considered stable; two consecutive changes and a meaningful cumulative move are directional.
  if(b<a&&c<b&&overall<=-5) return {state:'declining',title:'Akademik yayın ilgisi azalıyor',detail,small};
  if(b>a&&c>b&&overall>=5) return {state:'rising',title:'Akademik yayın ilgisi artıyor',detail,small};
  if(Math.abs(previous)<5&&Math.abs(one)<5&&Math.abs(overall)<5) return {state:'stable',title:'Yayın hacmi büyük ölçüde yatay',detail,small};
  return {state:'mixed',title:'Yayın eğilimi dalgalı',detail,small};
}
export function interpret(score:number|null|undefined,threshold:number|null|undefined,kind:'topic'|'keyword',history:History) {
  const target=kind==='keyword'?'anlamlı yeni bir yayın zirvesine ulaşma':'diğer araştırma konularına göre güçlü yayın büyümesi gösterme';
  const usable=valid(score)&&score>=0&&score<=1&&valid(threshold)&&threshold>0&&threshold<=1;
  if(!usable) return {title:'Tahmin henüz değerlendirilemiyor',note:'Geçerli model skoru ve karar eşiği bulunmadan gelecek hakkında yorum yapılamaz.',tone:'neutral' as Tone,decision:'Tahmin yok'};
  const positive=score>=threshold;
  const decision=positive?'Eşik üzerinde':'Eşik altında';
  if(Math.abs(score-threshold)<=.05) return {title:'Yükseliş görünümü belirsiz',note:`Modelin ${target} skoru karar eşiğine yakın. ${positive?'Pozitif':'Negatif'} sınıfta olsa da güçlü bir sonuç çıkarılmamalı.`,tone:'uncertain' as Tone,decision};
  if(positive) return {title:history.state==='declining'?'Yeniden yükseliş potansiyeli':history.state==='rising'?'Yükselen araştırma trendi adayı':'Yükseliş potansiyeli taşıyor',note:`Model 2026 yılında ${target} yönünde olumlu sinyal veriyor.${history.state==='declining'?' Geçmişteki düşüşle tahmin ayrışıyor; toparlanma garanti değildir.':''}`,tone:'positive' as Tone,decision};
  return {title:history.state==='declining'?'Akademik ilgisi azalıyor':history.state==='stable'?'Yatay görünüm, güçlü sıçrama sinyali yok':history.state==='rising'?'Yayınlar artıyor, güçlü sıçrama belirsiz':'Güçlü yükseliş sinyali bulunmuyor',note:`Model 2026 yılında ${target} yönünde yeterli sinyal vermiyor. Bu, yayınların mutlaka azalacağı veya konunun önemini kaybedeceği anlamına gelmez.`,tone:'negative' as Tone,decision};
}
export function rankingSignal(score:number|null|undefined,threshold:number|undefined) {
  const unavailable=!valid(score)||!valid(threshold)||score<0||score>1||threshold<=0||threshold>1;
  if(unavailable) return {label:'Tahmin yok',tone:'muted' as const};
  if(Math.abs(score-threshold)<=.05) return {label:'Sınırda / belirsiz',tone:'amber' as const};
  return score>=threshold?{label:'Yükseliş adayı',tone:'blue' as const}:{label:'Güçlü yükseliş sinyali yok',tone:'muted' as const};
}
