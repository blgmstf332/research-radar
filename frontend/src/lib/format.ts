export const count = (value: number | undefined | null) =>
  value == null || !Number.isFinite(value) ? '—' : new Intl.NumberFormat('tr-TR').format(value);
export const fixed = (value: number | undefined | null, digits=4) =>
  value == null || !Number.isFinite(value) ? '—' : new Intl.NumberFormat('tr-TR', {minimumFractionDigits:digits, maximumFractionDigits:digits}).format(value);
export const growth = (value: number | undefined | null) =>
  value == null || !Number.isFinite(value) ? '—' : `${value>0?'+':''}%${fixed(value,2)}`;
export function signal(score: number | undefined | null): {label:string; note:string; tone:'blue'|'amber'|'muted'} {
  if (score == null || !Number.isFinite(score)) return {label:'Skor yok', note:'Bu araştırma birimi için model skoru üretilemedi.', tone:'muted'};
  if (score>=0.45 && score<=0.55) return {label:'Karar sınırına yakın',note:'Modelin 0,50 eşiğine çok yakın. Güçlü bir yön çıkarımı yapılmamalı.',tone:'amber'};
  if (score>0.55) return {label:'Yüksek model sinyali',note:'Model bu konuyu güçlü göreli büyüme adayları arasında önceliklendiriyor. Kesinlik veya olasılık değildir.',tone:'blue'};
  if (score>=0.375) return {label:'İzleme adayı',note:'Geniş izleme aralığında. Yanlış alarm riski yüksektir.',tone:'amber'};
  return {label:'Düşük model sinyali',note:'Model güçlü göreli büyüme yönünde düşük sinyal veriyor. Bu, konunun büyümeyeceği anlamına gelmez.',tone:'muted'};
}
