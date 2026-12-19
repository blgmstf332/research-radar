import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import {
  Activity, ArrowRight, ArrowUpRight, BarChart3, BookOpen, BookOpenText,
  CheckCircle2, ChevronDown, ChevronLeft, ChevronRight, CircleHelp, Compass, Cpu,
  Database, Download, ExternalLink, Filter, FlaskConical, Globe2, Layers3, LayoutDashboard,
  LibraryBig, Menu, Minus, Network, Radar, RefreshCw, Search, ShieldCheck, Sparkles, TrendingDown, TrendingUp,
  Zap,
} from 'lucide-react';
import {
  Area, AreaChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip,
  XAxis, YAxis,
} from 'recharts';
import {
  ApiError, fromTopic, getHealth, getLiveKeywordVerdict, getRadar, getRelatedSeries, getSuggestions, getTopics,
  getRisingKeywords, getRisingTopics, getTrend, getV6, getV7, getV7Radar, normalizeTrend, predictNewV6, resolveQuery,
  type PredictionV6, type PredictionV7, type RadarRow, type ResearchResult, type RisingKeywords, type RisingScope, type RisingTopics,
  type KeywordVerdict, type SavedPrediction, type SuggestedTopic, type Suggestions, type Topic, type V7RadarRow, type View, type YearPoint,
} from './lib/api';
import { count, fixed, growth } from './lib/format';
import { describeHistory, interpret, rankingSignal } from './lib/interpretation';
import { ShapPanel } from './ShapPanel';

const yearsRange = '2016–2025';
const initialView = (): View => {
  const current = window.location.hash.replace('#', '');
  return (['explore','catalog','radar','rising-cs','rising-global'] as string[]).includes(current) ? current as View : 'overview';
};
const navItems: {key:View;label:string;icon:typeof LayoutDashboard}[] = [
  {key:'overview',label:'Genel Bakış',icon:LayoutDashboard},
  {key:'explore',label:'Konu Keşfi',icon:Compass},
  {key:'catalog',label:'Konu Kataloğu',icon:LibraryBig},
  {key:'radar',label:'2026 Trend Radar',icon:Radar},
  {key:'rising-cs',label:'CS · 2026 Yükselenler',icon:Cpu},
  {key:'rising-global',label:'Dünya · 2026 Yükselenler',icon:TrendingUp},
];
const COLORS = ['#578dff','#51d0e4','#867aff','#3ba7b6','#e9ad6e','#6d8cac'];

function Badge({children,tone='blue'}:{children:ReactNode;tone?:'blue'|'amber'|'muted'}) {
  return <span className={`badge ${tone==='blue'?'':tone}`}>{children}</span>;
}
function Section({title,sub,action}:{title:string;sub?:string;action?:ReactNode}) {
  return <div className="section-title"><div><h2>{title}</h2>{sub&&<p style={{marginTop:5}}>{sub}</p>}</div>{action}</div>;
}
function HeaderText({label,title,desc}:{label:string;title:string;desc:string}) {
  return <div className="page-heading"><div><div className="eyebrow">{label}</div><h1 className="page-title">{title}</h1><p className="page-description">{desc}</p></div></div>;
}
function Empty({icon:Icon=Database,title,text}:{icon?:typeof Database;title:string;text:string}) {
  return <div className="empty-state"><Icon size={30} strokeWidth={1.4}/><strong>{title}</strong><p>{text}</p></div>;
}
function Loading({text='Veriler yükleniyor...'}:{text?:string}) {return <div className="empty-state"><div className="loading-spinner"/><p>{text}</p></div>}
function Notice({text,tone='blue'}:{text:string;tone?:'blue'|'amber'|'error'}) {return <div className={`info-box ${tone==='blue'?'':tone}`}>{text}</div>}

function PublicationChart({years,compact=false}:{years:YearPoint[];compact?:boolean}) {
  const data = normalizeTrend(years).filter(d=>d.year>=2016 && d.year<=2025);
  if (!data.length) return <Empty icon={BarChart3} title="Yayın grafiği bulunamadı" text="Bu konu için doğrulanmış yıllık yayın sayımları bulunmuyor."/>;
  return <div className="chart-wrap" style={{height:compact?265:340}}>
    <ResponsiveContainer width="100%" height="100%">
      <AreaChart data={data} margin={{top:16,right:10,left:-18,bottom:0}}>
        <defs><linearGradient id={compact?'chartFillSmall':'chartFillLarge'} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#5499ff" stopOpacity={.27}/>
          <stop offset="95%" stopColor="#5499ff" stopOpacity={.006}/>
        </linearGradient></defs>
        <CartesianGrid stroke="#243349" strokeDasharray="3 6" vertical={false}/>
        <XAxis dataKey="year" tickLine={false} axisLine={false} tick={{fill:'#6c86a6',fontSize:10}} tickMargin={12} tickFormatter={(v:number)=>String(v)}/>
        <YAxis tickLine={false} axisLine={false} tick={{fill:'#6580a0',fontSize:10}} allowDecimals={false} tickFormatter={(v:number)=>v>=1000?`${(v/1000).toFixed(v>=10000?0:1)}k`:String(v)}/>
        <Tooltip content={({active,payload,label})=>active&&payload?.length?<div className="rechart-tooltip"><span style={{color:'#789cce'}}>Yıl {label}</span><br/><strong>{count(Number(payload[0].value))} yayın</strong></div>:null}/>
        <Area type="monotone" dataKey="publication_count" stroke="#68adff" strokeWidth={2.8} fill={`url(#${compact?'chartFillSmall':'chartFillLarge'})`} activeDot={{r:5,fill:'#9ed1ff',stroke:'#172845',strokeWidth:2}} />
      </AreaChart>
    </ResponsiveContainer>
  </div>;
}

function Sidebar({view,navigate,open,onClose,online,catalogCount}:{view:View;navigate:(view:View)=>void;open:boolean;onClose:()=>void;online:boolean|null;catalogCount:number}) {
  return <>
    {open&&<div className="overlay" onClick={onClose}/>}
    <aside className={`sidebar ${open?'open':''}`}>
      <a className="brand" href="#overview" onClick={(e)=>{e.preventDefault();navigate('overview')}}>
        <div className="brand-symbol"><Radar size={23} strokeWidth={2.3}/></div>
        <div><div className="brand-title">RESEARCH RADAR</div><div className="brand-sub">Research intelligence</div></div>
      </a>
      <div className="nav-caption">Çalışma Alanı</div>
      <nav className="nav-items" aria-label="Ana menü">
        {navItems.map(({key,label,icon:Icon})=><button key={key} className={`nav-item ${view===key?'active':''}`} onClick={()=>navigate(key)}>
          <Icon size={17} strokeWidth={1.8}/><span>{label}</span>{key==='catalog'&&catalogCount>0?<span className="nav-count">{count(catalogCount)}</span>:null}
        </button>)}
      </nav>
      <div className="nav-caption" style={{marginTop:26}}>Platform</div>
      <div className="nav-items"><a className="nav-item" href="https://openalex.org" target="_blank" rel="noopener noreferrer"><Globe2 size={17}/><span>OpenAlex veri kaynağı</span><ExternalLink size={13} style={{marginLeft:'auto'}}/></a></div>
      <div className="sidebar-end"><div className="side-info">
        <div className="side-info-top"><span className={`dot ${online?'online':''}`}/>{online===true?'Veri servisi bağlı':online===false?'API bağlantısı kapalı':'API kontrol ediliyor'}</div>
        <p>Akademik yayın verileri · 2026 araştırma tahminleri.</p>
      </div></div>
    </aside>
  </>;
}

function StatCard({label,value,sub,icon:Icon}:{label:string;value:string;sub:string;icon:typeof BarChart3}) {
  return <div className="panel stat-card"><span className="stat-label">{label}</span><span className="stat-value">{value}</span><span className="stat-footer">{sub}</span><Icon className="stat-icon" size={18}/></div>;
}
function HeroOrbit() {return <div className="hero-art" aria-hidden="true"><div className="hero-orbit"/><div className="hero-ring"><Radar size={76} strokeWidth={1}/></div><i className="orbit-node n1"/><i className="orbit-node n2"/><i className="orbit-node n3"/></div>}

function Overview({topics,radar,navigate,onOpenTopic,online}:{topics:Topic[];radar:RadarRow[];navigate:(v:View)=>void;onOpenTopic:(row:Topic)=>void;online:boolean|null}) {
  const [featuredTrend,setFeaturedTrend]=useState<YearPoint[]>([]);
  const [trendLoading,setTrendLoading]=useState(false);
  const lead = radar[0];
  useEffect(()=>{
    if(!lead?.topic_id || online!==true) return;
    let live=true;setTrendLoading(true);
    getTrend(lead.topic_id).then(x=>{if(live)setFeaturedTrend(x.yearly_data||[])}).catch(()=>{if(live)setFeaturedTrend([])}).finally(()=>{if(live)setTrendLoading(false)});
    return ()=>{live=false};
  },[lead?.topic_id,online]);
  const distribution=useMemo(()=>{
    const counts=new Map<string,number>();
    radar.forEach(r=>counts.set(r.domain,(counts.get(r.domain)||0)+1));
    return [...counts.entries()].sort((a,b)=>b[1]-a[1]).map(([name,value])=>({name,value}));
  },[radar]);
  const highCount=radar.filter(r=>r.score>=.5).length;
  return <div className="page-enter">
    <div className="hero"><div className="hero-grid"/><div className="hero-text"><div className="eyebrow">Akademik araştırma istihbaratı · 2026</div>
      <h1>Bilimin yarınını <span>bugünden keşfet.</span></h1>
      <p>Akademik yayın eğilimlerini takip et, yeni araştırma alanlarını keşfet ve araştırma konularının gelecekteki yükseliş potansiyelini değerlendir.</p>
      <div className="hero-actions"><button className="primary-btn" onClick={()=>navigate('explore')}><Search size={16}/> Araştırmaya başla <ArrowRight size={15}/></button><button className="secondary-btn" onClick={()=>navigate('radar')}><Radar size={16}/> Trend Radar'ı aç</button></div>
    </div><HeroOrbit/></div>
    <div className="stat-grid">
      <StatCard label="Katalog konuları" value={topics.length?count(topics.length):'—'} sub="OpenAlex Topic" icon={LibraryBig}/>
      <StatCard label="2026 radar kayıtları" value={radar.length?count(radar.length):'—'} sub="Araştırma konusu adayları" icon={Radar}/>
      <StatCard label="0,50 üzeri model skoru" value={radar.length?count(highCount):'—'} sub="Kesin yükseliş anlamına gelmez" icon={TrendingUp}/>
      <StatCard label="Analiz kapsamı" value="2 tür" sub="Araştırma konuları ve kavramlar" icon={Network}/>
    </div>
    <div className="two-col">
      <div>
        <Section title="Yayın dinamiği" sub={lead?`Örnek Topic: ${lead.topic_name}`:'Yıllık akademik yayın eğilimleri'} action={lead?<button className="link-action" onClick={()=>onOpenTopic({topic_id:lead.topic_id,topic_name:lead.topic_name,domain:lead.domain})}>Konuyu incele <ArrowRight size={14}/></button>:undefined}/>
        <div className="panel"><div className="panel-header"><div><div className="panel-title"><Activity size={16} color="#72a6f8"/>2016–2025 yayın geçmişi</div><div className="panel-sub">Kaynak: OpenAlex · Seçili gerçek araştırma konusu</div></div><span className="legend-pill">Yıllık yayın sayısı</span></div>
          <div className="panel-body">{trendLoading?<Loading/>:featuredTrend.length?<PublicationChart years={featuredTrend} compact/>:<Empty icon={Activity} title="Canlı grafik bekleniyor" text="FastAPI bağlantısı sağlandığında seçili konunun yıllık yayın verisi gösterilecek."/>}</div>
        </div>
      </div>
      <div>
        <Section title="Radar'da öne çıkanlar" action={<button className="link-action" onClick={()=>navigate('radar')}>Tüm sıralama <ArrowRight size={14}/></button>}/>
        <div className="panel" style={{minHeight:365}}><div className="panel-header"><div><div className="panel-title"><Zap size={16} color="#76b8ff"/>2026 model sıralaması</div><div className="panel-sub">En yüksek skorlu araştırma konuları</div></div></div><div className="panel-body" style={{paddingTop:12}}>
          {radar.length? <div className="radar-mini">{radar.slice(0,5).map((row,i)=><button className="radar-mini-row" key={row.topic_id} onClick={()=>onOpenTopic({topic_id:row.topic_id,topic_name:row.topic_name,domain:row.domain})}><span className="rank-number">{String(i+1).padStart(2,'0')}</span><div style={{minWidth:0}}><div className="mini-title">{row.topic_name}</div><div className="mini-domain">{row.domain}</div></div><span className="score-number">{fixed(row.score,3)}</span></button>)}</div>:<Empty icon={Radar} title="Radar verisi yüklenemedi" text="Araştırma sıralaması şu anda kullanılamıyor."/>}
        </div></div>
      </div>
    </div>
    <div className="two-col balanced" style={{marginTop:18}}>
      <div className="panel"><div className="panel-header"><div><div className="panel-title"><Layers3 size={16} color="#81cafa"/>Bilim alanlarının dağılımı</div><div className="panel-sub">Radar listesindeki konu sayıları</div></div></div>
        {distribution.length?<div style={{display:'flex',alignItems:'center',gap:12,padding:'6px 20px 20px',flexWrap:'wrap'}}><div style={{width:175,height:175,flex:'0 0 175px'}}><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={distribution} dataKey="value" innerRadius={55} outerRadius={77} paddingAngle={3} stroke="none">{distribution.map((x,i)=><Cell key={x.name} fill={COLORS[i%COLORS.length]}/>)}</Pie><Tooltip content={({active,payload})=>active&&payload?.length?<div className="rechart-tooltip">{String(payload[0].name)} · {count(Number(payload[0].value))}</div>:null}/></PieChart></ResponsiveContainer></div><div style={{minWidth:155,flex:1}}>{distribution.slice(0,5).map((d,i)=><div className="domain-item" key={d.name}><span className="dot-legend" style={{background:COLORS[i%COLORS.length]}}/><span className="domain-name" title={d.name}>{d.name}</span><span className="domain-val">{count(d.value)}</span></div>)}</div></div>:<Empty title="Alan dağılımı bekleniyor" text="Gerçek Radar kayıtları yüklenince gösterilecek."/>}
      </div>
      <div className="panel"><div className="panel-header"><div><div className="panel-title"><ShieldCheck size={16} color="#82bcff"/>Veriye dayalı değerlendirme</div><div className="panel-sub">ResearchRadar'ın yorumlama ilkeleri</div></div></div><div className="panel-body" style={{display:'grid',gap:13}}>
        <div style={{display:'flex',gap:13,alignItems:'start'}}><CheckCircle2 size={17} color="#5cbbad"/><div><strong style={{fontSize:12}}>Geçmiş ve gelecek ayrıdır</strong><div className="panel-sub">Yayın büyümesi gözlemdir; 2026 skoru deneysel tahmindir.</div></div></div>
        <div style={{display:'flex',gap:13,alignItems:'start'}}><CheckCircle2 size={17} color="#5cbbad"/><div><strong style={{fontSize:12}}>Topic ve Keyword ayrı değerlendirilir</strong><div className="panel-sub">Araştırma konuları ve anahtar kavramlar farklı tahmin hedefleriyle değerlendirilir.</div></div></div>
        <div style={{display:'flex',gap:13,alignItems:'start'}}><CheckCircle2 size={17} color="#5cbbad"/><div><strong style={{fontSize:12}}>Skor, kesinlik veya olasılık değildir</strong><div className="panel-sub">Karar vermek için yayın ve atıf kanıtlarıyla birlikte incelenmelidir.</div></div></div>
        <button className="secondary-btn" style={{justifySelf:'start',marginTop:4}} onClick={()=>navigate('explore')}>Konu keşfine geç <ArrowRight size={14}/></button>
      </div></div>
    </div>
  </div>;
}

function TopicSearch({query,setQuery,onSubmit,busy}:{query:string;setQuery:(s:string)=>void;onSubmit:(s:string)=>void;busy:boolean}) {
  return <div className="panel search-card">
    <div className="panel-title" style={{marginBottom:14}}><Search color="#75a9ee" size={17}/>Bir araştırma konusu arayın</div>
    <form className="search-wrap" onSubmit={e=>{e.preventDefault();onSubmit(query)}}><Search size={19}/><input id="rr-search" aria-label="Araştırma konusu" value={query} onChange={e=>setQuery(e.target.value)} maxLength={150} placeholder="Örn. Prompt Engineering, Green Manufacturing, Economics..." autoComplete="off"/><button className="primary-btn" disabled={busy||query.trim().length<2} type="submit">{busy?<span className="loading-spinner"/>:<Sparkles size={15}/>}<span>{busy?'Araştırılıyor':'Konuyu analiz et'}</span></button></form>
    <div className="chip-row"><span className="chip-label">Hızlı keşif</span>{['Prompt Engineering','Anthropology','Economics','post-quantum security and green transition technologies'].map(q=><button key={q} className="chip" onClick={()=>{setQuery(q);onSubmit(q)}} disabled={busy}>{q.length>30? 'Karmaşık sorgu örneği':q}</button>)}</div>
  </div>;
}

function PredictionLine({p}:{p?:SavedPrediction}) {
  if(!p)return null;
  if(!p.available)return <div style={{fontSize:10.5,color:'#6f87a6',marginTop:5,lineHeight:1.45}}>{p.reason}</div>;
  const rising=p.label==='rising_candidate'||p.label==='strong_candidate';
  return <div style={{display:'flex',flexWrap:'wrap',alignItems:'center',gap:7,marginTop:6}}><Badge tone={rising?'blue':'muted'}>{p.model} · {p.label_text}</Badge><span style={{fontSize:10.5,color:'#8aa3c2'}}>2026 sırası {count(p.rank)}/{count(p.pool)} · skor {fixed(p.score,3)}</span></div>;
}

const VERDICT_STYLE:Record<KeywordVerdict['verdict'],{color:string;bg:string;border:string;icon:typeof TrendingUp}>={
  rising:{color:'#7fe0a8',bg:'linear-gradient(120deg,#123226,#10261f)',border:'#2f6b4f',icon:TrendingUp},
  weak:{color:'#f39a8c',bg:'linear-gradient(120deg,#33191b,#271518)',border:'#6f3a3a',icon:TrendingDown},
  mixed:{color:'#f2c486',bg:'linear-gradient(120deg,#33281b,#261f16)',border:'#755839',icon:Minus},
  unavailable:{color:'#99abc4',bg:'#141f31',border:'#33445e',icon:Minus},
};

function KeywordVerdictCard({verdict:base,loading}:{verdict?:KeywordVerdict;loading:boolean}) {
  const ids=(base?.live_keyword_ids||[]).join(',');
  const [live,setLive]=useState<KeywordVerdict|null>(null);
  const [liveBusy,setLiveBusy]=useState(false);
  useEffect(()=>{
    setLive(null);if(!ids){setLiveBusy(false);return;}
    let alive=true;setLiveBusy(true);
    getLiveKeywordVerdict(ids).then(v=>{if(alive)setLive(v)}).catch(()=>{}).finally(()=>{if(alive)setLiveBusy(false)});
    return()=>{alive=false};
  },[ids]);
  if(loading&&!base)return <div className="panel" style={{marginTop:16,padding:'18px 22px',color:'#8ca3c1',fontSize:12}}>Anahtar kelimelere göre 2026 sinyali hesaplanıyor...</div>;
  if(!base)return null;
  const verdict:KeywordVerdict=live?.available?live:base.available?base:(live||base);
  const pending=liveBusy&&!verdict.available;
  const st=pending?VERDICT_STYLE.unavailable:(VERDICT_STYLE[verdict.verdict]||VERDICT_STYLE.unavailable);
  const Icon=st.icon;
  const names=(verdict.keywords||[]).slice(0,4).map(k=>k.name).join(', ');
  return <div className="panel" style={{marginTop:16,padding:'20px 22px',background:st.bg,borderColor:st.border,display:'flex',alignItems:'center',gap:18}}>
    <span style={{width:46,height:46,borderRadius:13,display:'grid',placeItems:'center',background:'#0b1422',border:`1px solid ${st.border}`,flexShrink:0}}>{pending?<RefreshCw size={20} color={st.color} className="spin"/>:<Icon size={22} color={st.color}/>}</span>
    <div style={{minWidth:0}}>
      <div style={{fontSize:11,letterSpacing:'.08em',textTransform:'uppercase',color:'#8ca3c1',fontWeight:700}}>{verdict.header||'Anahtar kelimelere göre 2026'}</div>
      <div style={{fontFamily:'Space Grotesk',fontSize:24,fontWeight:700,letterSpacing:'-.03em',color:st.color,margin:'3px 0 4px'}}>{pending?'Hesaplanıyor…':verdict.available?`Bu başlık: ${verdict.text}`:verdict.text}</div>
      <div style={{fontSize:12,color:'#aac3df'}}>{pending?'İlgili anahtar kelimeler için mevcut V8 modeli canlı çalıştırılıyor (1-2 dk sürebilir).':<>{verdict.detail}{names?`: ${names}`:''}</>}</div>
      {liveBusy&&!pending?<div style={{fontSize:10.5,color:'#8aa3c2',marginTop:5}}>Anahtar kelimeler için canlı V8 hesaplanıyor; sonuç gelince bu kart güncellenecek.</div>:null}
      {pending?null:<div style={{fontSize:10,color:'#6f87a6',marginTop:5}}>{verdict.note||'Sıralama sinyali; olasılık değildir.'}</div>}
    </div>
  </div>;
}

function SuggestionsPanel({suggestions,loading,onPick}:{suggestions:Suggestions|null;loading:boolean;onPick:(opt:SuggestedTopic)=>void}) {
  if(loading)return <div className="panel" style={{marginTop:15}}><Loading text="İlgili OpenAlex Topic ve Keyword'leri aranıyor..."/></div>;
  if(!suggestions)return null;
  const groups = suggestions.components||[];
  return <div className="panel" style={{marginTop:16,padding:22}}><div className="panel-title"><Compass size={17} color="#81b5fc"/>İlgili konular ve anahtar kelimeler</div><p className="page-description" style={{marginTop:7,fontSize:12}}>Birini seçerek kendi yayın geçmişini ve 2026 tahminini aç.</p>
    {groups.length? <div style={{display:'grid',gridTemplateColumns:'repeat(auto-fit,minmax(240px,1fr))',gap:13,marginTop:17}}>{groups.map((group,i)=><div key={`${group.component}-${i}`} style={{border:'1px solid #2c415c',padding:16,borderRadius:12,background:'#0d1829'}}><div style={{fontSize:12,fontWeight:800,marginBottom:12}}>{group.component}</div>{group.options?.length?group.options.map(opt=><button key={`${opt.kind}_${opt.id}`} className="radar-mini-row" onClick={()=>onPick(opt)}><span className="rank-number"><BookOpen size={15}/></span><div style={{minWidth:0}}><div className="mini-title" style={{whiteSpace:'normal',lineHeight:1.5}}>{opt.name}</div><div className="mini-domain">{opt.kind==='topic'?'OpenAlex Topic':'OpenAlex Keyword'} · {opt.id}{opt.source==='works_aggregation'&&opt.matched_works!=null?` · ${count(opt.matched_works)} eşleşen yayın${opt.matched_share!=null?` (%${(opt.matched_share*100).toLocaleString('tr-TR',{maximumFractionDigits:1})})`:''}`:''}</div><PredictionLine p={opt.prediction}/></div><ChevronRight size={15} color="#8eb6e6"/></button>):<p className="page-description" style={{fontSize:11}}>Bu kavram için yeterince ilgili Topic veya Keyword bulunamadı.</p>}</div>)}</div> :<div className="info-box" style={{marginTop:15}}>Doğrudan sınıflandırma önerisi bulunamadı. Sorguyu kısaltmayı veya tek bir kavram aramayı dene.</div>}
  </div>;
}

function ModelPanel({result}:{result:ResearchResult}) {
  const [v6,setV6]=useState<PredictionV6|null>(null);
  const [v7,setV7]=useState<PredictionV7|null>(null);
  const [busy,setBusy]=useState(true);
  const [error,setError]=useState('');
  const [requiresV6,setRequiresV6]=useState(false);
  const kind = result.match_type || '';
  const topic = (kind==='local_topic'||kind==='openalex_topic')&&!!result.topic_id;
  const keyword = kind==='openalex_keyword'&&!!result.keyword_id;
  useEffect(()=>{
    if(!topic&&!keyword) {setBusy(false);return;}
    let live=true; setBusy(true);setV6(null);setV7(null);setError('');setRequiresV6(false);
    const work=topic?getV6(String(result.topic_id)):getV7(String(result.keyword_id));
    work.then(data=>{if(live){if(topic)setV6(data as PredictionV6);else setV7(data as PredictionV7)}})
      .catch(err=>{if(!live)return;if(topic && err instanceof ApiError && (err.status===404||err.status===409))setRequiresV6(true);else setError(err instanceof Error?err.message:'Model yanıtı alınamadı.')})
      .finally(()=>{if(live)setBusy(false)});
    return ()=>{live=false};
  },[result.topic_id,result.keyword_id,kind,topic,keyword]);
  const score = topic?v6?.score:v7?.model_score;
  const parsedScore=score==null?null:Number(score);
  const threshold=topic ? .5 : v7?.threshold;
  const history=describeHistory(result.yearly_data||[]);
  const assessment=interpret(parsedScore,threshold,topic?'topic':'keyword',history);
  async function onNewTopic(){if(!result.topic_id)return;setBusy(true);setError('');try{const data=await predictNewV6(result.topic_id);if(data.status==='experimental_prediction') {setV6(data);setRequiresV6(false)}else setError('Bu konu için yeterli geçmiş veri bulunamadı.')}catch(e){setError(e instanceof Error?e.message:'Tahmin hesaplanamadı.')}finally{setBusy(false)}}
  if(!topic&&!keyword)return <div className="panel" style={{marginTop:16}}><div className="panel-header"><div className="panel-title"><FlaskConical size={17} color="#6b9ddc"/>Araştırma tahmini</div></div><div className="panel-body"><Notice tone="amber" text="Bu sonuç bir arama ifadesidir; tek bir OpenAlex Topic/Keyword kimliğine ait değildir, bu yüzden ifadenin kendisi için tek bir tahmin üretilmez. Aşağıdaki önerilerde ilgili Topic'lerin (V6) ve Keyword'lerin (V8) kayıtlı 2026 tahminleri ve yükselen aday etiketleri gösterilir."/></div></div>;
  return <div className="panel model-panel" style={{marginTop:16}}>
    <div className="model-top"><div><div className="eyebrow">2026 · Araştırma tahmini</div><div style={{fontSize:16,fontWeight:800,marginTop:9}}>Araştırma konusunun görünümü</div></div></div>
    {busy?<Loading text="Model skorları hesaplanıyor veya getiriliyor..."/>:error?<div style={{marginTop:18}}><Notice tone="error" text={error}/></div>:requiresV6?<div style={{marginTop:18}}><Notice text="Bu konu için önceden kaydedilmiş tahmin bulunmadı. Model, OpenAlex geçmiş verileriyle anlık analiz deneyebilir."/><button className="primary-btn" style={{marginTop:13}} onClick={onNewTopic}><Zap size={15}/>Bu konu için tahmin oluştur</button></div>:parsedScore==null||!Number.isFinite(parsedScore)||parsedScore<0||parsedScore>1||(!topic&&v7?.prediction_available===false)?<div style={{marginTop:18}}><Notice tone="amber" text={v7?.prediction_available===false?(v7.reason||'Model girdileri yeterli değil.'):'Bu araştırma konusu için uygun model tahmini bulunamadı.'}/></div>:<>
      <div className={`interpretation-card ${assessment.tone}`} aria-label="Modelin nihai değerlendirmesi">
        <div className="interpretation-kicker">2026 · MODELİN DEĞERLENDİRMESİ</div>
        <h3>{assessment.title}</h3>
        <p>{assessment.note}</p>
        <div className="interpretation-history"><div><small>GERÇEKLEŞEN YAYIN EĞİLİMİ · 2023–2025</small><strong>{history.title}</strong><p>{history.detail}</p>{history.small?<p className="interpretation-caution">Düşük yayın hacminde yüzdesel değişimler daha oynak olabilir.</p>:null}</div><div><small>2026 TAHMİNİNİN HEDEFİ</small><strong>{keyword?'Anlamlı yeni yayın zirvesi':'Güçlü göreli yayın büyümesi'}</strong><p>{keyword&&v7?.required_next_count!=null?`Son üç yılın zirvesi ${count(v7.prior_peak)} yayın; hedefe ulaşmak için en az ${count(v7.required_next_count)} yayın gerekir.`:topic?'Diğer araştırma konularına göre güçlü yayın büyümesi.':'Hedef yayın sayısı bu sorguda mevcut değil.'}</p><p className="interpretation-caution">{assessment.decision} · Kesin gelecek sonucu değil.</p></div></div>
      </div>
      <div className="model-score-caption">Model skoru</div>
      <div className="model-score">{fixed(parsedScore,4)} <span style={{fontSize:12,fontWeight:500,letterSpacing:0,color:'#7d99bb'}}> / 1,0000</span></div>
      <div className="score-bar"><div className="score-bar-fill" style={{width:`${Math.max(0,Math.min(100,parsedScore*100))}%`}}/>{threshold!=null&&Number.isFinite(threshold)?<div className="score-mid" style={{left:`${threshold*100}%`}}/>:null}</div>
      <div className="score-legend"><span>Düşük skor</span><span>Karar eşiği {fixed(threshold,2)}</span><span>Yüksek skor</span></div>
      <p className="panel-sub" style={{marginTop:14}}>Skor bir olasılık veya kesin tahmin değildir. Akademik ilgi burada yalnızca yayın hacmi üzerinden yorumlanır.</p>
      {keyword&&v7?.inference_source==='on_demand_keyword'?<p className="panel-sub" style={{marginTop:11}}>Bu kavram için tahmin arama sırasında hesaplandı. Gerçek katalog dışı sorgular için bağımsız ileriye dönük doğrulama henüz yoktur.</p>:null}
      {keyword&&v7?.citation_sample?<div style={{marginTop:16}}><div className="panel-title" style={{fontSize:12,marginBottom:12}}>{v7?.uses_citations===false?'Atıf örneklemi (gözlemsel; bu modelde kullanılmadı)':'Modelin gördüğü atıf örneklemi'}</div><div className="evidence-grid"><div className="evidence"><small>Örnek makale</small><strong>{count(v7.citation_sample.works)}</strong></div><div className="evidence"><small>2025 ort. atıf</small><strong>{fixed(v7.citation_sample.velocity_2025_mean,2)}</strong></div><div className="evidence"><small>Erken atıf ort.</small><strong>{fixed(v7.citation_sample.early_citation_mean,2)}</strong></div></div><p className="panel-sub" style={{marginTop:10}}>2024'te yayımlanan örnek makalelerin 2025 sonuna kadar oluşmuş atıflarından hesaplanır; tüm yayınların toplamı değildir.</p></div>:null}
      {threshold!=null&&Number.isFinite(threshold)&&threshold>0&&threshold<=1?<ShapPanel explanation={topic?v6?.explanation:v7?.explanation} score={parsedScore} threshold={threshold} />:null}
      <details className="accordion" style={{marginTop:15}}><summary>Teknik ayrıntılar ve doğrulama sonuçları <ChevronDown size={15}/></summary><div className="accordion-content">{topic?<>Araştırma konularını önceliklendirmek için geliştirilmiş iki uzmanlı deneysel model. Önceden incelenen 2024 döneminde Recall yaklaşık %35 ve Precision@50 yaklaşık %74 olmuştur. Bu değerler yeni sorguların başarısını garanti etmez.</>:<>Kavram tahmin modeli: {v7?.validation?.method || '—'}. 2024 geriye dönük katalog testi: AP {fixed(v7?.validation?.seen?.ap,3)}, Precision@20 {fixed(v7?.validation?.seen?.p20,3)}. Eğitim ve model seçimi dışında tutulan keyword grubu: AP {fixed(v7?.validation?.heldout?.ap,3)}, Precision@20 {fixed(v7?.validation?.heldout?.p20,3)} (n={count(v7?.validation?.heldout?.n)}). Bu yeni hedef için retrospektif testtir; bağımsız gelecek başarısı veya kalibre edilmiş olasılık değildir.</>}<br/>OpenAlex verileri sonradan revize edilebilir. 2026 gerçek yükseliş sonucu henüz doğrulanmamıştır. <p>Yorumlama yöntemi: son üç yılda ardışık artış veya düşüş ve en az %5 toplam değişim, yönlü yayın eğilimi olarak gösterilir. Her iki yıllık değişim ve toplam değişim %5’in altındaysa yatay görünüm kabul edilir. Karar eşiğinin 0,05 yakınındaki skorlar belirsiz olarak sunulur. Bu sunum kuralları eğitim hedefini veya model kararını değiştirmez.</p>{keyword&&v7?.required_next_count!=null?<p>Hedef: son üç yılın yayın zirvesini en az %10 ve en az 5 yayın aşmak. Hedef sayısı bir yayın adedi tahmini değildir.</p>:null}{keyword&&v7?.automatic_gate_passed===false&&v7?.manual_activation?.note?<p>{v7.manual_activation.note}</p>:null}</div></details>
    </>}
  </div>;
}

function AnalysisPanel({result,suggestions,loadingSuggestions,onPickSuggestion}:{result:ResearchResult;suggestions:Suggestions|null;loadingSuggestions:boolean;onPickSuggestion:(s:SuggestedTopic)=>void}) {
  const mode=result.match_type||'';
  const title=result.topic_name||result.query||'Araştırma sonucu';
  const isTitle=mode==='title_search';
  const total=result.total_publications ?? normalizeTrend(result.yearly_data||[]).reduce((a,b)=>a+b.publication_count,0);
  const termSearch=isTitle&&result.title_search_scope==='title_abstract_all_terms';
  const typeLabel= mode==='local_topic'||mode==='openalex_topic'?'OpenAlex Topic':mode==='openalex_keyword'?'OpenAlex Keyword':termSearch?'Başlık/özet terim araması':'Başlık araması';
  const hasPublications=Number(total)>0;
  const sourceId=result.topic_id||result.keyword_id||'Birebir sınıflandırma bulunamadı';
  const rows=normalizeTrend(result.yearly_data||[]);
  function exportCsv(){const out=['Yıl,Yayın Sayısı',...rows.map(x=>`${x.year},${x.publication_count}`)].join('\r\n');const blob=new Blob(['\ufeff',out],{type:'text/csv;charset=utf-8;'});const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='researchradar-yayin-gecmisi.csv';link.click();URL.revokeObjectURL(link.href)}
  return <div className="page-enter">
    <div className="result-top panel"><div><div className="eyebrow">Araştırma Analizi</div><h2>{title}</h2><div className="result-name">{String(sourceId)}</div></div><Badge tone={isTitle?'amber':'blue'}>{typeLabel}</Badge></div>
    {isTitle?<KeywordVerdictCard verdict={suggestions?.keyword_verdict} loading={loadingSuggestions}/>:null}
    <div className="result-grid"><div className="panel result-stat"><small>Toplam eşleşen yayın</small><strong>{count(total)}</strong><span>{yearsRange}</span></div><div className="panel result-stat"><small>Yayın bulunan dönem</small><strong>{count(result.active_years)}/10</strong><span>İncelenen 10 yıl</span></div><div className="panel result-stat"><small>2024 → 2025 büyümesi</small><strong>{growth(result.latest_growth_pct)}</strong><span>Gerçekleşmiş yayın eğilimi</span></div></div>
    <Section title="Yıllara göre yayın dinamiği" sub="Geçmiş trend — geleceğe yönelik bir tahmin değildir" action={rows.length?<button className="link-action" onClick={exportCsv}><Download size={14}/>CSV indir</button>:undefined}/>
    <div className="panel"><div className="panel-header"><div><div className="panel-title"><BarChart3 size={16} color="#7dacf6"/>Yayın geçmişi</div><div className="panel-sub">{yearsRange} · OpenAlex</div></div><span className="legend-pill">Yıllık makale</span></div><div className="panel-body"><PublicationChart years={rows}/></div></div>
    {isTitle?null:<><Section title="Yapay zekâ değerlendirmesi" sub="Geçmiş yayın eğilimi ve geleceğe yönelik tahmin birlikte yorumlanır."/>
    <ModelPanel key={`${mode}_${result.topic_id||result.keyword_id||title}`} result={result}/></>}
    {(isTitle||!hasPublications)&&<SuggestionsPanel suggestions={suggestions} loading={loadingSuggestions} onPick={onPickSuggestion}/>}
  </div>;
}

function Explore({query,setQuery,onSubmit,busy,result,suggestions,suggestLoading,onPickSuggestion,error}:{query:string;setQuery:(q:string)=>void;onSubmit:(q:string)=>void;busy:boolean;result:ResearchResult|null;suggestions:Suggestions|null;suggestLoading:boolean;onPickSuggestion:(s:SuggestedTopic)=>void;error:string}) {
  return <div className="page-enter"><HeaderText label="Keşfet / Akıllı Arama" title="Merak ettiğin konuyu araştır." desc="Bir araştırma başlığı, akademik kavram veya birden fazla terim yaz. ResearchRadar en uygun OpenAlex eşleşmesini bulur; gerekirse ilgili konular önerir."/>
    <TopicSearch query={query} setQuery={setQuery} onSubmit={onSubmit} busy={busy}/>
    {error&&<div style={{marginTop:16}}><Notice tone="error" text={error}/></div>}
    {busy&&<div className="panel" style={{marginTop:16}}><Loading text="OpenAlex konu sınıflandırması ve yayın geçmişi inceleniyor..."/></div>}
    {!busy&&result?<AnalysisPanel result={result} suggestions={suggestions} loadingSuggestions={suggestLoading} onPickSuggestion={onPickSuggestion}/>:null}
    {!busy&&!result&&!error?<div style={{marginTop:28,display:'grid',gridTemplateColumns:'repeat(auto-fit,minmax(230px,1fr))',gap:13}}>
      {[{icon:BookOpenText,title:'Gerçek yayın geçmişi',text:'2016–2025 yıllık makale sayıları ve gözlemlenen büyüme.'},{icon:FlaskConical,title:'Araştırma tahmini',text:'Araştırma konularının ve kavramların geleceğe yönelik değerlendirmesi.'},{icon:Compass,title:'Akıllı eşleştirme',text:'Karmaşık ifadelerde yakın akademik başlık seçenekleri.'}].map(({icon:Icon,title,text})=><div key={title} className="panel" style={{padding:21}}><Icon size={20} color="#82b9ff"/><h3 style={{fontSize:13,margin:'16px 0 7px'}}>{title}</h3><p className="page-description" style={{fontSize:11}}>{text}</p></div>)}
    </div>:null}
  </div>;
}

function Catalog({topics,onOpenTopic,loading}:{topics:Topic[];onOpenTopic:(t:Topic)=>void;loading:boolean}) {
  const [needle,setNeedle]=useState('');const [domain,setDomain]=useState('Tüm alanlar');const [page,setPage]=useState(0);
  const domains=useMemo(()=>['Tüm alanlar',...new Set(topics.map(t=>t.domain||'Belirtilmedi'))].sort((a,b)=>a==='Tüm alanlar'?-1:b==='Tüm alanlar'?1:a.localeCompare(b,'tr')),[topics]);
  const filtered=useMemo(()=>topics.filter(t=>(!needle.trim()||t.topic_name.toLocaleLowerCase('tr').includes(needle.toLocaleLowerCase('tr'))) && (domain==='Tüm alanlar'||(t.domain||'Belirtilmedi')===domain)).sort((a,b)=>a.topic_name.localeCompare(b.topic_name,'tr')),[topics,needle,domain]);
  const perPage=12;const totalPages=Math.max(1,Math.ceil(filtered.length/perPage));const shown=filtered.slice(Math.min(page,totalPages-1)*perPage,(Math.min(page,totalPages-1)+1)*perPage);
  return <div className="page-enter"><HeaderText label="Araştırma Evreni" title="Konu Kataloğu" desc="OpenAlex'in 1.500 Topic kaydını keşfet. Bir konuyu seçerek yıllık yayın geçmişini ve geleceğe yönelik değerlendirmesini incele."/>
    <div className="filter-row"><div style={{display:'flex',alignItems:'center',gap:9,color:'#81a7d9'}}><Filter size={16}/><span style={{fontSize:12,fontWeight:750}}>Filtreler</span></div><input value={needle} onChange={e=>{setNeedle(e.target.value);setPage(0)}} className="filter-input" placeholder="Katalogda konu ara..." aria-label="Katalogda konu ara"/><select className="filter-select" aria-label="Bilim alanı" value={domain} onChange={e=>{setDomain(e.target.value);setPage(0)}}>{domains.map(d=><option key={d}>{d}</option>)}</select></div>
    <div className="section-title" style={{marginTop:9}}><h2>{count(filtered.length)} araştırma konusu</h2><p>Kayıtlı OpenAlex Topic</p></div>
    {loading?<div className="panel"><Loading/></div>:shown.length?<div className="topic-grid">{shown.map((t,i)=><button key={t.topic_id} className="panel topic-card" onClick={()=>onOpenTopic(t)}><div style={{display:'flex',justifyContent:'space-between',alignItems:'center'}}><span className="badge" style={{padding:'5px 9px'}}><BookOpen size={12}/>TOPIC</span><span style={{fontSize:10,color:'#536e95'}}>#{String((Math.min(page,totalPages-1)*perPage)+i+1).padStart(3,'0')}</span></div><h3>{t.topic_name}</h3><div className="topic-sub">{t.domain||'Bilim alanı belirtilmedi'}</div><div className="topic-bottom"><span>{t.topic_id}</span><span style={{display:'flex',alignItems:'center',gap:5}}>Analiz et <ArrowUpRight size={13}/></span></div></button>)}</div>:<div className="panel"><Empty icon={Search} title="Eşleşen Topic bulunamadı" text="Aramayı veya bilim alanı filtresini değiştir."/></div>}
    {filtered.length>perPage?<div className="pagination"><button onClick={()=>setPage(Math.max(0,page-1))} disabled={page===0}><ChevronLeft size={16}/></button><span>Sayfa {Math.min(page,totalPages-1)+1} / {totalPages}</span><button onClick={()=>setPage(Math.min(totalPages-1,page+1))} disabled={page>=totalPages-1}><ChevronRight size={16}/></button></div>:null}
  </div>;
}

function RadarPage({rows,v7rows,onOpenTopic,onOpenKeyword}:{rows:RadarRow[];v7rows:V7RadarRow[];onOpenTopic:(r:Topic)=>void;onOpenKeyword:(name:string,id:string)=>void}) {
  const [source,setSource]=useState<'v6'|'v7'>('v6');const [needle,setNeedle]=useState('');const [domain,setDomain]=useState('Tüm alanlar');const [limit,setLimit]=useState(20);
  const domains=useMemo(()=>['Tüm alanlar',...Array.from(new Set(rows.map(r=>r.domain))).sort((a,b)=>a.localeCompare(b,'tr'))],[rows]);
  const matches=source==='v6'?rows.filter(r=>r.topic_name.toLocaleLowerCase('tr').includes(needle.toLocaleLowerCase('tr'))&&(domain==='Tüm alanlar'||r.domain===domain)):v7rows.filter(r=>r.keyword_name.toLocaleLowerCase('tr').includes(needle.toLocaleLowerCase('tr')));
  const pageRows=matches.slice(0,limit);
  const topScore=source==='v6'?rows[0]?.score:v7rows[0]?.model_score;
  function exportCsv(){const header=source==='v6'?'Sira,Topic ID,Konu,Alan,Model Skoru':'Sira,Keyword ID,Konu,Model Skoru';const data=pageRows.map((row,i)=>source==='v6'? `${i+1},"${(row as RadarRow).topic_id}","${(row as RadarRow).topic_name.replace(/"/g,'""')}","${(row as RadarRow).domain.replace(/"/g,'""')}",${(row as RadarRow).score}` : `${i+1},"${(row as V7RadarRow).keyword_id}","${(row as V7RadarRow).keyword_name.replace(/"/g,'""')}",${(row as V7RadarRow).model_score}`);const blob=new Blob(['\ufeff'+[header,...data].join('\r\n')],{type:'text/csv;charset=utf-8;'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=`researchradar-2026-${source==='v7'?'kavramlar':'konular'}-radar.csv`;a.click();URL.revokeObjectURL(a.href)}
  return <div className="page-enter"><HeaderText label="Research Intelligence / 2026" title="Trend Radar" desc="Yükseliş potansiyelini deneysel model skoruna göre sırala. Bunlar 2026'da gerçekleşmiş sonuçlar veya kalibre edilmiş olasılıklar değildir."/>
    <div className="stat-grid three"><StatCard label="Sıralanan aday" value={count(source==='v6'?rows.length:v7rows.length)} sub={source==='v6'?'OpenAlex Topic':'OpenAlex Keyword'} icon={Layers3}/><StatCard label="En yüksek model skoru" value={fixed(topScore,4)} sub="Olasılık değil · model çıktısı" icon={TrendingUp}/><StatCard label="Tahmin yılı" value="2026" sub="2025 verisine dayalı" icon={Radar}/></div>
    <div className="panel" style={{marginTop:21,padding:20}}>
      <div style={{display:'flex',gap:8,flexWrap:'wrap',marginBottom:17}}><button className={`secondary-btn ${source==='v6'?'selected-segment':''}`} style={source==='v6'?{borderColor:'#638ff4',background:'#223f66'}:{}} onClick={()=>{setSource('v6');setLimit(20)}}><BookOpen size={14}/>Araştırma konuları</button><button className="secondary-btn" style={source==='v7'?{borderColor:'#638ff4',background:'#223f66'}:{}} onClick={()=>{setSource('v7');setLimit(20)}}><Sparkles size={14}/>Anahtar kavramlar</button></div>
      
      <div className="filter-row" style={{margin:'0 0 16px'}}><input className="filter-input" placeholder="Radar sıralamasında ara..." aria-label="Radar içinde ara" value={needle} onChange={e=>setNeedle(e.target.value)}/>{source==='v6'?<select className="filter-select" aria-label="Bilim alanı" value={domain} onChange={e=>setDomain(e.target.value)}>{domains.map(d=><option key={d}>{d}</option>)}</select>:null}<button className="secondary-btn" onClick={exportCsv} disabled={!pageRows.length}><Download size={15}/>CSV indir</button></div>
      <Notice text={source==='v6'?'Sıralama güçlü göreli yayın büyümesi hedefine dayanır. Diğer listeyle skorlar doğrudan karşılaştırılmaz.':'Sıralama anlamlı yeni yayın zirvesi hedefine dayanır. Diğer listeyle skorlar doğrudan karşılaştırılmaz.'}/>
      <div className="table-wrap" style={{marginTop:16}}><table className="data-table"><thead><tr><th>Sıra</th><th>Araştırma konusu</th>{source==='v6'?<th>Bilim alanı</th>:null}<th>Model skoru</th><th>Sinyal</th><th/></tr></thead><tbody>
        {pageRows.map((row,i)=>{const isV6=source==='v6';const r=isV6?row as RadarRow:null;const k=!isV6?row as V7RadarRow:null;const title=r?.topic_name||k?.keyword_name||'';const score=r?.score??k?.model_score??0;return <tr key={r?.topic_id||k?.keyword_id} onClick={()=>r?onOpenTopic({topic_id:r.topic_id,topic_name:r.topic_name,domain:r.domain}):k&&onOpenKeyword(k.keyword_name,k.keyword_id)}><td style={{color:'#728cb0'}}>{String(i+1).padStart(2,'0')}</td><td><strong style={{fontWeight:750}}>{title}</strong><div className="table-sub">{r?.topic_id||k?.keyword_id}</div></td>{isV6?<td style={{color:'#8b9fba'}}>{r?.domain}</td>:null}<td style={{color:'#9ac7ff',fontWeight:800,fontFamily:'Space Grotesk'}}>{fixed(score,4)}</td><td><Badge tone={rankingSignal(score,isV6 ? .5 : k?.threshold).tone}>{rankingSignal(score,isV6 ? .5 : k?.threshold).label}</Badge></td><td><ArrowUpRight size={15} color="#829ec2"/></td></tr>})}
      </tbody></table>{!pageRows.length?<Empty title="Bu filtrede kayıt yok" text="Alan filtresini veya arama terimini değiştir."/>:null}</div>
      {matches.length>limit?<div className="pagination"><button onClick={()=>setLimit(n=>Math.min(n+20,matches.length))}>20 kayıt daha göster <ChevronDown size={14} style={{display:'inline'}}/></button><span>{limit}/{matches.length}</span></div>:null}
    </div>
  </div>;
}

const RISING_COPY:Record<RisingScope,{label:string;title:string;desc:string}>={
  'computer-science':{label:'Computer Science · 2026',title:'Computer Science: 2026 yükseliş tahmini',desc:"Modellerimizin 2025 verisinden yaptığı 2026 tahminine göre Computer Science'ta yükselmesi beklenen ilk 10 araştırma konusu ve ilk 10 anahtar kavram. Skor sıralama içindir; olasılık veya kesin sonuç değildir."},
  global:{label:'Tüm bilim alanları · 2026',title:'Dünyada 2026 yükseliş tahmini',desc:'Modellerimizin 2025 verisinden yaptığı 2026 tahminine göre tüm bilim alanlarında yükselmesi beklenen ilk 10 araştırma konusu ve ilk 10 anahtar kavram. Skor sıralama içindir; olasılık veya kesin sonuç değildir.'},
};
function RisingKeywordsPanel({scope,onOpenKeyword}:{scope:RisingScope;onOpenKeyword:(name:string,id:string)=>void}) {
  const [data,setData]=useState<RisingKeywords|null>(null);
  const [loading,setLoading]=useState(true);
  const [error,setError]=useState('');
  const load=useCallback(()=>{
    let live=true;setLoading(true);setError('');
    getRisingKeywords(scope,10).then(d=>{if(live)setData(d)}).catch(e=>{if(live){setData(null);setError(e instanceof Error?e.message:'Kavram tahminleri alınamadı.')}}).finally(()=>{if(live)setLoading(false)});
    return ()=>{live=false};
  },[scope]);
  useEffect(()=>load(),[load]);
  const items=data?.items||[];
  return <>
    <Section title="Anahtar kavramlara göre 2026 tahmini" sub={`V8 Keyword modeli · ${data?count(data.candidate_pool):'—'} kavram arasından ilk 10`}/>
    <div className="panel" style={{padding:20}}>
      <Notice text={scope==='global'?"V8 kataloğundaki 335 OpenAlex Keyword sıralanır. Hedef: 2026 yayın sayısının son üç yılın zirvesini en az %10 ve en az 5 yayın aşması.":"OpenAlex Keyword'lerinin resmi bilim alanı bilgisi yoktur. Bu yüzden V8 kataloğundaki 335 kavram içinden bilgisayar bilimine açıkça ait olanlar adlarına göre elle seçildi. Hedef: 2026 yayın sayısının son üç yılın zirvesini en az %10 ve en az 5 yayın aşması."}/>
      {loading?<Loading text="Kavram tahminleri getiriliyor..."/>:error?<div style={{marginTop:16}}><Notice tone="error" text={error}/><button className="secondary-btn" style={{marginTop:12}} onClick={load}><RefreshCw size={14}/>Tekrar dene</button></div>:
      <div className="table-wrap" style={{marginTop:16}}><table className="data-table"><thead><tr><th>Sıra</th><th>Anahtar kavram</th><th>Sıralama skoru</th><th>2024 → 2025 yayın</th><th>2026 için gereken</th><th>2026 tahmini</th><th/></tr></thead><tbody>
        {items.map(row=>{const sig=rankingSignal(row.model_score,data?.threshold);return <tr key={row.keyword_id} onClick={()=>onOpenKeyword(row.keyword_name,row.keyword_id)}><td style={{color:'#728cb0'}}>{String(row.rank).padStart(2,'0')}</td><td><strong style={{fontWeight:750}}>{row.keyword_name}</strong><div className="table-sub">{row.keyword_id}</div></td><td style={{color:'#9ac7ff',fontWeight:800,fontFamily:'Space Grotesk'}}>{fixed(row.model_score,4)}</td><td style={{color:'#8b9fba'}}>{growth(row.observed_trend?.growth_2025_pct)}<div className="table-sub">{count(row.observed_trend?.publication_count_2024)} → {count(row.observed_trend?.publication_count_2025)}</div></td><td style={{color:'#8b9fba'}}>≥ {count(row.required_next_count)}<div className="table-sub">yayın</div></td><td><Badge tone={sig.tone}>{sig.label}</Badge></td><td><ArrowUpRight size={15} color="#829ec2"/></td></tr>})}
      </tbody></table>{!items.length?<Empty title="Kavram bulunamadı" text="Bu kapsamda V8 tahmini bulunan kavram yok."/>:null}</div>}
      <p className="panel-sub" style={{marginTop:14}}>Karar eşiği {fixed(data?.threshold,2)}. Kavram skorları yukarıdaki konu skorlarıyla doğrudan karşılaştırılmaz; iki model farklı hedefleri tahmin eder. Satıra tıklayarak kavramın yayın geçmişini ve SHAP açıklamasını açabilirsin.</p>
    </div>
  </>;
}
function RisingTopicsPage({scope,onOpenTopic,onOpenKeyword}:{scope:RisingScope;onOpenTopic:(t:Topic)=>void;onOpenKeyword:(name:string,id:string)=>void}) {
  const [data,setData]=useState<RisingTopics|null>(null);
  const [loading,setLoading]=useState(true);
  const [error,setError]=useState('');
  const load=useCallback(()=>{
    let live=true;setLoading(true);setError('');
    getRisingTopics(scope,10).then(d=>{if(live)setData(d)}).catch(e=>{if(live){setData(null);setError(e instanceof Error?e.message:'Sıralama alınamadı.')}}).finally(()=>{if(live)setLoading(false)});
    return ()=>{live=false};
  },[scope]);
  useEffect(()=>load(),[load]);
  const copy=RISING_COPY[scope];
  const items=data?.items||[];
  return <div className="page-enter"><HeaderText label={copy.label} title={copy.title} desc={copy.desc}/>
    <div className="stat-grid three"><StatCard label="Değerlendirilen konu" value={data?count(data.candidate_pool):'—'} sub={scope==='global'?'Tüm alanlar · OpenAlex Topic':'Computer Science · OpenAlex Topic'} icon={Layers3}/><StatCard label="Tahmin listesi" value="10 + 10" sub="Araştırma konusu + anahtar kavram" icon={TrendingUp}/><StatCard label="Tahmin yılı" value={data?String(data.target_year):'2026'} sub={`${data?.feature_year??2025} verisine dayalı`} icon={Radar}/></div>
    <Section title="Araştırma konularına göre 2026 tahmini" sub={`V6 Topic modeli · ${data?count(data.candidate_pool):'—'} konu arasından ilk 10`}/>
    <div className="panel" style={{padding:20}}>
      <Notice text={`${scope==='global'?'Alan filtresi uygulanmaz; V6 tahmini bulunan tüm konular sıralanır.':"OpenAlex 'field' değeri 'Computer Science' olan konular (OpenAlex field 17, domain: Physical Sciences)."} Sıralama ResearchRadar'ın 1.500 konuluk OpenAlex Topic örneklemi içindedir (her domain için 375 konu); OpenAlex'teki tüm konular değildir.`}/>
      {loading?<Loading text="Sıralama veritabanından getiriliyor..."/>:error?<div style={{marginTop:16}}><Notice tone="error" text={error}/><button className="secondary-btn" style={{marginTop:12}} onClick={load}><RefreshCw size={14}/>Tekrar dene</button></div>:
      <div className="table-wrap" style={{marginTop:16}}><table className="data-table"><thead><tr><th>Sıra</th><th>Araştırma konusu</th><th>{scope==='global'?'Bilim alanı':'Alt alan'}</th><th>Sıralama skoru</th><th>2024 → 2025 yayın</th><th>2026 tahmini</th><th/></tr></thead><tbody>
        {items.map(row=>{const sig=rankingSignal(row.score,.5);return <tr key={row.topic_id} onClick={()=>onOpenTopic({topic_id:row.topic_id,topic_name:row.topic_name,domain:row.domain||undefined})}><td style={{color:'#728cb0'}}>{String(row.rank).padStart(2,'0')}</td><td><strong style={{fontWeight:750}}>{row.topic_name}</strong><div className="table-sub">{row.topic_id}</div></td><td style={{color:'#8b9fba'}}>{scope==='global'?row.field:row.subfield||row.field}</td><td style={{color:'#9ac7ff',fontWeight:800,fontFamily:'Space Grotesk'}}>{fixed(row.score,4)}</td><td style={{color:'#8b9fba'}}>{growth(row.growth_2025_pct)}<div className="table-sub">{count(row.publication_count_2024)} → {count(row.publication_count_2025)}</div></td><td><Badge tone={sig.tone}>{sig.label}</Badge></td><td><ArrowUpRight size={15} color="#829ec2"/></td></tr>})}
      </tbody></table>{!items.length?<Empty title="Sıralama bulunamadı" text="Bu kapsamda V6 tahmini bulunan konu yok."/>:null}</div>}
      <p className="panel-sub" style={{marginTop:14}}>Hedef: gelecek yıl yayın büyümesinin pozitif ve alan medyanının en az 5 yüzde puan üzerinde olması (V6 Topic). Anahtar kavram (V8 Keyword) skorlarıyla karşılaştırılmaz. Satıra tıklayarak konunun yayın geçmişini ve SHAP açıklamasını açabilirsin.</p>
    </div>
    <RisingKeywordsPanel scope={scope} onOpenKeyword={onOpenKeyword}/>
  </div>;
}

export default function App() {
  const [view,setView]=useState<View>(initialView);
  const [sidebarOpen,setSidebarOpen]=useState(false);
  const [online,setOnline]=useState<boolean|null>(null);
  const [topics,setTopics]=useState<Topic[]>([]);
  const [radar,setRadar]=useState<RadarRow[]>([]);
  const [v7Radar,setV7Radar]=useState<V7RadarRow[]>([]);
  const [catalogLoading,setCatalogLoading]=useState(true);
  const [query,setQuery]=useState('');
  const [busy,setBusy]=useState(false);
  const [result,setResult]=useState<ResearchResult|null>(null);
  const [suggestions,setSuggestions]=useState<Suggestions|null>(null);
  const [suggestLoading,setSuggestLoading]=useState(false);
  const [error,setError]=useState('');
  const [toast,setToast]=useState('');
  const searchToken=useRef(0);
  const titleMap:Record<View,string>={overview:'Genel Bakış',explore:'Konu Keşfi',catalog:'Konu Kataloğu',radar:'2026 Trend Radar','rising-cs':'CS · 2026 Yükselenler','rising-global':'Dünya · 2026 Yükselenler'};
  const navigate=useCallback((v:View)=>{setView(v);window.location.hash=v;setSidebarOpen(false);window.scrollTo({top:0,behavior:'smooth'});},[]);
  useEffect(()=>{const onHash=()=>setView(initialView());window.addEventListener('hashchange',onHash);return()=>window.removeEventListener('hashchange',onHash)},[]);
  useEffect(()=>{
    getHealth().then(()=>setOnline(true)).catch(()=>setOnline(false));
    getRadar().then(d=>setRadar(d.sort((a,b)=>b.score-a.score))).catch(()=>setRadar([]));
    getTopics().then(d=>setTopics(Array.isArray(d.topics)?d.topics:[])).catch(()=>setTopics([])).finally(()=>setCatalogLoading(false));
    getV7Radar().then(d=>setV7Radar((d.predictions||[]).sort((a,b)=>b.model_score-a.model_score))).catch(()=>setV7Radar([]));
  },[]);
  useEffect(()=>{function keyboard(e:KeyboardEvent){if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'){e.preventDefault();navigate('explore');window.setTimeout(()=>document.getElementById('rr-search')?.focus(),20)}if(e.key==='Escape')setSidebarOpen(false)}window.addEventListener('keydown',keyboard);return()=>window.removeEventListener('keydown',keyboard)},[navigate]);
  const showToast=useCallback((s:string)=>{setToast(s);window.setTimeout(()=>setToast(''),4200)},[]);
  const getRelated=useCallback(async(q:string)=>{
    if(!q.trim())return;setSuggestLoading(true);
    try{const data=await getSuggestions(q);setSuggestions(data)}catch(e){setSuggestions({query:q,components:[],notice:e instanceof Error?e.message:'Öneriler alınamadı.'});showToast('Öneri servisi kullanılamadı. API bağlantısını kontrol et.')}finally{setSuggestLoading(false)}
  },[showToast]);
  const submitQuery=useCallback(async(q:string)=>{
    const text=q.trim();if(text.length<2||text.length>150){setError('2–150 karakter arasında bir araştırma konusu gir.');return;}
    const token=++searchToken.current;setBusy(true);setError('');setSuggestions(null);setResult(null);navigate('explore');setQuery(text);
    try{const data=await resolveQuery(text);if(token!==searchToken.current)return;if(!Array.isArray(data.yearly_data))throw new Error('Yıllık yayın verisi alınamadı.');setResult(data);
      if(data.match_type==='title_search'||Number(data.total_publications||0)===0)void getRelated(text);
    }catch(e){if(token===searchToken.current)setError(e instanceof Error?e.message:'Arama tamamlanamadı.')}finally{if(token===searchToken.current)setBusy(false)}
  },[getRelated,navigate]);
  const openRelated=useCallback(async(opt:SuggestedTopic)=>{
    const token=++searchToken.current;setBusy(true);setError('');setSuggestions(null);setResult(null);navigate('explore');setQuery(opt.name);
    try{const data=await getRelatedSeries(opt.kind,opt.id);if(token!==searchToken.current)return;setResult(data)}catch(e){if(token===searchToken.current)setError(e instanceof Error?e.message:'Seçilen konu analiz edilemedi.')}finally{if(token===searchToken.current)setBusy(false)}
  },[navigate]);
  const openTopic=useCallback(async(t:Topic)=>{
    const token=++searchToken.current;setBusy(true);setError('');setSuggestions(null);setResult(null);setQuery(t.topic_name);navigate('explore');
    try{const series=await getTrend(t.topic_id);if(token!==searchToken.current)return;setResult(fromTopic(t,series.yearly_data||[]))}catch(e){if(token===searchToken.current)setError(e instanceof Error?e.message:'Topic verileri okunamadı.')}finally{if(token===searchToken.current)setBusy(false)}
  },[navigate]);
  const openKeyword=useCallback(async(name:string,id:string)=>{
    const token=++searchToken.current;setBusy(true);setError('');setSuggestions(null);setResult(null);setQuery(name);navigate('explore');
    try{const data=await getRelatedSeries('keyword',id);if(token!==searchToken.current)return;setResult(data)}catch(e){if(token===searchToken.current)setError(e instanceof Error?e.message:'Keyword verisi alınamadı.')}finally{if(token===searchToken.current)setBusy(false)}
  },[navigate]);
  return <div className="app-shell">
    <Sidebar view={view} navigate={navigate} open={sidebarOpen} onClose={()=>setSidebarOpen(false)} online={online} catalogCount={topics.length}/>
    <main className="main"><header className="topbar"><div style={{display:'flex',alignItems:'center',gap:13}}><button className="round-btn mobile-menu" onClick={()=>setSidebarOpen(true)} aria-label="Menüyü aç"><Menu size={19}/></button><div className="breadcrumb"><span>RESEARCH RADAR</span><ChevronRight className="breadcrumb-sep" size={14}/><strong>{titleMap[view]}</strong></div></div>
      <div className="top-actions"><span className="top-status"><span className={`dot ${online?'online':''}`}/>{online?'API bağlı':online===false?'API kapalı':'Bağlanıyor'}</span><button title="Ara (Ctrl+K)" className="round-btn" onClick={()=>{navigate('explore');window.setTimeout(()=>document.getElementById('rr-search')?.focus(),20)}}><Search size={17}/></button><button title="Bağlantıyı kontrol et" className="round-btn" onClick={()=>{setOnline(null);getHealth().then(()=>{setOnline(true);showToast('FastAPI bağlantısı aktif')}).catch(()=>{setOnline(false);showToast('FastAPI bağlantısı yok. 8000 portunu kontrol et.')})}}><RefreshCw size={16}/></button></div></header>
      <div className="container">
        {online===false?<div style={{marginBottom:17}}><Notice tone="amber" text="FastAPI sunucusuna ulaşılamıyor. Canlı arama ve tahmin için 8000 portunda FastAPI'yi başlat. Radar dosyası varsa çevrimdışı incelenebilir."/></div>:null}
        {view==='overview'?<Overview topics={topics} radar={radar} navigate={navigate} onOpenTopic={openTopic} online={online}/>:
         view==='explore'?<Explore query={query} setQuery={setQuery} onSubmit={submitQuery} busy={busy} result={result} suggestions={suggestions} suggestLoading={suggestLoading} onPickSuggestion={openRelated} error={error}/>:
         view==='catalog'?<Catalog topics={topics} onOpenTopic={openTopic} loading={catalogLoading}/>:
         view==='rising-cs'||view==='rising-global'?<RisingTopicsPage key={view} scope={view==='rising-cs'?'computer-science':'global'} onOpenTopic={openTopic} onOpenKeyword={openKeyword}/>:
         <RadarPage rows={radar} v7rows={v7Radar} onOpenTopic={openTopic} onOpenKeyword={openKeyword}/>}
        <div className="footer"><span>© 2026 ResearchRadar · Akademik araştırma keşfi</span><span style={{display:'flex',alignItems:'center',gap:7}}><CircleHelp size={13}/>Tahmin skorları olasılık değildir.</span><span>OpenAlex · {yearsRange}</span></div>
      </div>
    </main>
    {toast?<div className="toast">{toast}</div>:null}
  </div>;
}
