/* เสียงไทยของ TORBOT.ai: แปลงข้อความเป็นเสียงอ่าน แล้วสร้างเสียงในเครื่องของผู้ใช้
   โมเดลเสียง: VachanaTTS โดย VIZINTZOR (MIT) huggingface.co/VIZINTZOR/VachanaTTS
   วิธีถอดเสียงอ่าน: พอร์ตจาก TLTK (MIT) และข้อมูลคำอ่านจาก thaig2p โดย nozomiyamada
   การตัดคำ: อัลกอริทึม newmm และพจนานุกรมของ PyThaiNLP (Apache-2.0)
   ตัวรันโมเดล: ONNX Runtime Web (MIT) */
'use strict';
const REV='6fa5f03a26f8ec0c0e0582e9e6812efa84d38688',HF=`https://huggingface.co/VIZINTZOR/VachanaTTS/resolve/${REV}/voices/`,ORT='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const BOX='torbot-voice-1',ENGINE={url:ORT+'ort-wasm-simd-threaded.wasm',size:14848852};
const VOICES={th_f_1:'e87f6d6f825680118cc412f6f9da944bdece5ebe772769a14b2d8359a07c5bf1',th_m_1:'c63bedc664d8a2c525181360f4dfa624d2940b3636de6caff141353f72d984bd',th_f_2:'9131b63ef9699e40f59b579be50cd32c688b86a73269394529248274883edb1c',th_m_2:'dbb7e73e093b5ba7b1bc0612c1a31a63e76874a1af3d0231bbf4ab68720cb837'},VSIZE=63516050;
const urlOf=v=>HF+v+'.onnx';

/* ---------- ข้อความเป็นเสียงอ่าน ---------- */
let D=null;
const SEG='\x1f',SSEG='\x1e',esc=s=>s.replace(/[.*+?^${}()|[\]\\]/g,'\\$&'),bump=(m,k,n)=>m.set(k,(m.get(k)||0)+n);
const absW=w=>w.replace(/[่้๊๋]/g,'').replace(/[ก-ฮ]/g,'C'),absP=p=>p.replace(/[0-9]/g,'').replace(/[^aeio@OuxU]/g,'C');
function prepare(o){
  const N=o.syl.length,sid=new Map(o.syl.map((x,i)=>[x,i])),tri=new Map(),bi=new Map(),biType=new Map(),cnt=new Float64Array(N),type=new Float64Array(N);let total=0;
  for(let i=0,T=o.tri;i<T.length;){const a=T[i++];for(let m=T[i++];m--;){const b=T[i++];let sum=0;const l=T[i++];for(let k=l;k--;){const c=T[i++],v=T[i++];tri.set((a*N+b)*N+c,v);sum+=v}bi.set(a*N+b,sum);biType.set(a*N+b,l);type[a]++;cnt[b]+=sum;total+=sum}}
  let lex=0;for(const c of cnt)if(c)lex++;
  const p3=new Map,f3=new Map,p2=new Map,f2=new Map,p1=new Map,f1=new Map,p0=new Map,f0=new Map;
  for(const line of o.phs.split('\n')){if(!line)continue;const[x,c]=line.trimEnd().split('\t'),n=+c,[fs,p]=x.split('/'),[a,b,d]=fs.split('-');bump(p3,`${a}-${b}-${d}/${p}`,n);bump(f3,fs,n);bump(p2,`${a}-${b}/${p}`,n);bump(f2,`${a}-${b}`,n);bump(p2,`${b}-${d}/${p}`,n);bump(f2,`${b}-${d}`,n);bump(p1,`${b}/${p}`,n);bump(f1,b,n);bump(p0,`${absW(b)}/${absP(p)}`,n);bump(f0,absW(b),n)}
  const pairs=s=>new Map(s.split('\n').map(l=>{const i=l.indexOf('\t');return[l.slice(0,i),l.slice(i+1)]})),words=new Set(o.words.split('\n'));
  /* แบบพยางค์ที่เป็นตัวอักษรล้วนเทียบตรงๆ เร็วกว่าใช้ regex */
  const pron=o.pron.map(([f,ps])=>({ps,lit:/[[\](){}*+?|\\.^$]/.test(f)?null:f,re:/[[\](){}*+?|\\.^$]/.test(f)?new RegExp(f,'y'):null}));
  const st={};for(const c of'XAKCRGE')st[c]=o.stable.X;for(const c of'YDZHF')st[c]=o.stable.Y;
  return{N,sid,tri,bi,biType,cnt,type,total,lex,p3,f3,p2,f2,p1,f1,p0,f0,words,maxW:Math.max(...[...words].map(w=>w.length)),t2p:pairs(o.t2p),tdict:new Set(o.tdict.split('\n')),pron,st,AK:o.AK,eng:new Map([...pairs(o.eng),['iphone','ไอโฟน'],['ipad','ไอแพด'],['facebook','เฟซบุ๊ก'],['instagram','อินสตาแกรม'],['tiktok','ติ๊กต็อก'],['youtube','ยูทูบ']]),tcc:new RegExp(o.tcc,'y'),ipa:o.ipa}}

/* ตัดคำแบบ newmm */
function tccAt(t){const a=new Uint8Array(t.length+1);let p=0;while(p<t.length){D.tcc.lastIndex=p;const m=D.tcc.exec(t);p+=m&&m[0].length||1;a[p]=1}return a}
const prefixes=(t,p)=>{const o=[];for(let n=1;n<=D.maxW&&p+n<=t.length;n++){const w=t.slice(p,p+n);if(D.words.has(w))o.push(w)}return o};
const OTHER=/[-a-zA-Z]+|\d+([,.]\d+)*|[ \t]+|\r?\n|[^\u0E00-\u0E7F \t\r\n]+/y,skipAt=(t,p)=>{OTHER.lastIndex=p;const m=OTHER.exec(t);return m?p+m[0].length:0};
function cut(t){const out=[],ok=tccAt(t),L=t.length,add=(q,x)=>{if(!q.includes(x)){q.push(x);q.sort((a,b)=>a-b)}};let G=new Map,size=0,q=[0],end=0;
  while(q[0]<L){const b=q.shift();for(const w of prefixes(t,b)){const e=b+w.length;if(!ok[e])continue;G.has(b)?G.get(b).push(e):G.set(b,[e]);size++;add(q,e);if(size>50)break}
    if(q.length===1){const goal=q[0],seen=new Set([end]),Q=[[end]];let path=null;while(Q.length&&!path){const p=Q.shift();for(const x of G.get(p.at(-1))||[]){if(x===goal){path=[...p,x];break}if(!seen.has(x)){seen.add(x);Q.push([...p,x])}}}
      size=0;G=new Map;for(const x of(path||[end,goal]).slice(1)){out.push(t.slice(end,x));end=x}}
    else if(!q.length){let e=skipAt(t,b);if(!e){e=L;for(let p=b+1;p<L;p++)if(ok[p]&&(prefixes(t,p).some(w=>ok[p+w.length]&&!/^[ก-ฮ]{0,2}$/.test(w))||skipAt(t,p))){e=p;break}}size=0;G=new Map;out.push(t.slice(b,e));end=e;q=[e]}}
  return out}

/* แยกพยางค์และเดาเสียงอ่าน (TLTK) */
let PR=new Map;
const say=(k,p)=>{const a=PR.get(k);if(!a)PR.set(k,[p]);else if(!a.includes(p))a.push(p)};
function probTri(L){let a=SEG,b=SEG,s=1;const id=x=>D.sid.get(x)??-1;for(const w of L){const i=id(w),j=id(b),k=id(a);let p3=0,p2=0,p1=0;
    if(i>=0&&j>=0&&k>=0){const v=D.tri.get((k*D.N+j)*D.N+i);if(v)p3=v/(D.bi.get(k*D.N+j)+(D.biType.get(k*D.N+j)||0))}
    if(i>=0&&j>=0){const v=D.bi.get(j*D.N+i);if(v)p2=v/(D.cnt[j]+D.type[j])}
    if(i>=0&&D.cnt[i])p1=D.cnt[i]/(D.total+D.lex);
    s+=Math.log(.8*p3+.15*p2+.04*p1+1/(D.total+D.lex)**2);a=b;b=w}return s}
function karan(L){const o=[],seen=new Set;let x='',on=false;for(let s of L.slice().reverse()){if(s.length<4&&/.+์/.test(s)){on=true;x=s;continue}
    if(on){for(const p of(PR.get(s)||[]).slice())if(!seen.has(s+x+'\n'+p)){seen.add(s+x+'\n'+p);say(s+x,p)}s+=x;on=false}o.push(s)}return o.reverse()}
const live=p=>{const x=p.replace(/ch/g,'C').replace(/[0-4]/g,'');return/[mnwjlN]8?$/.test(x)?true:/[pktfscC]8?$/.test(x)?false:/([aeiouxOU@])\1/.test(x)};
/* วรรณยุกต์: ไม่มี เอก โท ตรี จัตวา */
const TN={mL:'01234',mD:'19234',hL:'41299',hD:'19299',lL:'02399',lDl:'29394',lDs:'32994'};
function tone(key,p,code,cm){if(!p)return['','9'];if(/[0-4]8/.test(p))return[p.replace(/([0-4])8/g,'$1'),''];let lead='',init='';const lx=cm.split(' ');
  if(code.includes('X'))init=lx[0];else if(/AK|CR/.test(code)){lead=lx[0];if(lx.length>1)init=lx[1]}
  const L=live(p);if(p.includes("+'"))p=p.replaceAll('+','ผฝถขสหฉศษ'.includes(lead)||'กจดตบปอ'.includes(lead)?'1':'3');
  const m=key.match(/[่้๊๋]/g)||[],i=['่','้','๊','๋'].findIndex(c=>m.includes(c))+1,g=k=>[p,TN[k][i]],son='งญณนมยรลวฬ'.includes(init);
  if('กจดตฎฏบปอ'.includes(init))return g(L?'mL':'mD');if('ขฃฉฐถผฝสศษห'.includes(init))return g(L?'hL':'hD');
  if(son&&lead&&'ขฃฉฐถผฝสศษห'.includes(lead))return g(L?'hL':'hD');if(son&&lead&&'กจดตฎฏบปอ'.includes(lead))return g(L?'mL':'mD');
  if('คฅฆชฌซฑฒทธพภฟฮงญณนมยรลวฬฤฦ'.includes(init))return g(L?'lL':/[aeiouxOU@][aeiouxOU@]+/.test(p)?'lDl':'lDs');return[p,'9']}
function allowed(code,cm,form){if(form.includes('.'))return true;if(code.includes('CR')&&/^(ผ ร|ด ล|ต ล|ท ล|ด ว|ต ว|ท ว|บ ว|ป ว|พ ว|ฟ ว|ผ ว|ส ล|ส ว|ร ร|ศ ล|ศ ว)/.test(cm))return false;
  if(code.includes('AK')){const c=cm.split(' ');if(!(D.AK[c[0]]||'').includes(c[1]))return false}return!(/[ก-ฮ] ข/.test(cm)&&!/[ุัเ]/.test(form))}
function reshape(form,p){if(/xx[nmN][12]/.test(p))p=p.replaceAll('xx','x');else if(/ee[nmN][12]/.test(p))p=p.replaceAll('ee','e');else if(/@@[nmN][12]/.test(p))p=p.replaceAll('@@','\\@');
  const last=p.split("'").at(-1);if(/^(อย่า|อยู่|อย่าง|อยาก)$/.test(form)&&p.includes("'"))return last;
  if(form.includes('ห')&&p.includes('ha1')&&!/หนุ$|หก|หท|หพ|หฤ|หโ/.test(form))return last;
  return/[จซศส]ร/.test(form)&&/[cs]r/.test(p)?p.replaceAll('r',''):p}
function syllables(t){PR=new Map;const L=t.length,C=Array.from({length:L+1},()=>new Map),best=new Map;
  for(const{ps,lit,re}of D.pron)for(let i=0;i<L;i++){let m;if(lit){if(!t.startsWith(lit,i))continue;m=[lit]}else{re.lastIndex=i;m=re.exec(t);if(!m)continue}
    const key=m[0];if(!key)continue;C[i].set(i+key.length,[key]);if(m.length===1)for(const p of ps)say(key,p);const cm=m.slice(1).join(' ');
    for(const P of ps){const code=P.replace(/[^AKYDZCRX]/g,'');if(!code){say(key,P);continue}let p=P,bad=false;[...code].forEach((x,n)=>{const s=D.st[x]?.[m[n+1]];if(s===undefined)bad=true;else p=p.replaceAll(x,()=>s)});if(bad)continue;p+='8';
      if(allowed(code,cm,key)){const r=tone(key,p,code,cm);p=reshape(key,r[0]);if(r[1]<'5'){p=p.replaceAll('8',r[1]);say(key,p)}}
      if(key.startsWith('ทร')&&p.startsWith('thr')){p=p.replaceAll('thr','s');say(key,p)}}}
  for(const[k,v]of C[0])best.set(k,probTri(v));
  for(let j=1;j<L;j++){const s1=C[0].get(j);if(!s1)continue;for(const[k,s2]of C[j]){const x=karan(s1.concat(s2)),p=probTri(x);if(!C[0].has(k)||p>best.get(k)){C[0].set(k,x);best.set(k,p)}}}
  return C[0].get(L)||null}
const lg=(m,k,f,g)=>{const v=m.get(k);return v>0?(1+Math.log(v))/(1+Math.log(f.get(g))):0};
const score=(p,a,w,b)=>.8*lg(D.p3,`${a}-${w}-${b}/${p}`,D.f3,`${a}-${w}-${b}`)+.16*(lg(D.p2,`${a}-${w}/${p}`,D.f2,`${a}-${w}`)*.25+lg(D.p2,`${w}-${b}/${p}`,D.f2,`${w}-${b}`)*.75)+.03*lg(D.p1,`${w}/${p}`,D.f1,w)+1e-5*lg(D.p0,`${absW(w)}/${absP(p)}`,D.f0,absW(w))+1e-11;
/* ความสัมพันธ์ของพยางค์ที่ติดกัน ใช้เลือกว่าจะรวมเป็นคำไหน */
const mi=(x,y)=>{const a=D.sid.get(x)??-1,b=D.sid.get(y)??-1,n=a>=0&&b>=0&&D.bi.get(a*D.N+b)||0,ca=a>=0?D.cnt[a]:0,cb=b>=0?D.cnt[b]:0,z=n<1||ca<1||cb<1?1:0;return Math.abs(Math.log2((n+z)*(D.total+2*z)/((ca+z)*(cb+z))))};
function choose(S){const n=S.length,C=Array.from({length:n+1},()=>new Map),W=new Map,K=(i,j)=>i*1000+j;for(let i=0;i<n;i++){C[i].set(i+1,[S.slice(i,i+1)]);for(let j=i+1;j<=n;j++)if(D.tdict.has(S.slice(i,j).join(''))){C[i].set(j,[S.slice(i,j)]);let s=0;for(let k=i;k<j-1;k++)s+=mi(S[k],S[k+1]);W.set(K(i,j),s)}}
  const w=(i,j)=>W.get(K(i,j))||0;for(let j=1;j<n;j++){const a=C[0].get(j);if(!a)continue;for(const[k,b]of C[j]){const s=w(0,j)+w(j,k);if(!C[0].has(k)||s>w(0,k)){C[0].set(k,a.concat(b));W.set(K(0,k),s)}}}
  return C[0].get(n).flatMap(g=>g.map((s,i)=>{const P=PR.get(s)||[];if(P.length===1)return P[0];let top=0,o='';for(const p of P){const v=score(p,g[i-1]??'|',s,g[i+1]??'|');if(v>top||v===top&&p.includes("'")&&p.length>o.length){top=v;o=p}}return o}))}
const MAP=[['iia','J'],['ia','J',1],['UUa','W'],['Ua','W',1],['uua','R'],['ua','R',1],['aa','A'],['a','a',2],['ii','I'],['i','i',2],['UU','V'],['U','v'],['uu','U'],['u','u',2],['xx','Y'],['x','y'],['ee','E'],['e','e',2],['OO','X'],['O','x'],['oo','O'],['o','o',2],['@@','Z'],['@','z']].flatMap(([a,b,k])=>k===1?[[new RegExp(a,'g'),b+'-']]:[[new RegExp(a+'(?=\\d)','g'),b+'-'],...(k===2?[]:[[new RegExp(a,'g'),b]])]).concat([[/th/g,'T'],[/kh/g,'K'],[/ph/g,'P'],[/ch/g,'C']]);
function guess(word){word=word.replaceAll('เเ','แ').replaceAll('ํา','ำ').replaceAll('ฤา','ฤๅ').replaceAll('ฦา','ฦๅ');const out=[];for(const part of word.split(/[.\-ฯๆ]+/)){if(!part)continue;const S=syllables(part);if(!S)continue;
    for(const x of choose(S).join('~').split(/[|^~']/)){let y=x.replaceAll('\\','');if(!y)continue;let t=/\d$/.test(y)?+y.at(-1)+1:1;if(t>5)t-=5;y=y.slice(0,-1)+t;for(const[a,b]of MAP)y=y.replace(a,b);out.push(y)}}return out.join(' ')}
const V='aivueyoxzAIVUEYOXZJWR',ON=new Set('br bl pr pl Pr Pl fr fl dr tr Tr kr kl kw Kr Kl Kw b p P m f d t T n s r l c C k K N w j h ?'.split(' ')),CO='pmftdnslckNwj?-';
const ipa=s=>s.split(/\s+/).filter(Boolean).map(y=>{const t=y.at(-1),c=y.at(-2),v=y.at(-3),o=y.slice(0,-3);return'12345'.includes(t)&&c&&CO.includes(c)&&v&&V.includes(v)&&ON.has(o)?[...o].map(x=>D.ipa[x]).join('')+D.ipa[v+t]+D.ipa[c]:/^\d$/.test(y)?'':y}).join('');
const memo=new Map;
function wordIpa(w){let r=memo.get(w);if(r===undefined){r=D.t2p.has(w)?ipa(D.t2p.get(w)):/^[ก-ฮ]$/.test(w)?null:/^[ก-๙][ก-๙.\-]*$/.test(w)?ipa(guess(w)):w.trim()?ipa(w):'';if(memo.size>5000)memo.clear();memo.set(w,r)}return r}

/* ตัวเลข คำอังกฤษ และไม้ยมก */
const DG=['ศูนย์','หนึ่ง','สอง','สาม','สี่','ห้า','หก','เจ็ด','แปด','เก้า'],PL=['','สิบ','ร้อย','พัน','หมื่น','แสน'];
function num(s){s=s.replace(/^0+(?=\d)/,'');if(s==='0')return DG[0];if(s.length>6){const a=s.slice(0,-6),b=s.slice(-6);return num(a)+'ล้าน'+(+b?num(b):'')}return[...s].map((c,i)=>{const p=s.length-1-i,d=+c;return!d?'':p===1?(d===1?'':d===2?'ยี่':DG[d])+'สิบ':!p&&d===1&&s.length>1&&+s.slice(0,-1)?'เอ็ด':DG[d]+PL[p]}).join('')}
const numbers=t=>t.replace(/[๐-๙]/g,c=>c.charCodeAt(0)-0x0e50).replace(/(\d{1,2})(?::(\d\d)(?!\d)(?:\s*น\.)?|\.(\d\d)\s*น\.)/g,(m,a,b,c)=>` ${num(a)}นาฬิกา${+(b??c)?num(b??c)+'นาที':''} `).replace(/(\d[\d,]*)(?:\.(\d+))?/g,(m,a,b)=>{const s=a.replaceAll(',','');return` ${s.length>7||/^0\d/.test(s)?[...s].map(d=>DG[+d]).join(' '):num(s)}${b?'จุด '+[...b].map(d=>DG[+d]).join(' '):''} `});
function english(w){const e=w.toLowerCase();if(D.eng.has(e))return D.eng.get(e);let o='';for(let i=0;i<e.length;){let n=Math.min(4,e.length-i);while(n>1&&!D.eng.has(e.slice(i,i+n)))n--;o+=D.eng.get(e.slice(i,i+n))??'';i+=n}return o}
function clean(t){t=numbers(t).replace(/[{}[\]()\-_?/\\|!*%$&@#^<>+";:~`=“”‘’ฯ–—]/g,' ').replace(/[\u200b\ufeff]/g,'').replace(/\.{2,}|…/g,' ').replace(/[A-Za-z']+/g,w=>` ${/^[A-Z]{2,4}$/.test(w)?[...w].map(english).join(''):english(w.replaceAll("'",''))} `);
  /* ไม้ยมก: อ่านคำสุดท้ายซ้ำ */
  t=t.replace(/([ก-ฺเ-ๅ็-๎]+)((?:\s*ๆ)+)/g,(m,a,y)=>{const w=cut(a).at(-1);return a+w.repeat(y.replace(/\s/g,'').length)+' '});return t.replace(/ๆ/g,'').replace(/\s+/g,' ').trim()}
const phones=t=>{const c=clean(t);return c?cut(c).map(wordIpa).filter(x=>x!==null).join(' '):''};

const IDS=(()=>{const s=`_^$ !'(),-.:;?abcdefhijklmnopqrstuvwxyzæçðøħŋœǀǁǂǃɐɑɒɓɔɕɖɗɘəɚɛɜɞɟɠɡɢɣɤɥɦɧɨɪɫɬɭɮɯɰɱɲɳɴɵɶɸɹɺɻɽɾʀʁʂʃʄʈʉʊʋʌʍʎʏʐʑʒʔʕʘʙʛʜʝʟʡʢʲˈˌːˑ˞βθχᵻⱱ0123456789`,m=new Map([...s].map((c,i)=>[c,i]));m.set('ʰ',145);['\u0300','\u0301','\u0302','\u030c'].forEach((c,i)=>m.set(c,161+i));return m})();
const ids=p=>{const o=[1,0];for(const c of p){const i=IDS.get(c);if(i>2)o.push(i,0)}o.push(2);return o};
if(typeof module!=='undefined')module.exports={load:o=>D=prepare(o),phones,clean,cut,guess,ids,num};

/* ---------- ไฟล์เสียงในเครื่อง และการสร้างเสียง ---------- */
const box=()=>caches.open(BOX),stored=async v=>!!await(await box()).match(urlOf(v));
async function get(url,size,sha,on,sig){const c=await box(),old=await c.match(url);if(old){on(size);return}const r=await fetch(url,{signal:sig,cache:'no-store'});if(!r.ok||!r.body)throw Error('http '+r.status);
  const parts=[],rd=r.body.getReader();let n=0;for(;;){const{done,value}=await rd.read();if(done)break;parts.push(value);n+=value.length;on(n)}if(n!==size)throw Error('size');const blob=new Blob(parts);
  if(sha){const h=[...new Uint8Array(await crypto.subtle.digest('SHA-256',await blob.arrayBuffer()))].map(x=>x.toString(16).padStart(2,'0')).join('');if(h!==sha)throw Error('sha')}
  await c.put(url,new Response(blob,{headers:{'content-type':'application/octet-stream','content-length':String(n)}}))}
let ready=null;const models=new Map;let stopper=null;
const engine=()=>ready??=(async()=>{if(!D){const r=await fetch('voice-th.bin');if(!r.ok)throw Error('data '+r.status);D=prepare(JSON.parse(await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).text()))}
  if(!self.ort)importScripts(ORT+'ort.wasm.min.js');const w=await(await box()).match(ENGINE.url);ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=ORT;if(w)ort.env.wasm.wasmBinary=await w.arrayBuffer()})().catch(e=>{ready=null;throw e});
async function model(v){await engine();let m=models.get(v);if(m){models.delete(v);models.set(v,m);return m}const r=await(await box()).match(urlOf(v));if(!r)throw Error('missing');while(models.size>1){const[k,x]=models.entries().next().value;models.delete(k);await x.release?.()}m=await ort.InferenceSession.create(new Uint8Array(await r.arrayBuffer()));models.set(v,m);return m}
async function make({text,voice,length}){const m=await model(voice),x=ids(phones(text));if(x.length<4)return new Float32Array(0);const o=await m.run({input:new ort.Tensor('int64',BigInt64Array.from(x,BigInt),[1,x.length]),input_lengths:new ort.Tensor('int64',BigInt64Array.of(BigInt(x.length)),[1]),scales:new ort.Tensor('float32',Float32Array.of(.667,length||1,.8),[3])});return Float32Array.from(Object.values(o)[0].data)}
const OPS={async list(){const o=[];for(const v in VOICES)if(await stored(v))o.push(v);return o},
  async load({voices},tell){stopper=new AbortController;const total=ENGINE.size+voices.length*VSIZE;let base=0,last=0;const on=n=>{const t=Date.now();if(t-last>150||base+n===total){last=t;tell((base+n)/total)}};try{await get(ENGINE.url,ENGINE.size,'',on,stopper.signal);base+=ENGINE.size;for(const v of voices){await get(urlOf(v),VSIZE,VOICES[v],on,stopper.signal);base+=VSIZE}}finally{stopper=null}return OPS.list()},
  async wipe(){for(const m of models.values())await m.release?.();models.clear();await caches.delete(BOX);return[]},warm:({voice})=>model(voice).then(()=>true),make};
/* ทำทีละงาน งานด่วนแซงงานที่เตรียมล่วงหน้า */
const jobs=[];let busy=false;async function next(){if(busy)return;busy=true;while(jobs.length){let i=jobs.findIndex(j=>j.now);if(i<0)i=0;const j=jobs.splice(i,1)[0];try{const r=await OPS[j.op](j,p=>postMessage({id:j.id,p}));postMessage({id:j.id,r},r instanceof Float32Array?[r.buffer]:[])}catch(e){postMessage({id:j.id,e:String(e?.name==='AbortError'?'stopped':e?.message||e).slice(0,200)})}}busy=false}
if(typeof importScripts==='function')onmessage=({data:j})=>{if(j.op==='stop')return stopper?.abort();if(j.op==='rush'){const x=jobs.find(k=>k.id===j.job);if(x)x.now=true;return}if(j.op==='drop'){for(let i=jobs.length;i--;)if(jobs[i].op==='make'&&!jobs[i].now){postMessage({id:jobs[i].id,e:'dropped'});jobs.splice(i,1)}return}jobs.push(j);next()};
