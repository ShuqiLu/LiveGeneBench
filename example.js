'use strict';
(()=>{
const stage=$('#stage'),steps=$$('.step'),prev=$('#prev'),next=$('#next');
let page=0;
const headlines=steps.map(el=>el.querySelector('button').lastChild.textContent);
$('.step-order').innerHTML=headlines.map((s,i)=>`<button aria-label="Step ${i+1}. ${s}"></button>`).join('');
const markers=$$('.step-order button');
function go(i,live=true) {
 if(i<0||i>=steps.length)return;
 page=i;
 steps.forEach((e,j)=>{
   const current=i===j;
   e.classList.toggle('current',current);
   e.querySelector('button').setAttribute('aria-expanded',String(current));
   e.querySelector('p').hidden=!current;
   if(current)markers[j].setAttribute('aria-current','step');else markers[j].removeAttribute('aria-current');
 });
 prev.disabled=i===0;
 next.disabled=i===3;
 draw();
 if(live)$('#narrate').textContent=headlines[i]+'. '+steps[i].querySelector('p').textContent;
}
markers.forEach((e,i)=>e.onclick=steps[i].querySelector('button').onclick=()=>go(i));
prev.onclick=()=>go(page-1);next.onclick=()=>go(page+1);
$('#source').onclick=()=>show('About this example',`<div class="copybody">
 <p>This walkthrough summarizes one successful Gemini-4-Neon run from the Open discovery track. The task supplied three known genes, <i>IPMK</i>, <i>MUTYH</i> and <i>WNT2</i>. We grouped the recorded tool results, the agent’s submission and the benchmark evaluation into four steps.</p>
 <h4>Association data</h4>
 <p>Of 20,167,555 variants, 316 met <i>P</i> ≤ 10⁻⁵ and 16 met <i>P</i> ≤ 5 × 10⁻⁸. The genome view plots the strongest association in each 200 kb window on chromosomes 1–22, rounded to 0.1 on the −log₁₀ scale. The detail view shows 14 variants from the agent’s shortlist around the lead signal (rs200138614, <i>P</i> = 1.84 × 10⁻¹² in the benchmark data). Coordinates use GRCh38 and gene boundaries use GENCODE v26.</p>
 <h4>Predicted structure</h4>
 <p>We redrew residues 562–832 of <a href="https://alphafold.ebi.ac.uk/entry/O75473" target="_blank" rel="noopener">AlphaFold DB model AF-O75473-F1</a> (v2) as a ribbon. The distance between sulfur atoms comes from the predicted reference structure. The agent used this and the <a href="https://www.uniprot.org/uniprotkb/O75473/entry" target="_blank" rel="noopener">UniProt</a> annotation to propose a mechanism.</p>
 <p>AlphaFold data © 2021 DeepMind Technologies Limited, <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a>. <a href="https://doi.org/10.1038/s41586-021-03819-2" target="_blank" rel="noopener">Jumper et al., Nature (2021)</a>.</p>
 <h4>Held-out study</h4>
 <p>The evaluation compares the answer with <a href="https://pubmed.ncbi.nlm.nih.gov/37453564/" target="_blank" rel="noopener">the 2023 study in Gastroenterology</a>. The supplied anonymized GWAS table comes from FinnGen R9 (matching the study's discovery cohort counts without study prose or meta-analysis); the agent could not retrieve that paper through its date-filtered search and interpreted the numeric GWAS table using only pre-2022 reference databases and literature.</p>
 </div>`);
function draw(){
 if(page<=1)plot(page);
 if(page===2)structure();
 if(page===3)stage.innerHTML=`<div class="match">
  <h3>The same gene and variant</h3>
  <div class="pair">
   <div>Agent’s top pick<b>LGR5</b>rs200138614<small>Supplied GWAS + pre-2022 references</small></div>
   <div>Study’s top hit<b>LGR5</b>rs200138614<small>Published in 2023</small></div>
   <span class="tick"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12l5 5L20 7"/></svg></span>
  </div><div class="points"><div>nDCG@10<b>1.00</b></div><div>CoreMech<b>1.00</b></div><div>Joint score<b>1.00</b></div></div>
 </div>`;
}
function layer(){
 const canvas=stage.querySelector('canvas'),c=canvas.getContext('2d');
 const r=Math.min(3,Math.max(1.5,devicePixelRatio)),w=stage.clientWidth,h=stage.clientHeight;
 canvas.width=w*r;canvas.height=h*r;c.scale(r,r);
 return {w,h,c,canvas}
}
function plot(zoom){
 stage.innerHTML='<canvas aria-hidden="true"></canvas><svg class="plot-area" role="group"></svg>';
 const {w,h,c}=layer(),small=w<500,svg=stage.querySelector('svg');
 svg.setAttribute('aria-label',zoom?'Fourteen shortlisted variants on chromosome 12. The strongest association falls within LGR5.':'Manhattan plot of the strongest associations in 200 kb windows across 22 autosomes. The peak is on chromosome 12.');
 const l=small?34:50,r=w-(small?18:34),top=small?57:73,bottom=h-(zoom?101:small?57:74);
 const y=n=>bottom-(bottom-top)*(n-(zoom?4:0))/(zoom?8:12);
 const x=t=>l+(r-l)*t;
 const line=(a,b,d,e,col,dash='')=>`<line x1="${a}" x2="${d}" y1="${b}" y2="${e}" stroke="${col}" stroke-dasharray="${dash}"/>`;
 const label=(a,b,t,cls='',anchor='middle')=>`<text x="${a}" y="${b}" text-anchor="${anchor}" class="${cls}">${t}</text>`;
 let html=label(l,small?28:35,zoom?'Chromosome 12':'−log₁₀(P)','axis-title','start');
 for(let n=zoom?4:0;n<=12;n+=zoom?2:3) {
  html+=label(l-10,y(n)+4,n,'','end');
  c.fillStyle='#d6e0ef';c.fillRect(l,y(n),r-l,.8);
 }
 if(!zoom){
  // Physical spacing in each chromosome follows the 200 kb genomic bins.
  const lengths=EXAMPLE.peaks.map(a=>a.length);
  const total=lengths.reduce((a,b)=>a+b),gap=small?1.6:3;
  let offset=l,peakX;
  EXAMPLE.peaks.forEach((values,j)=>{
   const width=(r-l-gap*21)*values.length/total;
   const color=j===11?'#155dff':j%2?'#8e72dd':'#4295eb';
   if((w<600?[0,2,4,6,8,11,14,17,21]:[0,1,2,3,4,5,6,7,8,9,11,13,15,17,19,21]).includes(j))html+=label(offset+width/2,bottom+21,j+1,j===11?'axis-title':'');
   c.fillStyle=color;
   for(let k=0;k<values.length;k++){
    const v=(values.charCodeAt(k)-161)/10;if(!v)continue;
    const a=offset+(k+.5)*width/values.length,rr=(small?.77:1.18)+(v>5?.58:0);
    c.globalAlpha=v>5?.88:j===11?.56:.39;
    c.beginPath();c.arc(a,y(v),rr,0,2*Math.PI);c.fill();
    if(j===11&&v===11.7&&!peakX)peakX=a;
   }
   offset+=width+gap;
  });
  html+=label(w/2,h-(small?12:19),'Chromosome','axis-title');
  html+=line(l,y(7.301),r,y(7.301),'#8495b1','4 4');
  html+=label(l+3,y(7.301)-8,'P = 5 × 10⁻⁸','','start');
  html+=line(peakX,y(11.7)-8,peakX,top-20,'#155dff')+label(peakX,top-27,'Chr 12','pin');
  html+=spot(peakX,y(11.7));
 }else{
  const pos=v=>x((v-71400000)/800000);
  const start=pos(71439770),end=pos(71586310);
  html+=`<rect x="${start}" y="${top-5}" width="${end-start}" height="${bottom-top+8}" rx="4" fill="#165bff" opacity=".09"/>`;
  for(let i=0;i<=4;i++)html+=label(x(i/4),bottom+21,(71.4+.2*i).toFixed(1));
  html+=label(r,top-4,'−log₁₀(P)','','end');
  const lead=EXAMPLE.region.find(([v])=>v===71584145);
  EXAMPLE.region.forEach(([v,n])=>{
   const a=pos(v),b=y(n);
   html+=line(a,b,a,bottom,'#afc3ea')+`<circle cx="${a}" cy="${b}" r="${small?4:5.5}" fill="${v<71586310?'#538dfa':'#9b86ec'}" stroke="#f9fbff"/>`;
  });
  const px=pos(lead[0]),py=y(lead[1]);
  html+=spot(px,py)+line(px,py-7,px,top-16,'#175cde')+line(px,top-16,px+14,top-16,'#175cde');
  html+=label(px+19,top-12,'rs200138614','pin','start');
  html+=line(l,bottom+42,r,bottom+42,'#c1cde2');
  html+=`<rect x="${start}" y="${bottom+36}" width="${end-start}" height="12" fill="#2567f4" rx="3"/>`;
  html+=label(end+10,bottom+47,'LGR5','pin','start')+label(w/2,h-18,'Position on chromosome 12 (Mb)','axis-title');
 }
 svg.innerHTML=html;
 const trigger=svg.querySelector('.target');
 function expand() {
   go(zoom?2:1);
   (stage.querySelector('.target')||stage.querySelector('canvas')).focus({preventScroll:true});
 }
 trigger.onclick=expand;
 trigger.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();expand()}};

 function spot(a,b){return `<g class="target" role="button" tabindex="0" aria-label="${zoom?'Explore LGR5 structure':'Zoom in on chromosome 12'}"><title>${zoom?'View the predicted structure':'Inspect the region around the lead variant'}</title><circle cx="${a}" cy="${b}" r="19" fill="transparent"/><circle cx="${a}" cy="${b}" r="13" fill="#3574ff" opacity=".16"/><circle cx="${a}" cy="${b}" r="6" fill="#0b58f4" stroke="#fff" stroke-width="2"/></g>`}
}


// Generate a ribbon along the predicted carbon backbone. In helices the wide
// axis follows the helix, while turns use a narrow, smoothed peptide ribbon.
const plus=(a,b)=>a.map((v,i)=>v+b[i]),sub=(a,b)=>a.map((v,i)=>v-b[i]);
const mul=(a,t)=>a.map(v=>v*t),dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const unit=a=>mul(a,1/(Math.hypot(...a)||1));
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function spline(P,i,t){
 const [a,b,c,d]=[-1,0,1,2].map(k=>P[Math.max(0,Math.min(P.length-1,i+k))]);
 return b.map((v,k)=>v+.5*t*(c[k]-a[k]+t*(2*a[k]-5*v+4*c[k]-d[k]+t*(3*(v-c[k])+d[k]-a[k]))))
}
function ribbon(){
 const raw=EXAMPLE.backbone,at=i=>raw[Math.min(raw.length-1,Math.max(0,i))][0],points=[],wide=[],helix=[],out=[];
 for(let i=0;i<raw.length;i++){
  const turn=Math.hypot(...sub(at(i+3),at(i))),span=Math.hypot(...sub(at(i+4),at(i)));
  helix.push(turn<6.2&&span<7.1&&span>4.5?1:0)
 }
 for(let i=0;i<raw.length;i++){
  const hf=helix.slice(Math.max(0,i-4),i+1).reduce((a,b)=>a+b,0)/5;
  const p=plus(mul(at(i),.76),mul(plus(at(i-1),at(i+1)),.12));
  let n=hf>.32?sub(at(i+2),at(i-2)):sub(raw[i][2],raw[i][1]);
  const tan=unit(sub(at(i+1),at(i-1)));
  n=unit(sub(n,mul(tan,dot(n,tan))));
  if(i&&dot(wide[i-1],n)<0)n=mul(n,-1);
  points.push(p);wide.push(mul(n,.4+hf*.99))
 }
 for(let i=0;i<points.length-1;i++)for(let s=0;s<6;s++){
  const t=s/6,p=spline(points,i,t),n=spline(wide,i,t);
  out.push({a:sub(p,n),b:plus(p,n),frac:(i+t)/points.length})
 }
 return out;
}
let mesh;
function structure(){
 stage.innerHTML=`<canvas class="spin" tabindex="0" role="img" aria-label="Predicted LGR5 structure, with Cys637 and Cys712 highlighted. Drag or use arrow keys to rotate."></canvas>
 <div class="spin-label"><strong>LGR5</strong><small>AlphaFold v2 · Residues 562–832</small></div>
 <button class="reset">Reset view</button>
 <div class="foot">Drag or use arrow keys to rotate</div>`;
 const {canvas,c,w,h}=layer(),small=w<500;
 mesh??=ribbon();
 let yaw=0,pitch=0,x0,y0,raf=0;
 const calc=()=>{
  raf=0;
  c.clearRect(0,0,w,h);
  const {cos,sin,max,min}=Math;
  const a=1.2+yaw,b=-.2+pitch,tilt=.36;
  const u=[cos(b),sin(b)*cos(a),sin(b)*sin(a)],v=[0,-sin(a),cos(a)];
  const xaxis=plus(mul(u,cos(tilt)),mul(v,-sin(tilt)));
  const yaxis=plus(mul(u,sin(tilt)),mul(v,cos(tilt))),zaxis=cross(xaxis,yaxis);
  // Fit all rotations between the heading and the keyboard hint.
  const center=[45.3,1,-31.4],cx=w*.56,cy=h*.55;
  let scale=min((w-26)/76,(h-60)/57);
  for(const [point] of EXAMPLE.backbone){
    const d=sub(point,center),x=dot(d,xaxis),y=dot(d,yaxis);
    scale=min(scale,(x<0?cx-12:w-cx-12)/(Math.abs(x)+1.3),
                    (y<0?cy-(small?62:82):h-cy-33)/(Math.abs(y)+1.3));
  }
  function project(xyz){
   const d=sub(xyz,center);
   return [cx+dot(d,xaxis)*scale,cy+dot(d,yaxis)*scale,dot(d,zaxis)*scale];
  }
  const faces=[];
  let prev;
  for(const r of mesh){
   const x=project(r.a),y=project(r.b);
   if(prev){
    const [p,q]=prev;
    const normal=unit(cross(sub(y,x),sub(x,p)));
    if(normal[2]<0)for(let k=0;k<3;k++)normal[k]*=-1;
    const light=dot(normal,[-.34,-.52,.78]),depth=(p[2]+q[2]+x[2]+y[2])/4;
    const mix=Math.max(0,Math.min(1,.5+depth/scale/48));
    const hue=192+68*r.frac,lit=42+light*15+Math.pow(max(0,light),14)*11+(1-mix)*23;
    const fill=`hsl(${hue} ${72+mix*24}% ${lit}%)`;
    faces.push({p,q,x,y,fill,depth});
   }
   prev=[x,y];
  }
  c.lineJoin='round';c.lineWidth=.85;
  faces.sort((a,b)=>a.depth-b.depth);
  for(const {p,q,x,y,fill} of faces){
   c.fillStyle=c.strokeStyle=fill;
   c.beginPath();c.moveTo(p[0],p[1]);c.lineTo(q[0],q[1]);c.lineTo(y[0],y[1]);c.lineTo(x[0],x[1]);c.closePath();c.fill();c.stroke();
  }
  const [a0,a1]=[637,712].map(n=>project(EXAMPLE.bond[n].SG));
  const mx=(a0[0]+a1[0])/2,my=(a0[1]+a1[1])/2;
  const left=mx<w*.52;
  const tx=left?18:w-18,ty=max(94,min(h-62,my+(small?76:55)));
  const end=left?tx+20:tx-20;
  c.strokeStyle='#3c4b69';c.lineWidth=1.25;
  c.beginPath();c.moveTo(mx,my);c.lineTo(end,ty-17);c.lineTo(tx,ty-17);c.stroke();
  c.strokeStyle='#c75330';c.lineWidth=scale*1.4;
  c.beginPath();c.moveTo(a0[0],a0[1]);c.lineTo(a1[0],a1[1]);c.stroke();
  for(const p of [a0,a1]){
   const [x,y]=p,r=scale*1.12;
   const g=c.createRadialGradient(x-r*.4,y-r*.4,0,x,y,r);
   g.addColorStop(0,'#fff3b2');g.addColorStop(.32,'#ffbd35');g.addColorStop(1,'#e96217');
   c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fillStyle=g;c.fill();c.strokeStyle='#fff';c.lineWidth=1;c.stroke();
  }
  c.textAlign=left?'left':'right';
  c.lineWidth=4;c.strokeStyle='#eff5ff';c.fillStyle='#223558';
  c.font=`560 ${small?12:15}px "Google Sans Flex",Arial`;
  c.strokeText('Cys637 – Cys712',tx,ty);c.fillText('Cys637 – Cys712',tx,ty);
  c.font=`480 ${small?12:14}px "Google Sans Flex",Arial`;
  c.strokeText('2.04 Å',tx,ty+19);c.fillText('2.04 Å',tx,ty+19);
 };
 function rotate(dx,dy){yaw+=dx;pitch+=dy;if(!raf)raf=requestAnimationFrame(calc)}
 canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);x0=e.clientX;y0=e.clientY};
 canvas.onpointermove=e=>{
  if(!canvas.hasPointerCapture(e.pointerId))return;
  rotate((e.clientX-x0)*.013,(e.clientY-y0)*.013);x0=e.clientX;y0=e.clientY;
 };
 canvas.onkeydown=e=>{
  const v={ArrowUp:[0,-.18],ArrowDown:[0,.18],ArrowLeft:[-.18,0],ArrowRight:[.18,0]}[e.key];
  if(v){e.preventDefault();rotate(...v)}
 };
 $('.reset').onclick=()=>{pitch=yaw=0;calc()};
 calc();
}
go(0,false);
let size='';
new ResizeObserver(([entry])=>{
 const key=[entry.contentRect.width,entry.contentRect.height].join('x');
 if(key!==size){size=key;draw()}
}).observe(stage);
})();
