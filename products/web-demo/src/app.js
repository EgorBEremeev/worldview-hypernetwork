(function () {
  'use strict';
  const M=window.HypernetworkModel;
  const $=id=>document.getElementById(id);
  const fmt=(n,d=2)=>new Intl.NumberFormat('ru-RU',{minimumFractionDigits:d,maximumFractionDigits:d}).format(n);
  const integer=n=>new Intl.NumberFormat('ru-RU',{maximumFractionDigits:0}).format(n);
  const set=(id,value)=>{ $(id).textContent=value; };
  const svgNS='http://www.w3.org/2000/svg';
  function svg(tag,attrs,parent){
    const el=document.createElementNS(svgNS,tag);
    Object.entries(attrs).forEach(([name,value])=>el.setAttribute(name,String(value)));
    parent.append(el);return el;
  }
  function line(a,b,cls,parent){return svg('line',{x1:a.x,y1:a.y,x2:b.x,y2:b.y,class:cls},parent);}
  const left=Array.from({length:7},(_,i)=>({x:115+57*Math.cos(i*2*Math.PI/7),y:104+70*Math.sin(i*2*Math.PI/7)}));
  const right=Array.from({length:7},(_,i)=>({x:365+57*Math.cos(i*2*Math.PI/7+0.36),y:104+70*Math.sin(i*2*Math.PI/7+0.36)}));
  const cross=[];
  [left,right].forEach((group,g)=>{
    group.forEach((v,i)=>{
      group.slice(i+1).forEach(w=>line(v,w,`local-edge${g?' b':''}`,$('local-edges')));
      svg('circle',{cx:v.x,cy:v.y,r:7,class:g?'node-b':'node-a'},$('nodes'));
    });
  });
  left.forEach((v,i)=>{
    [i,(i+2)%7,(i+4)%7].forEach(j=>cross.push(line(v,right[j],'cross-edge',$('cross-edges'))));
  });
  function updateGraph(eta){
    cross.forEach((l,i)=>{const weight=Math.max(0,Math.min(1,eta*cross.length-i));l.setAttribute('opacity',String(0.55*weight));});
  }
  function guard(errorId,ids,callback){
    try{callback();$(errorId).hidden=true;set(errorId,'');}
    catch(e){set(errorId,e.message);$(errorId).hidden=false;ids.forEach(id=>set(id,'—'));}
  }
  function number(id){const raw=$(id).value.trim();if(!raw) throw new RangeError('Заполните числовое поле');const n=Number(raw);if(!Number.isFinite(n))throw new RangeError('Некорректное число');return n;}
  function list(text){
    const parts=text.trim().split(/[;\n]+/).map(x=>x.trim()).filter(Boolean);
    if(!parts.length) throw new RangeError('Введите числовые категории');
    return parts.map((p,i)=>{const normalized=p.replace(',','.'); if(!/^\+?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(normalized)) throw new RangeError(`Значение ${i+1}: используйте число и разделитель «;»`);const v=Number(normalized);if(!Number.isFinite(v))throw new RangeError('Некорректное число');return v;});
  }
  function updateSocieties(){
    const eta=Number($('connectivity').value)/100;
    set('connectivity-value',`${Math.round(eta*100)}%`);updateGraph(eta);
    guard('society-error',['rate-ratio','duration-ratio','pair-detail'],()=>{
      const n=number('society-size');
      if(n>1e9)throw new RangeError('Для интерфейса N не должно превышать 1 млрд');
      const result=M.twoSocieties(n,eta);
      set('rate-ratio',`${fmt(result.rateRatio,3)}×`);
      set('duration-ratio',`${fmt(100*result.epochDurationRatio,1)}%`);
      set('pair-detail',`При N ≫ 1: ${fmt(result.asymptoticRateRatio)}× и ${fmt(result.asymptoticDurationRatio*100,1)}%. Межобщественные взаимодействия при q=1: ${integer(result.crossJ)} за единицу времени.`);
    });
  }
  function tableRow(tbody,values){const row=document.createElement('tr');values.forEach(value=>{const cell=document.createElement('td');cell.textContent=value;row.append(cell);});tbody.append(row);}
  function updateOrders(){
    const tbody=$('order-rows');tbody.replaceChildren();
    guard('orders-error',[],()=>{
      const n=number('order-population');if(!Number.isSafeInteger(n)||n<4||n>1e9)throw new RangeError('N: целое число от 4 до 1 млрд');
      [2,3,4].forEach(k=>{const result=M.doublingEffect(n,k);tableRow(tbody,[String(k),integer(M.combinations(n,k)),`${fmt(result.exact,4)}×`,`${result.asymptotic}×`]);});
    });
  }
  function updateH(){
    $('distribution').replaceChildren();
    guard('H-error',['H-result','H-multiplier'],()=>{
      const values=list($('positions').value), gamma=number('gamma');
      const result=M.heterogeneityMultiplier(values,gamma),p=M.normalize(values);
      set('H-result',fmt(result.H,3));set('H-multiplier',`${fmt(result.multiplier,3)}×`);
      const colors=['#287f76','#6298a5','#c38742','#8f82b4','#6980a0','#9c6666','#7c9a5d'];
      p.forEach((v,i)=>{if(v===0)return;const b=document.createElement('span');b.style.flexGrow=String(v);b.style.flexBasis='0';b.style.backgroundColor=colors[i%colors.length];b.title=`Категория ${i+1}: ${fmt(v*100,1)}%`;$('distribution').append(b);});
      $('distribution').setAttribute('aria-label',`Доли категорий: ${p.map(v=>fmt(v*100,1)+'%').join('; ')}`);
    });
  }
  function updateSpectra(){
    guard('spectra-error',['jsd-result','js-distance'],()=>{
      const jsd=M.jsDivergence(list($('spectrum-a').value),list($('spectrum-b').value));
      set('jsd-result',fmt(jsd,4));set('js-distance',fmt(Math.sqrt(jsd),4));
    });
  }
  function updateClock(){
    const tbody=$('clock-rows');tbody.replaceChildren();
    guard('clock-error',['clock-result','person-years'],()=>{
      const rows=$('series').value.trim().split(/\n+/).filter(x=>x.trim());
      const data=rows.map((row,i)=>{
        const parts=row.split(';').map(x=>x.trim());
        if(parts.length!==3||parts.some(s=>!s))throw new RangeError(`Строка ${i+1}: ожидается год; N; J`);
        const vals=parts.map(x=>Number(x.replace(',','.')));
        if(vals.some(v=>!Number.isFinite(v)))throw new RangeError(`Строка ${i+1}: некорректные числа`);
        return {t:vals[0],N:vals[1],J:vals[2]};
      });
      const result=M.integrateClock(data,number('clock-scale'));
      set('clock-result',fmt(result.theta,6));set('person-years',integer(result.personYears));
      result.intervals.forEach(i=>tableRow(tbody,[`${i.from} — ${i.to}`,fmt(i.increment,6),fmt(i.cumulative,6)]));
    });
  }
  for(const id of ['connectivity','society-size'])$(id).addEventListener('input',updateSocieties);
  $('order-population').addEventListener('input',updateOrders);
  for(const id of ['positions','gamma'])$(id).addEventListener('input',updateH);
  for(const id of ['spectrum-a','spectrum-b'])$(id).addEventListener('input',updateSpectra);
  for(const id of ['series','clock-scale'])$(id).addEventListener('input',updateClock);
  updateSocieties();updateOrders();updateH();updateSpectra();updateClock();
})();
