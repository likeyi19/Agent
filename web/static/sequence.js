"use strict";

function sequenceField(key,select) {
  const field=node("label","sequence-control");
  field.append(label(node("span"),key),select);
  return field;
}

function sequencePages(start,size,total,render,overview=false) {
  const pages=node("div","sequence-pages");
  if (total<=size) return pages;
  const previous=action(overview?"sequence.previousOverview":"sequence.previous",()=>render(start-size));
  const next=action(overview?"sequence.nextOverview":"sequence.next",()=>render(start+size));
  previous.disabled=!start;
  next.disabled=start+size>=total;
  if (overview) pages.append(label(node("span"),"sequence.candidateOverview"));
  pages.append(previous,node("span","",(start+1)+"–"+Math.min(total,start+size)+" / "+total),next);
  return pages;
}

function sequenceLinks(chat,file) {
  const links=node("span","sequence-figure-links");
  const image=node("img");
  image.alt=file.name;
  image.src=fileUrl(chat,file)+"?preview=true";
  const link=label(node("a"),"sequence.downloadNativeAlignment");
  link.href=fileUrl(chat,file);
  link.download=file.name;
  links.append(inspectFigure(image,file.name,image.src),link);
  return [image,links];
}

// One position axis for all groups. Scores are never rescaled in the data.
function attributionFigure(groups,windows=[],selected=null) {
  const figure=node("figure","sequence-profile"), canvas=node("canvas");
  const caption=node("figcaption"), hover=node("span"), links=node("span","sequence-figure-links");
  const shared=groups.size>1;
  const title=selected?"sequence.attributionAndCandidateWindows":shared?"sequence.alignedAttribution":"sequence.attribution";
  const filename="attribution.png";
  const save=action("sequence.downloadPng",()=>{
    const link=node("a");
    link.download=filename; link.href=canvas.toDataURL(); link.click();
  });
  const inspect=action("web.inspect",()=>{
    const image=node("img");
    image.alt=word(title);
    image.src=canvas.toDataURL();
    inspectFigure(image,image.alt,image.src).click();
  });
  links.append(inspect,save);
  caption.append(label(node("strong"),title),hover,links);
  figure.append(caption,canvas);
  const valid=r=>r.score!=null && r.score!=="" && Number.isFinite(+r.score) &&
    !/^(false|0)$/i.test(r.represented) && !/^(false|0)$/i.test(r.selected);
  let limit=0, first=Infinity, last=-Infinity;
  const series=[];
  for (const [name,rows] of groups) {
    const points=new Map();
    for (const r of rows) {
      points.set(+r.position,r);
      first=Math.min(first,+r.position);
      last=Math.max(last,+r.position);
      if (valid(r)) limit=Math.max(limit,Math.abs(+r.score));
    }
    series.push({name,points});
  }
  // A standalone candidate table still has exact half-open window coordinates.
  if (!series.length) {
    first=Math.min(...windows.map(r=>+r.start));
    last=Math.max(...windows.map(r=>+r.end))-1;
  }
  const length=last-first+1, dx=1430/length;
  const x=pos=>130+(pos-first)*dx;
  const top=windows.length?60+windows.length*30:0;
  const height=380;
  canvas.width=1600; canvas.height=top+height*series.length+60;
  canvas.style.width="100%";
  const ctx=canvas.getContext("2d");
  ctx.fillStyle="#fff"; ctx.fillRect(0,0,canvas.width,canvas.height);
  ctx.font="21px system-ui";
  windows.forEach((r,i)=>{
    const y=25+i*30;
    const color=r.mode==="repressor"?"#b44e3a":"#087d78";
    ctx.fillStyle=r===selected?"#172e47":color;
    ctx.fillText(r.id,12,y+16,106);
    ctx.fillRect(x(r.start),y,Math.max(2,dx*(r.end-r.start)),18);
    if (r.aligned_start!=null && r.aligned_end!=null && r.Target_ID) {
      ctx.fillStyle="#1e3c5c";
      ctx.fillRect(x(r.aligned_start),y+19,Math.max(1,dx*(r.aligned_end-r.aligned_start)),5);
    }
    if (series.length) {
      ctx.fillStyle=r===selected?"#2563eb35":"#26799812";
      ctx.fillRect(x(r.start),top,dx*(r.end-r.start),height*series.length);
    }
  });
  series.forEach(({name,points},i)=>{
    const zero=top+height*i+190;
    ctx.fillStyle="#314859"; ctx.fillText(name,130,zero-155);
    ctx.fillStyle="#657483"; ctx.fillRect(130,zero,1430,1);
    for(const sign of [-1,0,1]) ctx.fillText((limit*sign).toPrecision(3),5,zero+8-132*sign,115);
    for(const [pos,r] of points) {
      if (valid(r)) {
        const h=132*r.score/(limit||1);
        ctx.fillStyle=h>0?"#087d78":"#bf5944";
        ctx.fillRect(x(pos),zero,Math.max(.7,dx*.9),-h);
      }
      ctx.fillStyle="#314859";
      if (dx>19) ctx.fillText(r.base,x(pos),zero+165);
    }
  });
  ctx.fillStyle="#314859";
  for(let pos=first;pos<=last;pos+=Math.ceil(length/12)) ctx.fillText(String(pos),x(pos),canvas.height-22);
  canvas.onpointermove=e=>{
    const rect=canvas.getBoundingClientRect();
    const pos=first+Math.floor(((e.clientX-rect.left)*1600/rect.width-130)/dx);
    const row=series[Math.floor(((e.clientY-rect.top)*canvas.height/rect.height-top)/height)];
    const r=row?.points.get(pos);
    hover.textContent=r?[row.name,r.position,r.base,valid(r)?r.score:"—",r.chrom,r.genomic_position].filter(v=>v!=null).join(" · "):"";
  };
  canvas.onpointerleave=()=>{hover.textContent="";};
  if (series.length) figure.append(label(node("p","muted small"),shared?"sequence.sharedScale":"sequence.individualScale"));
  return figure;
}

function sequenceMatches(chat,rows,images) {
  const panel=node("div","sequence-matches");
  if (!rows.length) return label(node("p"),"sequence.noMatches");
  function page(offset) {
    const preview=node("div","sequence-alignment"), wrap=node("div","sequence-match-table"),table=node("table");
    const header=table.createTHead().insertRow(), body=table.createTBody();
    for (const key of ["sequence.tfAndAccession","sequence.pValue","sequence.eValue","sequence.qValue","sequence.overlap"])
      header.append(label(node("th"),key));
    for (const row of rows.slice(offset,offset+8)) {
      const tr=body.insertRow(), button=node("button","sequence-match-button",
        [row.Target_alt_ID,row.Target_ID].filter(Boolean).join(" · "));
      button.type="button";
      button.onclick=()=>{
        for (const b of body.querySelectorAll("button")) b.setAttribute("aria-pressed",String(b===button));
        preview.replaceChildren(node("strong","",button.textContent));
        if (row.aligned_start!=null && row.aligned_end!=null) {
          const segment=(row.sequence||"").slice(row.aligned_start-row.start,row.aligned_end-row.start);
          const genome=row.genomic_aligned_start==null?"":" · "+row.chrom+":["+row.genomic_aligned_start+", "+row.genomic_aligned_end+")";
          preview.append(local(node("p"),lang=>uiMessage(lang,"sequence.alignedSequenceSegment")+
            " ["+row.aligned_start+", "+row.aligned_end+") · "+segment+genome));
        }
        preview.append(local(node("p"),lang=>uiMessage(lang,"sequence.tomtomOrientation")+" "+row.Orientation+
          " · "+uiMessage(lang,"sequence.optimalOffset")+" "+row.Optimal_offset+" · Q "+row["q-value"]));
        const name="align_"+row.Query_ID+"_0_"+row.Orientation+row.Target_ID+".png";
        const matches=images.filter(f=>f.name===name);
        if (matches.length===1) preview.append(...sequenceLinks(chat,matches[0]));
      };
      tr.insertCell().append(button);
      for (const key of ["p-value","E-value","q-value","Overlap"]) tr.insertCell().textContent=row[key]??"—";
    }
    wrap.append(table);
    panel.replaceChildren(preview,wrap,sequencePages(offset,8,rows.length,page));
    body.querySelector("button").click();
  }
  page(0);
  return panel;
}

function motifTable(chat,rows,profile,images,matched) {
  const root=node("div"), candidates=new Map();
  for (const r of rows) {
    if (!candidates.has(r.id)) candidates.set(r.id,{row:r,hits:[]});
    if (r.Target_ID) candidates.get(r.id).hits.push(r);
  }
  const items=[...candidates.values()];
  function page(offset) {
    const batch=items.slice(offset,offset+16);
    const overview=node("div"), select=node("select"), detail=node("div");
    for (const {row,hits} of batch) select.append(local(new Option("",row.id),lang=>
      row.id+" · "+uiMessage(lang,row.mode==="activator"?"sequence.positive":"sequence.negative")+
      (matched?" · "+hits.length+" "+uiMessage(lang,"sequence.reportedMatches"):"")));
    select.onchange=()=>{
      const {row,hits}=candidates.get(select.value);
      overview.replaceChildren(attributionFigure(profile,batch.map(b=>b.row),row));
      const location=row.genomic_peak==null?"":" · "+row.chrom+":"+row.genomic_peak;
      detail.replaceChildren(local(node("p","sequence-candidate-description"),lang=>uiMessage(lang,"sequence.window")+
        " ["+row.start+", "+row.end+")"+location+" · "+row.query+" · "+row.score));
      if (matched) detail.append(sequenceMatches(chat,hits,images));
    };
    root.replaceChildren(overview,sequencePages(offset,16,items.length,page,true));
    if (matched) root.append(label(node("p","muted small"),"sequence.rowsReportMotifSimilarityPEAndQ"));
    root.append(sequenceField("sequence.candidateWindow",select),detail);
    select.onchange();
  }
  page(0);
  return root;
}

function sequenceGallery(chat,files) {
  const root=node("section","sequence-results"), controls=node("div","sequence-controls");
  const tabs=node("div","sequence-tabs"), content=node("div","sequence-content");
  const dna=node("select"), group=node("select");
  controls.append(sequenceField("sequence.dnaRecord",dna),sequenceField("sequence.cellGroup",group));
  root.append(label(node("h3"),"sequence.regulatorySequenceResults"),controls,tabs,content);
  const indexes=new Map(), sets=new Map();
  const url=file=>fileUrl(chat,file)+"/sequence";
  const all=new Map(chat.objects.map(o=>[o.id,o]));
  const linked=f=>(f.related||[]).map(id=>all.get(id)).filter(Boolean);
  const sources=new Set([...files,...files.flatMap(linked).filter(f=>f.sequence)]);
  for (const file of sources) {
    const key=file.series||file.id;
    if (!sets.has(key)) sets.set(key,[]);
    sets.get(key).push(file);
  }
  let current,epoch=0;
  function choices(select,values,shared=false) {
    const keep=select.value;
    select.replaceChildren(...[...new Set(values)].map(s=>new Option(s,s)));
    if (shared && select.length>1) select.prepend(label(new Option("",""),"sequence.alignedGroups"));
    if (values.includes(keep) || shared && !keep && select.length>1) select.value=keep;
  }
  async function read(file,target) {
    const search=new URLSearchParams({dna:dna.value});
    if (target) search.set("target",target);
    return api(url(file)+"?"+search);
  }
  async function refresh(batch=current,reset=false) {
    current=batch;
    const id=++epoch, file=batch[0], attribution=file.sequence==="attribution";
    content.replaceChildren(label(node("p","muted small"),"sequence.loadingAcceptedSequenceResults"));
    try {
      await Promise.all(batch.map(async f=>{
        if (!indexes.has(f)) indexes.set(f,await api(url(f)));
      }));
      if (id!==epoch) return;
      const pairs=batch.flatMap(f=>indexes.get(f));
      if (reset) choices(dna,pairs.map(r=>r[0]));
      choices(group,pairs.filter(r=>r[0]===dna.value).map(r=>r[1]),attribution);
      if (!pairs.length) {content.replaceChildren(label(node("p"),"sequence.noPeaks"));return;}
      if (attribution) {
        const chosen=batch.filter(f=>indexes.get(f).some(([d,g])=>d===dna.value && (!group.value||group.value===g)));
        const rows=await Promise.all(chosen.map(f=>read(f,group.value)));
        if (id!==epoch) return;
        const groups=new Map();
        for (const list of rows) for (const r of list) {
          if (!groups.has(r.target)) groups.set(r.target,[]);
          groups.get(r.target).push(r);
        }
        content.replaceChildren(groups.size?attributionFigure(groups):label(node("p"),"sequence.missingDetail"));
      } else {
        const related=linked(file), profiles=related.filter(f=>f.sequence==="attribution");
        const [rows,...tracks]=await Promise.all([file,...profiles].map(f=>read(f,group.value)));
        if (id!==epoch) return;
        const matching=tracks.filter(t=>t.length);
        const profile=matching.length===1?new Map([[group.value,matching[0]]]):new Map();
        content.replaceChildren(rows.length?motifTable(chat,rows,profile,related,file.sequence==="matches"):label(node("p"),"sequence.noPeaks"));
      }
    } catch(error) {if(id===epoch) content.replaceChildren(node("p","turn-error",error.message));}
  }
  for (const batch of [...sets.values()].sort((a,b)=>Number(b[0].sequence==="attribution")-Number(a[0].sequence==="attribution"))) {
    const file=batch[0];
    const key=file.sequence==="attribution"?"sequence.attribution":file.sequence==="matches"?"sequence.motifMatches":"sequence.candidateWindow";
    const tab=action(key,()=>{
      for(const button of tabs.children) button.setAttribute("aria-pressed",String(tab===button));
      refresh(batch,true);
    },"secondary");
    if ([...sets.values()].some(b=>b!==batch && b[0].sequence===file.sequence))
      local(tab,lang=>uiMessage(lang,key)+" · "+fileName(chat,file,lang));
    tabs.append(tab);
  }
  dna.onchange=group.onchange=()=>refresh();
  tabs.lastElementChild.click();
  return root;
}
