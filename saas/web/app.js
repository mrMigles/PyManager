"use strict";
const $ = id => document.getElementById(id);
const esc = value => String(value ?? "").replace(/[&<>"']/g, c =>
  ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
const time = ts => new Date(ts*1000).toLocaleTimeString([], {hour:"2-digit",minute:"2-digit",hour12:false});
const date = ts => new Date(ts*1000).toLocaleString();
const duration = s => s < 60 ? Math.max(0,Math.floor(s))+"s" : Math.floor(s/3600)+"h "+Math.floor(s%3600/60)+"m";
const fmt = (n, decimals=0) => n == null ? "—" : Number(n.toFixed(decimals)).toLocaleString();
const mib = n => n == null ? null : n/1048576;
// apiKey is only set when a pasted API token is used; browser sign-in uses an HttpOnly cookie.
let apiKey="", data, worker, page="Overview", selected="", range=30, query="", filter="";
let logs="", logState="", follow=true, versions=[], envVars=null;
let generation=0, pending=false, editing="", settings=false, files={}, toastTimer, envName="";
let layout="", sections=Object.create(null), pointerDown=false, deferred=false;
const working=new Set();
// Values that change on every refresh are written as text into stable placeholders,
// so the surrounding markup (and its buttons) stays the same between refreshes.
let live=Object.create(null);
const L=(key,value)=>{live[key]=value;return `<span data-live="${esc(key)}"></span>`};
const paths = {
  Overview:"M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  Applications:"M3 7l9-5 9 5v10l-9 5-9-5z M3 7l9 5 9-5M12 12v10",
  Monitoring:"M2 12h5l3-9 4 18 3-9h5",
  Plans:"M2 5h20v14H2zM2 10h20M6 15h4",
  Worker:"M3 3h18v7H3z M3 14h18v7H3z M6 6h2M6 17h2"
};
function button(action,title,id="",cls="",disabled=false){
  const busy=working.has(action+":"+id);
  return `<button type="button" class="${cls}${busy?" busy":""}" data-action="${esc(action)}" data-id="${esc(id)}" ${disabled||busy?"disabled":""}>${title}</button>`;
}
function badge(state){
  const color=["running","healthy","current"].includes(state)?"good":
    ["failed","interrupted","quota","degraded","suspended","exited"].includes(state)?"bad":
    ["starting","stopping","queued"].includes(state)?"warn":"";
  return `<span class="badge ${color}">${esc(String(state).replaceAll("_"," "))}</span>`;
}
function toast(text){
  clearTimeout(toastTimer);
  $("toast").textContent=text;
  $("toast").hidden=false;
  toastTimer=setTimeout(()=>$("toast").hidden=true,5000);
}
function showLogin(message=""){
  generation++;
  apiKey=""; data=worker=envVars=null; query=filter=selected=logs=logState=layout=""; page="Overview";
  sections=Object.create(null);
  for(const d of ["editor","envEditor"]) if($(d).open) $(d).close();
  $("auth").reset();
  for(const id of ["nav","account","content","sync","health"]) $(id).replaceChildren();
  $("toast").hidden=$("shell").hidden=true;
  $("login").hidden=false; $("boot").hidden=true;
  $("authError").textContent=message;
}
async function api(path,method="GET",body){
  const headers={"X-PyManager":"1"};
  if(apiKey) headers.Authorization="Bearer "+apiKey;
  if(body!==undefined) headers["Content-Type"]="application/json";
  const current=generation;
  let response;
  try{
    response=await fetch("/v1/"+path,{method,headers,body:body===undefined?undefined:JSON.stringify(body),
      credentials:"same-origin",cache:"no-store",redirect:"error",signal:AbortSignal.timeout(90000)});
  }catch(error){throw Error(error.name==="TimeoutError"?"The server did not answer in time.":"Network error. Check the connection.")}
  let result={};
  try{result=await response.json()}catch{result={error:"Server error "+response.status}}
  if(current!==generation) throw Error("Session changed");
  if(!response.ok){
    if(response.status===401 && path!=="session") showLogin(result.error);
    throw Error(result.error||"Request failed");
  }
  return result;
}
async function enter(){
  data=await api("dashboard");
  $("login").hidden=$("boot").hidden=true; $("shell").hidden=false;
  layout=""; render(); refresh();
}
async function signIn(ticket){
  try{
    if(ticket) await api("session","POST",{ticket});
    else {apiKey=$("token").value.trim(); $("token").value="";}
    await enter();
  }catch(error){showLogin(error.message)}
}
$("auth").onsubmit=e=>{e.preventDefault();signIn()};

async function refresh(){
  if(!data) return;
  if(pending){pending="again";return}
  const current=generation, key=selected;
  pending=true;
  try{
    const next=await api("dashboard");
    let nextWorker=null;
    if(page==="Worker" && next.operator) nextWorker=await api("worker");
    let nextLogs=logs, nextState=logState, nextVersions=versions, nextEnv=envVars;
    const app=key && next.apps.find(a=>a.id===key);
    if(app){
      const loads=[];
      if(app.kind!=="docker") loads.push(api("apps/"+key+"/revisions").then(v=>nextVersions=v,()=>nextVersions=[]));
      loads.push(api("apps/"+key+"/env").then(v=>nextEnv=v,()=>nextEnv=[]));
      if(follow){
        if(["running","exited"].includes(app.state)){
          loads.push(api("apps/"+key+"/logs?tail=300").then(r=>{nextLogs=r.logs||"";nextState=""},
            e=>{nextState=e.message}));
        } else nextState=["starting","queued"].includes(app.state)?"The app is starting. Logs appear once the container runs.":
          "No container right now. Press Start; logs stay visible after a crash or a normal exit.";
      }
      await Promise.all(loads);
    }
    if(current!==generation) return;
    data=next; worker=nextWorker;
    if(key===selected){logs=nextLogs;logState=nextState;versions=nextVersions;envVars=nextEnv}
    if(key && !app){selected="";toast("The application no longer exists.")}
    render();
  }catch(error){
    if(data && current===generation){$("health").innerHTML=badge("degraded");$("sync").textContent="Stale data";toast(error.message)}
  }finally{const again=pending==="again";pending=false;if(again)refresh()}
}
function heading(title,subtitle,actions=""){
  return `<div class="split heading"><div><h1>${esc(title)}</h1><p>${esc(subtitle)}</p></div>${actions}</div>`;
}
function kpi(title,value,caption,percent){
  return `<div class="card kpi"><h3>${esc(title)}</h3><strong>${esc(value)}</strong>${percent==null?"":`<progress max="100" value="${Math.min(100,Math.max(0,percent))}" aria-label="${esc(title)}"></progress>`}<small>${esc(caption)}</small></div>`;
}
function historyFor(apps){
  const ids=new Set(apps.map(a=>a.id));
  return data.history.map(([ts,values])=>{
    const rows=Object.entries(values).filter(([id])=>ids.has(id)).map(([,v])=>v);
    const sum=k=>rows.length && rows.every(v=>v[k]!=null)?rows.reduce((n,v)=>n+v[k],0):null;
    return [ts,sum("cpu_cores"),mib(sum("memory_bytes")),sum("pids")];
  });
}
function recent(apps){
  const last=historyFor(apps).at(-1);
  return last && last[0]>data.now-90 && apps.every(a=>a.started<=last[0]) ? last : [];
}
function chart(title,unit,rows,col,color){
  const begin=data.now-range*60;
  const points=rows.filter(r=>r[0]>=begin);
  const values=points.map(r=>r[col]).filter(n=>n!=null);
  const peak=Math.max(0,...values), max=peak || 1;
  const digits=unit==="cores"?3:1;
  let svg="",prev=null;
  for(let i=0;i<4;i++){
    const y=12+i*43;
    svg+=`<path d="M56 ${y}H488" stroke="#e1e8f1" stroke-dasharray="4 4"/><text x="0" y="${y+4}">${fmt(max*(3-i)/3,digits)}</text>`;
  }
  for(const row of points){
    const val=row[col];
    if(val==null){prev=null;continue}
    const x=56+432*(row[0]-begin)/(range*60), y=141-129*val/max;
    if(prev && row[0]-prev.t<90){
      svg+=`<path d="M${prev.x} 141V${prev.y}L${x} ${y}V141Z" fill="${color}" opacity=".09"/><path d="M${prev.x} ${prev.y}L${x} ${y}" stroke="${color}" stroke-width="2.3" stroke-linecap="round"/>`;
    }
    svg+=`<circle cx="${x}" cy="${y}" r="2.6" fill="${color}"><title>${time(row[0])} · ${fmt(val,digits)} ${unit}</title></circle>`;
    prev={x,y,t:row[0]};
  }
  for(let i=0;i<=4;i++)svg+=`<text x="${56+i*108}" y="167" text-anchor="${i===4?"end":"middle"}">${time(begin+i*range*15)}</text>`;
  const graph=values.length?`<svg role="img" aria-label="${title} in ${unit}" viewBox="0 0 500 174">${svg}</svg>`:
    '<div class="empty">No samples in this interval</div>';
  return `<section class="card chart"><div class="split"><h3>${title} · ${unit}</h3><small>Peak ${values.length?fmt(peak,digits):"—"}</small></div>${graph}</section>`;
}
function rangeBar(){
  return `<div class="split toolbar"><h2>Resource usage</h2><div class="tabs">${[15,30,60,120].map(n=>button("range",n<60?n+"m":n/60+"h",n,n===range?"active":"")).join("")}</div></div>`;
}
function charts(rows,extra=false){
  return `<div class="pair">${chart("CPU","cores",rows,1,"#315ded")}${chart("Memory","MiB",rows,2,"#009e87")}
    ${extra?chart("Processes","PIDs",rows,3,"#8157cd")+`<div class="card"><h2>Sample coverage</h2><div class="details"><p>${rows.filter(r=>r[0]>=data.now-range*60&&r[1]!=null).length} CPU samples in this interval</p><p>Collected approximately every 20 seconds. Missing readings leave gaps. History clears when the controller restarts.</p></div></div>`:""}</div>`;
}
function lifecycle(a){
  return a.started?button("stop","Stop",a.id)+button("restart","Restart",a.id):button("start","Start",a.id,"primary");
}
function table(apps){
  const rows=apps.map(a=>{
    const [,cpu,ram]=a.state==="running"?recent([a]):[];
    return `<tr><td>${button("open",esc(a.name),a.id,"link")}<small>${esc(a.image||a.kind)}${a.git?" · Git":""}${a.postgres?" · PostgreSQL":""}</small></td>
      <td>${badge(a.state)}</td><td>${L("cpu-"+a.id,fmt(cpu,3))}</td><td>${L("ram-"+a.id,fmt(ram,1))}</td><td>${L("up-"+a.id,a.started?duration(data.now-a.started):"—")}</td>
      <td><div class="bar end">${lifecycle(a)}${button("open","Manage",a.id)}</div></td></tr>`;
  }).join("");
  return `<section class="card table"><div class="split"><h2>Applications</h2><small>${apps.length} shown</small></div>${rows?`<div class="scroll"><table><thead><tr><th>Name / runtime</th><th>Status</th><th>CPU cores</th><th>RAM MiB</th><th>Uptime</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>`:
    `<div class="empty"><h3>${data.apps.length?"No matching applications":"Your workspace is empty"}</h3>${data.apps.length?"Try a different search.":"Create a Python, npm or Docker application to start monitoring."}</div>`}</section>`;
}
function envSection(app){
  if(envVars==null) return `<section class="card"><h2>Environment</h2><p>Loading…</p></section>`;
  const rows=envVars.map(v=>`<tr><td><code>${esc(v.name)}</code>${v.secret?' <small class="tag">secret</small>':""}</td>
    <td class="value">${v.auto?"<small>auto · PostgreSQL</small>":v.set?`<code>${esc(v.value)}</code>`:'<small class="missing">not set</small>'}</td>
    <td><div class="bar end">${button("envedit",v.set?"Edit":"Set",v.name)}${v.set?button("envdel","Remove",v.name,"danger"):""}</div></td></tr>`).join("");
  return `<section class="card table"><div class="split"><div><h2>Environment</h2><small>Variables the app stores or reads in its source. Saving restarts a running app.</small></div>${button("envedit","＋ Add variable","")}</div>
    ${rows?`<div class="scroll"><table><tbody>${rows}</tbody></table></div>`:'<div class="empty">No variables set or detected in the source.</div>'}</section>`;
}
function logSection(){
  return `<section class="card"><div class="split"><h2>Container logs</h2><div class="bar">${button("follow",follow?"Pause":"Resume")}${button("logrefresh","Refresh")}${button("download","Download")}${button("copy","Copy")}</div></div>
    <p id="logState" class="muted"></p><pre id="log" tabindex="0" aria-label="Container logs"></pre></section>`;
}
function details(app){
  const a=data.account, [,cpu,ram,pids]=app.started?recent([app]):[];
  const stopped=!app.started&&app.state!=="stopping";
  const controls=`<div class="bar">${lifecycle(app)}${app.kind!=="docker"?button("edit","Update source",app.id):""}${stopped?button("settings","Settings",app.id):""}${app.git?button("sync","Sync from Git",app.id):""}${button("delete","Delete",app.id,"danger")}</div>`;
  const git=app.git?`<small>Git · ${esc(app.git.url)}${app.git.branch?" @ "+esc(app.git.branch):""}${app.git.path?" /"+esc(app.git.path):""}</small>`:"";
  const history=versions.length?`<section class="card"><div class="split"><h2>Versions</h2><small>Switching keeps files the app wrote in /app</small></div>
    <div class="scroll"><table><tbody>${versions.map(v=>`<tr><td>${date(v.created)}</td><td>${esc(v.note||"")}</td><td><small>${esc(v.revision.slice(0,8))}</small></td>
    <td>${v.current?badge("current"):button("rollback","Switch",app.id+":"+v.revision)}</td></tr>`).join("")}</tbody></table></div></section>`:"";
  return [
    ["head",button("nav","← Applications","Applications","back")+heading(app.name,(app.entry||app.kind)+"  /  "+app.id,controls)+
      `<div class="card split details"><div>${badge(app.state)} ${app.url?`<a href="${esc(app.url)}" target="_blank" rel="noopener noreferrer">${esc(app.url)} ↗</a>`:"Private network"}</div>
      ${git}<small>PostgreSQL · ${app.postgres?"on":"off"}</small></div>`],
    ["kpis",`<div class="grid">${kpi("Uptime",app.started?duration(data.now-app.started):"—",app.started?date(app.started):"Inactive")}
      ${kpi("CPU cores",fmt(cpu,3),a.cpu+" core limit",cpu==null?null:cpu/a.cpu*100)}
      ${kpi("Memory · MiB",fmt(ram,1),a.memory_mib+" MiB limit",ram==null?null:ram/a.memory_mib*100)}
      ${kpi("Processes",fmt(pids),"96 PID limit",pids==null?null:pids/96*100)}</div>`],
    ["logs",logSection()],
    ["env",envSection(app)],
    ["range",rangeBar()],["charts",charts(historyFor([app]))],
    ["versions",history]];
}
function workerView(){
  if(!worker)return [["worker",'<p>Loading worker…</p>']];
  const w=worker, rows=w.history.map(([t,total,ok,cpu,ram])=>[t,ok===total?cpu:null,ok===total?mib(ram):null]);
  return [["worker",heading("Worker health","All tenants · aggregate readings only")+
   `<div class="grid">${kpi("Accounts",w.users,"Registered users")}
   ${kpi("Active containers",w.active+" / "+w.capacity,"Worker capacity",100*w.active/w.capacity)}
   ${kpi("Failed checks",w.failures,"Since controller start")}
   ${kpi("Prometheus",w.metrics?"Enabled":"Off","Metrics endpoint")}</div>
   <div class="card"><div class="split"><h2>Reconciliation</h2>${badge(data.healthy?"healthy":"degraded")}</div>
   <p>Last success · ${w.last_ok?date(w.last_ok):"Pending"}</p><div class="bar">${Object.entries(w.states).map(([state,n])=>badge(state+" · "+n)).join("")}</div></div>`],
   ["range",rangeBar()],["charts",charts(rows)+`<div class="pair">${chart("Sampling","containers",w.history,2,"#8157cd")}${chart("Running","containers",w.history,1,"#2854db")}</div>`]];
}
function plans(){
  const a=data.account;
  return [["plans",heading("Plans & billing","Current plan · "+a.tier+(a.expires && a.tier!=="full"?" · Expires "+date(a.expires):""))+
    `<div class="plans">${Object.entries(data.plans).map(([name,p])=>`<div class="card ${a.tier===name?"current":""}"><h2>${esc(name.toUpperCase())}</h2>
    <div class="price">${p.stars?p.stars+" Stars":"Free"}</div><small>${p.stars?"30 days · manual renewal":"Resets at 00:00 UTC"}</small>
    <p>${p.slots} app slot${p.slots===1?"":"s"}</p><p>${p.cpu} CPU · ${p.memory_mib} MiB per app</p><p>${p.seconds?duration(p.seconds)+" daily":"No daily timer"}</p>
    ${a.tier===name?"<b>Current plan</b>":""}</div>`).join("")}</div>
    <section class="card"><h2>Telegram Stars</h2><p>${a.tier==="full"?"Your account has a full-access grant.":!data.sales?"Sales are disabled.":"Send /plans in Telegram to purchase or renew a pass. Changing tiers stops running containers. Restart them to apply new limits."}</p>
    ${/^[a-zA-Z0-9_]+$/.test(data.bot)?`<a class="button" target="_blank" rel="noopener noreferrer" href="https://t.me/${data.bot}?start=plans">Open Telegram ↗</a>`:""} <small>Payment help · /paysupport</small></section>`]];
}
function filtered(){
  return data.apps.filter(a=>(!filter||a.state===filter)&&[a.name,a.kind,a.image||""].join(" ").toLowerCase().includes(query.toLowerCase()));
}
function view(){
  const a=data.account, apps=data.apps, active=apps.filter(x=>x.state==="running");
  const current=apps.find(x=>x.id===selected);
  if(current)return details(current);
  if(page==="Worker" && data.operator)return workerView();
  if(page==="Plans")return plans();
  const add=apps.length<a.slots?button("new","＋ New application","","primary"):button("nav","View plans","Plans");
  if(page==="Applications")return [
    ["head",heading("Applications",apps.length+" of "+a.slots+" slots used",add)],
    ["filters",`<div class="filters"><input id="query" aria-label="Search apps" placeholder="Search name or runtime">
     <select id="filter" aria-label="Filter by state"><option value="">All states</option>${["running","stopped","exited","failed","imported","queued"].map(s=>`<option>${s}</option>`).join("")}</select></div>`],
    ["results",table(filtered())]];
  const [,cpu,ram]=recent(active);
  const notices=[];
  if(!data.healthy)notices.push("Controller checks are overdue. Resource readings may be stale.");
  if(a.remaining_seconds===0)notices.push("Daily allowance exhausted. Start again after midnight UTC.");
  const issues=apps.filter(x=>["failed","interrupted","quota","plan_changed","exited"].includes(x.state));
  if(issues.length)notices.push("Review inactive applications · "+issues.map(x=>x.name).join(", "));
  const monitoring=page==="Monitoring";
  return [
    ["head",heading(page,monitoring?"Recent usage across your applications":"Your workspace · "+(data.egress?"Outbound access enabled":"Outbound access disabled"),monitoring?"":add)+
      notices.map(n=>`<div class="warning">${esc(n)}</div>`).join("")],
    ["kpis",`<div class="grid">${kpi("Running apps",active.length+" / "+a.slots,apps.length+" saved",100*active.length/a.slots)}
    ${kpi("Daily time left",a.seconds?duration(a.remaining_seconds):"Unlimited",a.seconds?"Resets at 00:00 UTC":"No daily limit",a.seconds?100*a.remaining_seconds/a.seconds:null)}
    ${kpi("CPU · cores",fmt(cpu,3),a.cpu+" per app",cpu==null?null:100*cpu/(a.cpu*active.length))}
    ${kpi("Memory · MiB",fmt(ram,1),a.memory_mib+" per app",ram==null?null:100*ram/(a.memory_mib*active.length))}</div>`],
    ["range",monitoring||apps.length?rangeBar():""],["charts",monitoring||apps.length?charts(historyFor(apps),monitoring):""],
    ["table",table(apps)]];
}
function paintLive(){
  for(const el of document.querySelectorAll("[data-live]")){
    const value=live[el.dataset.live] ?? "";
    if(el.textContent!==value)el.textContent=value;
  }
}
function selectingIn(element){
  const sel=getSelection();
  return sel && !sel.isCollapsed && element.contains(sel.anchorNode);
}
function paintLogs(){
  const pre=$("log");
  if(!pre)return;
  $("logState").textContent=logState;
  $("logState").hidden=!logState;
  const text=logs||(logState?"":"No output yet.");
  if(pre.textContent===text||selectingIn(pre))return;
  const stick=pre.scrollHeight-pre.clientHeight-pre.scrollTop<24;
  pre.textContent=text;
  if(stick)pre.scrollTop=pre.scrollHeight;
}
// Replace only sections whose markup changed, so a periodic refresh never swaps a button
// out from under the pointer, resets a scroll position or drops a text selection.
function render(){
  if(!data)return;
  if(pointerDown){deferred=true;return}
  deferred=false; live=Object.create(null);
  const nav=Object.entries(paths).filter(([k])=>k!=="Worker"||data.operator)
    .map(([k,path])=>button("nav",`<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"><path d="${path}"/></svg>${k}`,k,page===k&&!selected?"selected":"")).join("");
  if($("nav").innerHTML!==nav)$("nav").innerHTML=nav;
  $("health").innerHTML=badge(data.healthy?"healthy":"degraded");
  $("sync").textContent="Updated "+time(data.now);
  const account=`<b>${esc(data.account.tier)} plan</b><small>Telegram · ${esc(data.account.uid)}</small>`;
  if($("account").innerHTML!==account)$("account").innerHTML=account;
  const parts=view(), key=page+"|"+selected+"|"+parts.map(([id])=>id).join(",");
  if(key!==layout){
    layout=key; sections=Object.create(null);
    $("content").innerHTML=parts.map(([id])=>`<div id="part-${id}"></div>`).join("");
  }
  for(const [id,html] of parts){
    if(sections[id]===html)continue;
    sections[id]=html;
    $("part-"+id).innerHTML=html;
    if(id==="filters"){$("query").value=query;$("filter").value=filter}
  }
  paintLive();
  paintLogs();
}
document.addEventListener("pointerdown",()=>{pointerDown=true});
document.addEventListener("pointerup",()=>{pointerDown=false;if(deferred)setTimeout(render)});
document.addEventListener("pointercancel",()=>{pointerDown=false;if(deferred)setTimeout(render)});
function resetForm(){
  $("project").reset(); files=Object.create(null);editing="";
  $("validation").textContent=$("manifest").textContent="";
  $("source").value=""; $("env").value="";
}
function runtime(){
  const kind=$("kind").value, git=$("origin").value==="git";
  $("catalog").hidden=kind!=="docker"; $("originBox").hidden=kind==="docker";
  $("sources").hidden=kind==="docker"||git; $("gitBox").hidden=kind==="docker"||!git;
  $("entryBox").hidden=kind!=="python"||!git;
  const current=editing&&!settings?data.apps.find(a=>a.id===editing):null;
  $("sourceLabel").textContent=kind==="npm"?"package.json":(current?.kind==="python"&&current.entry)||"main.py";
  $("keepBox").hidden=!current||git;
  $("source").value=kind==="npm"?'{"name":"demo","version":"1.0.0","scripts":{"start":"node index.js"}}':'print("Hello from PyManager")';
  files=Object.create(null); $("manifest").textContent="";
  $("files").value=$("folder").value="";
}
function editor(app,patch=false){
  resetForm();
  settings=patch;
  editing=app?.id||"";
  $("editorTitle").textContent=editing?"Replace application":"New application";
  $("name").value=app?.name||"";
  $("kind").value=app?.kind||"python";
  $("image").innerHTML=data.images.map(x=>`<option>${esc(x)}</option>`).join("");
  if(app?.image)$("image").value=app.image;
  $("port").value=app?.port||""; $("port").disabled=!data.public;
  $("pg").checked=!!app?.postgres; $("origin").value=app?.git?"git":"files";
  $("gitUrl").value=app?.git?app.git.url+(app.git.branch?"/tree/"+app.git.branch+(app.git.path?"/"+app.git.path:""):""):"";
  $("entry").value=app?.entry&&app.entry!=="main.py"?app.entry:"";
  $("save").textContent=editing?"Save new version":"Create application";
  $("notice").textContent=(editing?"Saved as a new version (see Versions). Name, environment, database, port and /app data are kept"+(app.started?"; the running app restarts. ":". "):"")+
    (data.public?"A port makes this app public. ":"Public URLs are disabled. ")+(data.egress?"":"Offline runtime. Dependencies cannot be downloaded.");
  runtime();
  if(editing){
    $("editorTitle").textContent="Update source · "+app.name;
    $("source").value="";
  }
  for(const o of $("kind").options)o.disabled=!!editing&&!settings&&o.value==="docker";
  $("name").disabled=!!editing&&!settings;
  $("kind").parentElement.hidden=settings;
  $("envBox").hidden=!!editing&&!settings;
  $("pgBox").hidden=$("portBox").hidden=!!editing&&!settings;
  $("keepBox").hidden=!editing||settings||$("origin").value==="git";
  if(settings){
    $("editorTitle").textContent="Application settings";
    $("catalog").hidden=$("sources").hidden=$("originBox").hidden=$("entryBox").hidden=true;
    $("gitBox").hidden=!app.git;
    $("save").textContent="Save settings";
    $("notice").textContent="Stored keys: "+(app.env_keys.join(", ")||"none")+
      ". Leave keys unlisted to keep their values. Use KEY=value to update or -KEY to remove. Variables can also be edited in the Environment section while the app runs. A configured port is public.";
  }
  $("editor").showModal();
}
$("kind").onchange=$("origin").onchange=runtime;
$("editor").onclose=resetForm;
async function readFiles(event){
  const list=Array.from(event.target.files), next=Object.create(null);
  $("save").disabled=true;
  try{
    if(!list.length)return;
    if(list.length>128 || list.reduce((n,f)=>n+f.size,0)>524288)throw Error("Choose up to 128 files totaling 512 KiB.");
    for(const file of list){
      const path=file.webkitRelativePath?file.webkitRelativePath.split("/").slice(1).join("/"):file.name;
      if(/(^|\/)(\.env($|\.)|\.git\/|node_modules\/)/.test(path))throw Error("Remove .env, .git and node_modules before uploading.");
      if(path in next) throw Error("Duplicate file: "+path);
      next[path]=new TextDecoder("utf-8",{fatal:true}).decode(await file.arrayBuffer());
    }
    const entry=$("sourceLabel").textContent;
    if(list.length===1 && entry==="main.py" && list[0].name.endsWith(".py") && !(entry in next)){
      next[entry]=next[list[0].name]; delete next[list[0].name];
    }
    if(entry in next)$("source").value=next[entry];
    files=next;
    $("manifest").textContent=Object.keys(next).join(", ");
    $("validation").textContent="";
  }catch(e){$("validation").textContent=e.message}
  finally{$("save").disabled=false}
}
$("files").onchange=$("folder").onchange=readFiles;
$("project").onsubmit=async event=>{
  event.preventDefault();
  if($("save").disabled)return;
  const spec={name:$("name").value,kind:$("kind").value,env:Object.create(null)};
  $("save").disabled=true;
  try{
    for(const line of $("env").value.split("\n").filter(Boolean)){
      if(settings && /^-[A-Za-z_][A-Za-z_0-9]*$/.test(line)){
        if(line.slice(1) in spec.env)throw Error("Duplicate environment key.");
        spec.env[line.slice(1)]=null;
        continue;
      }
      const i=line.indexOf("="), key=line.slice(0,i);
      if(i<1 || key in spec.env) throw Error("Each variable needs a unique KEY=value.");
      spec.env[key]=line.slice(i+1);
    }
    if($("port").value)spec.port=Number($("port").value);
    if($("pg").checked)spec.postgres=true;
    if(settings){
      delete spec.kind;
      spec.port=spec.port||null;
      spec.postgres=$("pg").checked;
      if(!$("gitBox").hidden)spec.git={url:$("gitUrl").value.trim()};
    }else if(spec.kind==="docker"){
      if(!$("image").value)throw Error("No approved image selected.");
      spec.image=$("image").value;
    }else if($("origin").value==="git"){
      spec.git={url:$("gitUrl").value.trim()};
      if(spec.kind==="python"&&$("entry").value.trim())spec.entry=$("entry").value.trim();
    }else{
      const updating=editing&&!settings;
      if(!$("source").value.trim()&&!updating)throw Error("Provide the project entry file.");
      spec.files={...files,...($("source").value.trim()?{[$("sourceLabel").textContent]:$("source").value}:{})};
      if(spec.kind==="npm"&&"package.json" in spec.files)JSON.parse(spec.files["package.json"]);
    }
    let saved;
    if(editing && !settings){
      const keep=!$("keepBox").hidden&&$("keep").checked, body={kind:spec.kind};
      if(spec.git){body.git=spec.git;if(spec.entry)body.entry=spec.entry}
      else{
        body.files=keep?{...files,...($("source").value.trim()?{[$("sourceLabel").textContent]:$("source").value}:{})}:spec.files;
        if(!Object.keys(body.files).length)throw Error("Provide code or files.");
        body.overlay=keep;
        if(spec.kind==="python"&&$("sourceLabel").textContent in body.files)body.entry=$("sourceLabel").textContent;
      }
      if(!keep&&!body.git&&!confirm("Replace all files of this app? The current version stays in Versions."))return;
      saved=await api("apps/"+editing+"/source","PUT",body);
    }else saved=await api(editing?"apps/"+editing:"apps",settings?"PATCH":"POST",spec);
    $("editor").close();selected=saved.id;page="Applications";logs=logState="";follow=true;envVars=null;
    await refresh();toast(settings?"Settings saved.":editing?"New version saved"+(saved.started?" · restarting":""):"Saved. Start the application when ready.");
  }catch(e){$("validation").textContent=e.message}
  finally{$("save").disabled=false}
};
function envEditor(name){
  const v=envVars?.find(x=>x.name===name);
  envName=name;
  $("envTitle").textContent=name?"Set "+name:"Add variable";
  $("envKey").value=name; $("envKey").readOnly=!!name; $("envValue").value="";
  $("envHint").textContent=(v?.set?(v.secret?"Current value is hidden. ":"Current value: "+v.value+". "):"")+
    (data.apps.find(a=>a.id===selected)?.started?"Saving restarts the running app.":"");
  $("envError").textContent="";
  $("envEditor").showModal();
  (name?$("envValue"):$("envKey")).focus();
}
async function saveEnv(changes,label){
  const key=selected, app=data.apps.find(a=>a.id===key);
  const result=await api("apps/"+key+"/env","PATCH",{env:changes});
  envVars=null;
  toast(label+(result.restarted?" · "+app.name+" restarted":""));
  await refresh();
}
$("envForm").onsubmit=async event=>{
  event.preventDefault();
  const name=$("envKey").value.trim(), value=$("envValue").value;
  if(!/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)){$("envError").textContent="Use letters, digits and underscores; do not start with a digit.";return}
  $("envSave").disabled=true;
  try{await saveEnv({[name]:value},name+" saved");$("envEditor").close()}
  catch(e){$("envError").textContent=e.message}
  finally{$("envSave").disabled=false}
};
async function download(){
  const app=data.apps.find(a=>a.id===selected);
  const result=await api("apps/"+selected+"/logs?tail=5000");
  const url=URL.createObjectURL(new Blob([result.logs||""],{type:"text/plain"}));
  const link=Object.assign(document.createElement("a"),{href:url,download:app.name+".log"});
  document.body.append(link); link.click(); link.remove();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
document.addEventListener("input",event=>{
  if(["filter","query"].includes(event.target.id)){
    query=$("query").value;filter=$("filter").value;
    sections.results=table(filtered());$("part-results").innerHTML=sections.results;paintLive();
  }
});
async function perform(target,action,id,run){
  const mark=action+":"+id;
  if(working.has(mark))return;
  working.add(mark); target.disabled=true; target.classList.add("busy");
  try{await run()}catch(error){toast(error.message)}
  finally{working.delete(mark);sections=Object.create(null);await refresh()}
}
document.addEventListener("click",async event=>{
  const target=event.target.closest("[data-action]");
  if(!target||target.disabled)return;
  const {action,id}=target.dataset;
  if(action==="cancel")return target.closest("dialog").close();
  if(action==="folder")return $("folder").click();
  if(action==="range"){range=Number(id);render();return}
  if(["new","edit","settings"].includes(action))return editor(data.apps.find(a=>a.id===id),action==="settings");
  if(action==="envedit")return envEditor(id);
  if(action==="copy"){try{await navigator.clipboard.writeText(logs);toast("Logs copied")}catch{toast("Clipboard unavailable")}return}
  if(action==="logout"){
    try{await api("session","DELETE")}catch{}
    showLogin("Signed out.");return;
  }
  if(action==="refresh"||action==="logrefresh")return refresh();
  if(action==="download")return perform(target,action,selected,download);
  if(action==="follow"){follow=!follow;render();if(follow)await refresh();return}
  if(action==="nav"||action==="open"){
    selected=action==="open"?id:"";page=selected?"Applications":id;
    query=filter=logs=logState="";follow=true;versions=[];envVars=null;
    render();window.scrollTo(0,0);await refresh();return;
  }
  if(action==="envdel"){
    if(!confirm("Remove "+id+"?"+(data.apps.find(a=>a.id===selected)?.started?" The app restarts.":"")))return;
    return perform(target,action,id,()=>saveEnv({[id]:null},id+" removed"));
  }
  if(action==="rollback"||action==="sync"){
    const [key,revision]=id.split(":"), app=data.apps.find(a=>a.id===key);
    if(!confirm(action==="sync"?"Download "+app.name+" from GitHub as a new version"+(app.started?" and restart it":"")+"?":
      "Switch "+app.name+" to this version"+(app.started?" and restart it":"")+"?"))return;
    return perform(target,action,id,async()=>{
      await api("apps/"+key+"/"+action,"POST",action==="rollback"?{revision}:undefined);
      toast(app.name+" · "+(action==="sync"?"synced":"version switched"));
    });
  }
  if(!["start","stop","restart","delete"].includes(action))return;
  const app=data.apps.find(a=>a.id===id);
  if(action==="delete" && !confirm("Permanently delete "+app.name+", all versions, variables, logs, files in /app"+(app.postgres?" and its PostgreSQL database":"")+"?"))return;
  if(action!=="start"&&action!=="delete"&&!confirm(action[0].toUpperCase()+action.slice(1)+" "+app.name+"?"))return;
  return perform(target,action,id,async()=>{
    await api("apps/"+id+(action==="delete"?"":"/"+action),action==="delete"?"DELETE":"POST");
    if(action==="delete")selected="";
    follow=true;
    toast(app.name+" · "+({start:"started",stop:"stopped",restart:"restarted",delete:"deleted"})[action]);
  });
});
// Every 5 s: app pages follow logs, other pages update readings.
setInterval(()=>{if(data&&!document.hidden&&!$("editor").open&&!$("envEditor").open)refresh()},5000);
function takeTicket(){
  const ticket=new URLSearchParams(location.hash.slice(1)).get("login");
  if(ticket)history.replaceState(null,"","/");
  return ticket;
}
// A sign-in link opened in a tab that already shows the console only changes the fragment.
addEventListener("hashchange",()=>{const ticket=takeTicket();if(ticket)signIn(ticket)});
(async()=>{
  const ticket=takeTicket();
  if(ticket)return signIn(ticket);
  try{await enter()}catch(error){showLogin(/Invalid bearer/.test(error.message)?"":error.message)}
})();
