// Run with Node and Playwright installed. All traffic stays inside the page fixture.
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");

(async()=>{
  const browser = await chromium.launch(process.env.CHROME_CHANNEL?{channel:process.env.CHROME_CHANNEL}:{});
  try {
    const page=await browser.newPage({viewport:{width:1360,height:890}});
    const errors=[];
    page.on("pageerror",error=>errors.push(String(error)));
    page.on("console",msg=>{if(msg.type()==="error")errors.push(msg.text())});
    page.on("dialog",dialog=>dialog.accept());
    const now=Math.floor(Date.now()/1000);
    const apps=["payments-api","event-consumer","reporting","status-page"].map((name,i)=>({
      id:"app"+i,name,kind:["python","npm","docker","python"][i],started:i===2?null:now-3500-i*840,
      state:i===2?"stopped":"running",env_keys:["MODE"],url:null
    }));
    const history=Array.from({length:91},(_,i)=>[now-(90-i)*20,Object.fromEntries(apps.filter(a=>a.started)
      .map((a,j)=>[a.id,{cpu_cores:.13+.08*Math.sin(i/4+j)+.033*Math.cos(i*1.6)+.02*j,
          memory_bytes:(227+j*18+45*Math.cos(i/6+j)+i*.55)*1048576,pids:4}]))]);
    const data={account:{uid:123,tier:"pro",slots:10,cpu:.5,memory_mib:512,expires:now+86400},
      now,history,apps,operator:true,images:["demo"],egress:true,healthy:true,public:true,
      plans:{free:{slots:1,cpu:.25,memory_mib:256,seconds:10800,stars:0}}};
    let rollbacks=0, syncs=0;
    await page.route("**/*",route=>{
      const req=route.request(), url=new URL(req.url());
      assert.equal(url.origin,"http://localhost");
      const p=url.pathname;
      if(p==="/favicon.ico")return route.fulfill({status:204});
      if(["/","/app.css","/app.js"].includes(p)){
        return route.fulfill({path:path.resolve("saas/web",p==="/"?"index.html":p.slice(1)),
          headers:{"content-security-policy":"default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'none'"}});
      }
      // On load the console probes for a browser session cookie; there is none here.
      if(!req.headers().authorization)return route.fulfill({status:401,json:{error:"Invalid bearer token"}});
      assert.equal(req.headers().authorization,"Bearer fixture");
      assert.equal(req.headers()["x-pymanager"],"1");
      let json={};
      if(p==="/v1/dashboard")json=data;
      else if(p==="/v1/worker")json={capacity:10,active:3,failures:0,states:{running:3},users:1,last_ok:now,history:[]};
      else if(p==="/v1/apps"&&req.method()==="POST"){
        const spec=req.postDataJSON();
        if(spec.git){
          assert.deepEqual(spec,{name:"from-git",kind:"python",env:{},postgres:true,
            git:{url:"https://github.com/me/bot/tree/main/app"},entry:"bot.py"});
          json={...spec,id:"gitapp",state:"stopped",env_keys:[],postgres:true,
            git:{url:"https://github.com/me/bot",branch:"main",path:"app"}};
          apps.push(json);
          return route.fulfill({json});
        }
        assert.equal(spec.env.MODE,"test=1");
        assert.equal(spec.files["main.py"],"print(123)");
        json={...spec,id:"created",state:"stopped",env_keys:["MODE"]};
        apps.push(json);
      }else if(req.method()==="PATCH"){
        assert.deepEqual(req.postDataJSON(),{name:"new-api",env:{MODE:null,LANG:"en"},port:8100,postgres:false});
        json=apps.at(-1);
      }else if(p.endsWith("/revisions"))json=[{revision:"a".repeat(24),created:now,note:"upload",current:true},
        {revision:"b".repeat(24),created:now-60,note:"git",current:false}];
      else if(p.endsWith("/rollback")){assert.deepEqual(req.postDataJSON(),{revision:"b".repeat(24)});rollbacks++;json=apps.at(-1)}
      else if(p.endsWith("/sync")){syncs++;json=apps.at(-1)}
      else if(req.method()==="DELETE"&&p.endsWith("/gitapp"))apps.pop();
      else if(p.endsWith("/logs"))json={logs:"<img src=x onerror=alert(1)> online"};
      else if(p.endsWith("/env")&&req.method()==="GET")json=[{name:"MODE",set:true,value:"<b>x</b>",secret:false,auto:false}];
      else if(p.endsWith("/start")){apps.at(-1).state="running";apps.at(-1).started=now}
      else if(req.method()==="DELETE"&&p.endsWith("/created"))apps.pop();
      else if(p!=="/v1/session")throw Error(p);
      return route.fulfill({json});
    });
    page.setDefaultTimeout(5000);
    const click=name=>page.getByRole("button",{name,exact:true}).first().click();
    await page.goto("http://localhost/");
    await page.click("summary");
    await page.fill("#token","fixture");
    await click("Sign in");
    await page.waitForSelector(".chart svg");
    assert.equal(await page.locator("tbody tr").count(),4);
    if(process.env.PREVIEW)await page.screenshot({path:process.env.PREVIEW});
    await click("Applications");
    await page.fill("#query","event");
    assert.equal(await page.locator("tbody tr").count(),1);
    await click("＋ New application");
    await page.fill("#name","new-api");
    await page.fill("#source","print(123)");
    await page.fill("#env","MODE=test=1");
    await click("Create application");
    await page.waitForSelector("#log");
    await click("Settings");
    await page.fill("#env","-MODE\nLANG=en");
    await page.fill("#port","8100");
    await click("Save settings");
    await page.waitForSelector("#editor",{state:"hidden"});
    await page.getByRole("heading",{name:"Versions"}).waitFor();
    await click("Switch");
    await page.waitForFunction(()=>document.querySelector("#toast")?.textContent.includes("version switched"));
    assert.equal(rollbacks,1);
    await click("Start");
    await page.getByText("online",{exact:false}).first().waitFor();
    assert.equal(await page.locator("#log img").count(),0);
    await page.getByRole("heading",{name:"Environment"}).waitFor();
    assert.equal(await page.locator("#part-env b").count(),0);
    await click("Delete");
    await page.waitForSelector("#query");
    assert.equal(apps.length,4);
    await click("＋ New application");
    await page.fill("#name","from-git");
    await page.selectOption("#origin","git");
    assert(await page.locator("#sources").isHidden());
    await page.fill("#gitUrl","https://github.com/me/bot/tree/main/app");
    await page.fill("#entry","bot.py");
    await page.check("#pg");
    await click("Create application");
    await page.getByText("Git · https://github.com/me/bot @ main /app").waitFor();
    await click("Sync from Git");
    await page.waitForFunction(()=>document.querySelector("#toast")?.textContent.includes("synced"));
    assert.equal(syncs,1);
    await click("Delete");
    await page.waitForSelector("#query");
    assert.equal(apps.length,4);
    await click("Worker");
    await page.getByText("Reconciliation",{exact:true}).waitFor();
    await page.setViewportSize({width:390,height:844});
    for(const nav of ["Overview","Monitoring","Applications","Plans"]){
      await click(nav);
      await page.getByRole("heading",{name:nav==="Plans"?"Plans & billing":nav,exact:true}).first().waitFor();
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),nav);
    }
    await click("Sign out");
    await page.waitForSelector("#auth");
    assert.equal(await page.locator("#content").innerText(),"");
    assert.deepEqual(errors,[]);
    console.log("Console flows passed");
  }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
