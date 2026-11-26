// node console_decoupled_browser.mjs <playwright module> <url> <artifact directory>
// Mock only runtime jobs/input. No commands are sent to simulation or hardware.
import {createRequire} from 'node:module';
import {mkdirSync} from 'node:fs';
import assert from 'node:assert/strict';
const require=createRequire(import.meta.url),{chromium}=require(process.argv[2]);
const out=process.argv[4];mkdirSync(out,{recursive:true});
const browser=await chromium.launch({headless:true,executablePath:'/opt/google/chrome/chrome',args:['--no-sandbox']});
try{
  const page=await browser.newPage({viewport:{width:1600,height:1050}}),runtime={jobs:[]},sent=[],errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  await page.route('**/api/jobs',r=>r.fulfill({json:runtime}));
  await page.route('**/api/input',async r=>{
    const {value}=r.request().postDataJSON();sent.push(value);
    const s=runtime.jobs[0].decoupled;
    if(value===']'){s.started=true;s.enabled=true;}
    if(value==='o')s.enabled=false;
    if(value==='w'){s.velocity[0]+=.2;s.policy='Walk';}
    if(value==='z'){s.velocity=[0,0,0];s.policy='Balance';}
    await r.fulfill({json:{ok:true}});
  });
  await page.goto(process.argv[3]);await page.waitForSelector('.step');
  await page.getByRole('button',{name:'解耦控制',exact:true}).click();
  await page.waitForFunction(()=>plan?.feature==='decoupled');
  const plan=await page.evaluate(()=>window.eval('plan')),step=plan.steps.find(s=>s.id==='decoupled');
  const job={id:'decoupled-browser',plan_id:plan.id,step_id:step.id,title:step.title,machine:'local',
    state:'running',ready:true,service:true,ready_pattern:step.ready,inputs:step.inputs,
    outputs:[],command:step.launch_command,pid:0,log_path:'/tmp/mock-decoupled.log',output:'DECOUPLED_READY\n',
    decoupled:{started:false,enabled:false,policy:'Balance',velocity:[0,0,0],height:.74,rpy_deg:[0,0,0],frequency:.75}};
  runtime.jobs.push(job);
  await page.evaluate(j=>{renderJobs({jobs:[j]});selectJob(j.id);},job);
  const pad=page.locator('.decoupled-pad');await pad.waitFor();
  assert.equal(await pad.locator('[data-key="w"]').isDisabled(),true);
  await page.getByRole('button',{name:'启动 / 恢复策略 ]',exact:true}).click();
  await page.waitForFunction(()=>!document.querySelector('.decoupled-pad [data-key="w"]').disabled);
  await pad.locator('[data-key="w"]').click();
  await page.waitForFunction(()=>document.querySelector('.decoupled-pad .current-motion').textContent.includes('Walk'));
  await pad.locator('[data-key="r"]').click();assert.equal(sent.at(-1),'r');
  assert.equal(await page.getByRole('button',{name:'回到首帧 R',exact:true}).count(),0);
  for(const key of ['a','s','d','q','e','1','2','3','4','5','6','7','8','l','b','0','h']){
    await pad.locator(`[data-key="${key}"]`).click();assert.equal(sent.at(-1),key);
  }
  await pad.locator('summary').click();
  assert.match(await pad.textContent(),/实际步频不会随之改变/);
  for(const key of ['n','m']){await pad.locator(`[data-key="${key}"]`).click();assert.equal(sent.at(-1),key);}
  await page.getByRole('button',{name:'启用键盘控制',exact:true}).click();
  let before=sent.length;
  await page.keyboard.down('w');await page.waitForTimeout(100);await page.keyboard.down('w');await page.keyboard.up('w');
  await page.waitForTimeout(100);assert.equal(sent.length,before+1);
  await page.keyboard.press('o');await page.waitForTimeout(100);assert.equal(sent.at(-1),'o');
  await page.waitForFunction(()=>document.querySelector('.decoupled-pad .current-motion').textContent.includes('已暂停'));
  await page.keyboard.press(']');await page.waitForTimeout(100);assert.equal(sent.at(-1),']');
  await page.keyboard.press('z');await page.waitForTimeout(100);assert.equal(sent.at(-1),'z');
  await page.waitForFunction(()=>document.querySelector('.decoupled-pad .current-motion').textContent.startsWith('Balance · 速度 [0.00, 0.00, 0.00]'));
  await page.keyboard.press('Shift+O');await page.waitForTimeout(100);assert.equal(sent.at(-1),'O');
  await page.keyboard.press('Escape');before=sent.length;
  await page.keyboard.press('w');await page.waitForTimeout(100);assert.equal(sent.length,before);
  await page.locator('#language-select').selectOption('ja');
  assert.match(await pad.textContent(),/元の分離身体制御/);
  assert.match(await pad.locator('.current-motion').textContent(),/高さ/);
  await page.locator('#language-select').selectOption('zh-CN');
  await page.screenshot({path:out+'/controls.png',fullPage:true});
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await page.screenshot({path:out+'/mobile.png',fullPage:true});
  // Real plan uses the same SSH configuration; runtime and all inputs remain mocked.
  runtime.jobs=[];await page.evaluate(()=>renderJobs({jobs:[]}));
  await page.setViewportSize({width:1600,height:1050});
  await page.locator('#mode').getByRole('button',{name:'真机',exact:true}).click();
  await page.waitForFunction(()=>plan?.feature==='decoupled'&&plan?.mode==='real');
  const realPlan=await page.evaluate(()=>window.eval('plan'));
  assert.deepEqual(realPlan.steps.map(s=>s.id),['decoupled']);
  assert.equal(realPlan.steps[0].machine,'g1');
  assert.doesNotMatch(await page.locator('#settings').textContent(),/SSH|首次|部署/);
  const instructions=await page.evaluate(()=>operationSteps({id:'decoupled'},'real'));
  assert.ok(instructions.some(s=>s.includes('3 秒接管')));
  assert.ok(!instructions.some(s=>s.includes('在 MuJoCo 窗口按 9')));
  const realJob={...job,id:'decoupled-real-browser',plan_id:realPlan.id,machine:'g1',
    decoupled:{...job.decoupled,mode:'real',starting:true}};
  runtime.jobs.push(realJob);
  await page.evaluate(j=>{renderJobs({jobs:[j]});selectJob(j.id);},realJob);
  await page.waitForFunction(()=>document.querySelector('.decoupled-pad .current-motion').textContent.includes('接管过渡'));
  assert.equal(await pad.locator('[data-key="w"]').isDisabled(),true);
  assert.equal(await pad.locator('[data-key="z"]').isDisabled(),false);
  assert.match(await pad.textContent(),/真机正常停步用 Z/);
  assert.doesNotMatch(await pad.textContent(),/MuJoCo/);
  await page.getByRole('button',{name:'启用键盘控制',exact:true}).click();
  before=sent.length;await page.keyboard.press('w');await page.waitForTimeout(100);assert.equal(sent.length,before);
  await page.keyboard.press('z');await page.waitForTimeout(100);assert.equal(sent.at(-1),'z');
  realJob.decoupled.starting=false;
  await page.evaluate(j=>renderJobs({jobs:[j]}),realJob);
  await page.waitForFunction(()=>!document.querySelector('.decoupled-pad [data-key="w"]').disabled);
  await pad.locator('[data-key="w"]').click();assert.equal(sent.at(-1),'w');
  await page.locator('#language-select').selectOption('ja');
  assert.match(await pad.textContent(),/実機の通常停止/);
  await page.locator('#language-select').selectOption('zh-CN');
  await page.screenshot({path:out+'/real-controls.png',fullPage:true});
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({result:'PASS',sent,errors}));
}finally{await browser.close();}
