// node console_modeling_browser.mjs <playwright module> <url> <artifact directory>
// Read-only acceptance of the RialTo page, including saved legacy workflow values.
import {createRequire} from 'node:module';
import {mkdirSync,writeFileSync} from 'node:fs';
import assert from 'node:assert/strict';
const require=createRequire(import.meta.url),{chromium}=require(process.argv[2]);
const url=process.argv[3],out=process.argv[4];mkdirSync(out,{recursive:true});
const browser=await chromium.launch({headless:true,executablePath:'/opt/google/chrome/chrome',args:['--no-sandbox']});
const errors=[];
try{
  const page=await browser.newPage({viewport:{width:1440,height:1080}});
  page.on('pageerror',e=>errors.push(String(e)));
  await page.route('**/api/state',async route=>{
    const response=await route.fetch(),data=await response.json();
    data.profiles.profiles[data.profiles.active]['modeling.workflow']='mujoco';
    await route.fulfill({response,json:data});
  });
  await page.goto(url.replace(/\/$/,'')+'/#modeling');
  await page.waitForFunction(()=>plan?.feature==='modeling'&&plan.steps.map(s=>s.id).join(',')==='rialto_setup,rialto_tools');
  assert.equal(await page.locator('h1').textContent(),'Scene 建模');
  assert.equal(await page.locator('[data-key="modeling.workflow"]').count(),0);
  assert.deepEqual(await page.locator('.modeling-stage>h3').allTextContents(),[
    '1. 扫描真实场景与物体','2. 在 RialTo GUI 中构建可交互场景','3. 导出到 G1 MuJoCo',
  ]);
  const content=await page.locator('#settings').textContent();
  for(const text of ['Polycam','AR Code','nerfacto + Poisson','0.41 kg','0.5 / 0.5','0.1','SDF，分辨率 256'])assert.ok(content.includes(text),text);
  for(const text of ['RealSense','depth-nerfacto','0.5 mm','SDF 1024'])assert.ok(!content.includes(text),text);
  assert.equal(await page.getByRole('button',{name:'创建并打开场景',exact:true}).count(),1);
  await page.getByRole('button',{name:'刷新场景列表',exact:true}).click();
  await page.waitForFunction(()=>!document.querySelector('.modeling-projects [role="status"]').textContent.includes('正在读取'));
  for(const workflow of ['scan','reference','nerfstudio']){
    await page.evaluate(value=>{config['modeling.workflow']=value;renderSettings();schedulePreview();},workflow);
    await page.waitForFunction(()=>plan?.feature==='modeling'&&plan.steps.map(s=>s.id).join(',')==='rialto_setup,rialto_tools');
    assert.equal(await page.evaluate(()=>config['modeling.workflow']),'rialto');
  }
  await page.locator('.modeling-physics summary').click();
  await page.locator('.modeling-physics').screenshot({path:out+'/rialto-physics.png'});
  await page.locator('.modeling-physics summary').click();
  if(await page.locator('#terminal-toggle').getAttribute('aria-expanded')==='true')await page.locator('#terminal-toggle').click();
  await page.evaluate(()=>{document.querySelector('main').scrollTop=0;window.scrollTo(0,0);});
  await page.screenshot({path:out+'/rialto-modeling-desktop.png',fullPage:true});
  await page.setViewportSize({width:390,height:844});
  await page.evaluate(()=>window.scrollTo(0,0));
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
  assert.equal(await page.getByRole('button',{name:'创建并打开场景',exact:true}).isVisible(),true);
  await page.screenshot({path:out+'/rialto-modeling-mobile.png',fullPage:true});
  assert.deepEqual(errors,[]);
  writeFileSync(out+'/page-result.json',JSON.stringify({legacy_profiles_use_rialto:true,desktop_and_mobile:true,javascript_errors:errors},null,2));
  console.log('RialTo page passed: one workflow, legacy profiles, paper guidance, project controls, desktop and mobile.');
}finally{await browser.close();}
