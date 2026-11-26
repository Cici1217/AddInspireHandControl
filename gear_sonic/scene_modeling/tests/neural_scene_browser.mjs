// Read-only UI verification: no simulator, controller or hardware jobs are started.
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
  await page.goto(url);await page.waitForSelector('[data-key="modeling.workflow"]');
  await page.locator('[data-key="modeling.workflow"]').selectOption('mujoco');
  await page.waitForFunction(()=>plan?.feature==='modeling'&&plan.steps.map(s=>s.id).join(',')==='nerf_mujoco,nerf_validate');
  await page.waitForSelector('.modeling-gallery img');
  await page.waitForFunction(()=>[...document.querySelectorAll('.modeling-gallery img')].every(i=>i.complete&&i.naturalWidth>0));
  assert.ok((await page.locator('#settings').innerText()).includes('polycam_office_20261118'));
  await page.screenshot({path:out+'/web_mujoco.png',fullPage:true});
  await page.getByRole('button',{name:'选用此场景 → 身体控制'}).first().click();
  await page.waitForFunction(()=>plan?.feature==='body'&&plan.steps.some(s=>s.argv.some(a=>a.endsWith('/polycam_office_20261118/scene.xml'))));
  const jobs=await page.evaluate(async()=>await api('jobs'));assert.equal(jobs.jobs.length,0);
  assert.deepEqual(errors,[]);
  writeFileSync(out+'/web_validation.json',JSON.stringify({preview_images_loaded:true,scene_selected:'polycam_office_20261118',body_plan_uses_scene:true,jobs_started:0,javascript_errors:errors},null,2));
  console.log('Neural MuJoCo UI passed: rendered previews, scene selection, no control commands.');
}finally{await browser.close();}
