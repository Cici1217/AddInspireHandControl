// Full author-GUI roundtrip: create scene, append object, reopen, export USDZ.
import {createRequire} from 'node:module';
import {mkdirSync,writeFileSync} from 'node:fs';
import assert from 'node:assert/strict';
const require=createRequire(import.meta.url),{chromium}=require(process.argv[2]),url=process.argv[3],out=process.argv[4];
mkdirSync(out,{recursive:true});
function glb(path,size,translation){
  const vertices=[0,0,0,size,0,0,0,size,0,0,0,size];
  const triangles=[0,2,1,0,1,3,0,3,2,1,2,3];
  const positions=Buffer.from(new Float32Array(vertices).buffer),indices=Buffer.from(new Uint16Array(triangles).buffer),bin=Buffer.concat([positions,indices]);
  const data={asset:{version:'2.0'},scene:0,scenes:[{nodes:[0]}],nodes:[{translation,children:[1]},{mesh:0}],
    meshes:[{primitives:[{attributes:{POSITION:0},indices:1,material:0}]}],materials:[{pbrMetallicRoughness:{baseColorFactor:[.5,.7,.8,1]}}],
    buffers:[{byteLength:bin.length}],bufferViews:[{buffer:0,byteOffset:0,byteLength:positions.length},{buffer:0,byteOffset:positions.length,byteLength:indices.length}],
    accessors:[{bufferView:0,componentType:5126,count:4,type:'VEC3',min:[0,0,0],max:[size,size,size]},{bufferView:1,componentType:5123,count:12,type:'SCALAR'}]};
  let json=Buffer.from(JSON.stringify(data));json=Buffer.concat([json,Buffer.alloc((4-json.length%4)%4,32)]);
  const header=Buffer.alloc(12),jh=Buffer.alloc(8),bh=Buffer.alloc(8);header.writeUInt32LE(0x46546c67);header.writeUInt32LE(2,4);header.writeUInt32LE(28+json.length+bin.length,8);
  jh.writeUInt32LE(json.length);jh.writeUInt32LE(0x4e4f534a,4);bh.writeUInt32LE(bin.length);bh.writeUInt32LE(0x004e4942,4);
  writeFileSync(path,Buffer.concat([header,jh,json,bh,bin]));
}
glb(out+'/background.glb',.4,[.123456,.72,-.31]);glb(out+'/object.glb',.11,[.2,.8,-.2]);
const browser=await chromium.launch({headless:true,executablePath:'/opt/google/chrome/chrome',args:['--no-sandbox','--enable-unsafe-swiftshader']});
const page=await browser.newPage({viewport:{width:1500,height:1000},acceptDownloads:true});const errors=[];page.on('pageerror',e=>errors.push(String(e)));
try{
  await page.goto(url+'/#modeling');await page.waitForSelector('[aria-label="新场景名称"]');
  await page.getByLabel('新场景名称').fill('RialTo 软件验收 '+Date.now());await page.getByRole('button',{name:'创建并打开场景'}).click();
  await page.waitForFunction(()=>window.rialtoEditor?.consoleBridge.loaded);
  const projectUrl=page.url();
  await page.locator('#scene-asset-file').setInputFiles(out+'/background.glb');
  await page.waitForFunction(()=>window.rialtoEditor.consoleBridge.inventory().length===1);
  const before=await page.evaluate(()=>{const e=window.rialtoEditor,m=e.scene.children.find(o=>o.isMesh&&o.userData.selectable);return {inventory:e.consoleBridge.inventory(),vertices:Array.from(m.geometry.attributes.position.array)};});
  assert.ok(Math.abs(before.vertices[0]-.123456)<1e-7);assert.ok(Math.abs(before.vertices[1]-.72)<1e-7);
  await page.getByRole('button',{name:'保存场景',exact:true}).click();await page.waitForFunction(()=>document.querySelector('#scene-project-status').textContent.includes('版本 1'));
  await page.goto(projectUrl.replace('mode=environment','mode=object'));await page.waitForFunction(()=>window.rialtoEditor?.consoleBridge.loaded);
  await page.locator('#scene-asset-file').setInputFiles(out+'/object.glb');await page.waitForFunction(()=>window.rialtoEditor.consoleBridge.inventory().length===2);
  const defaults=await page.evaluate(()=>{
    const m=window.rialtoEditor.scene.children.find(o=>o.userData.asset_role==='object');
    return {collision:m.userData.collision_method,resolution:m.userData.sdf_resolution,mass:m.userData.mass,rigid:m.userData.rigid_body};
  });
  assert.deepEqual(defaults,{collision:'convexDecomposition',resolution:256,mass:.41,rigid:true});
  await page.getByRole('button',{name:'保存场景',exact:true}).click();await page.waitForFunction(()=>document.querySelector('#scene-project-status').textContent.includes('版本 2'));
  await page.reload();await page.waitForFunction(()=>window.rialtoEditor?.consoleBridge.loaded);
  const after=await page.evaluate(()=>{const e=window.rialtoEditor,m=e.scene.children.find(o=>o.userData.asset_role==='environment');return {inventory:e.consoleBridge.inventory(),vertices:Array.from(m.geometry.attributes.position.array)};});
  assert.deepEqual(after.vertices,before.vertices);assert.equal(after.inventory.filter(o=>o.role==='object').length,1);
  const downloadPromise=page.waitForEvent('download');await page.getByRole('button',{name:'导出 USDZ',exact:true}).click();
  const download=await downloadPromise;await download.saveAs(out+'/scene.usdz');
  // The thin-structure option remains explicit and survives saving / reopening.
  await page.evaluate(()=>{const m=window.rialtoEditor.scene.children.find(o=>o.userData.asset_role==='object');m.userData.collision_method='sdf';m.userData.sdf_resolution=256;});
  await page.getByRole('button',{name:'保存场景',exact:true}).click();
  await page.waitForFunction(()=>document.querySelector('#scene-project-status').textContent.includes('版本 4'));
  await page.reload();await page.waitForFunction(()=>window.rialtoEditor?.consoleBridge.loaded);
  assert.equal(await page.evaluate(()=>window.rialtoEditor.scene.children.find(o=>o.userData.asset_role==='object').userData.collision_method),'sdf');
  const sdfPromise=page.waitForEvent('download');await page.getByRole('button',{name:'导出 USDZ',exact:true}).click();
  await (await sdfPromise).saveAs(out+'/scene-sdf.usdz');
  await page.screenshot({path:out+'/rialto_roundtrip.png'});assert.deepEqual(errors,[]);
  writeFileSync(out+'/result.json',JSON.stringify({projectUrl,before,after,defaults,errors},null,2));
  console.log('RialTo author GUI passed: exact import transforms, background preservation, append, save/reload, USDZ export.');
}finally{await browser.close();}
