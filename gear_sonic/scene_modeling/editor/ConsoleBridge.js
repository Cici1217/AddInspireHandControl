// Integration layer for RialToGUI 9f01914. Editing, CSG and USDZ export stay upstream.
import * as THREE from 'three';
import {Brush} from 'three-bvh-csg';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
import {MeshoptDecoder} from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import {USDZExporter} from './USDZExporter';
import './ConsoleBridge.css';

function el(tag,text){const n=document.createElement(tag);if(text)n.textContent=text;return n;}
function meshes(editor){return editor.scene.children.filter(o=>o.isMesh&&o.userData.selectable);}
function inventory(editor){
  editor.scene.updateMatrixWorld(true);
  return meshes(editor).map(o=>({id:o.id,uuid:o.uuid,name:o.name,role:o.userData.asset_role||'object',
    source:o.userData.source_file||'RialTo edit',source_sha256:o.userData.source_sha256||null,
    extent_m:new THREE.Box3().setFromObject(o).getSize(new THREE.Vector3()).toArray()}));
}

export function installConsoleBridge(editor){
  window.rialtoEditor=editor;
  const query=new URLSearchParams(window.location.search),id=query.get('project');
  let config,token,revision=0,loaded=false,dirty=false;
  const bar=el('section');bar.id='scene-project-bar';
  const title=el('strong','RialTo 场景编辑器'),status=el('p','正在打开场景…');status.id='scene-project-status';
  const role=el('select');role.id='asset-role';
  for(const [v,label] of [['environment','场景：桌面 / 屏风 / 背景'],['object','新增独立物体']]){const o=el('option',label);o.value=v;role.append(o);}
  role.value=query.get('mode')==='object'?'object':'environment';
  const file=el('input');file.type='file';file.accept='.glb';file.id='scene-asset-file';file.hidden=true;
  const importButton=el('button','导入 GLB 模型'),saveButton=el('button','保存场景'),exportButton=el('button','导出 USDZ');
  const prepareButton=el('button','准备 MuJoCo 导出');prepareButton.id='prepare-mujoco';
  const back=el('a','返回 Scene 建模');back.href='/#modeling';
  const detail=el('div');detail.id='scene-asset-inventory';
  const info=el('p','桌面保持固定，抓取物体设为独立刚体；MuJoCo 使用 convexDecomposition。');
  bar.append(title,back,info,role,importButton,saveButton,prepareButton,exportButton,file,status,detail);
  document.body.append(bar);
  async function api(path,data){
    const r=await fetch('/api/'+path,{method:'POST',headers:{'Content-Type':'application/json','X-Console-Token':token},body:JSON.stringify({config,...data})});
    const result=await r.json();if(!r.ok)throw new Error(result.error||r.statusText);return result;
  }
  function describe(){
    detail.replaceChildren(...inventory(editor).map(o=>el('p',`${o.role==='environment'?'场景':'物体'} · ${o.name} · ${o.extent_m.map(v=>(v*1000).toFixed(3)).join(' × ')} mm`)));
  }
  async function wrapped(fn){
    try{await fn();}catch(e){status.textContent=e.message;console.error(e);throw e;}
  }
  async function importFile(selected){
    if(!loaded)throw new Error('等待场景加载完成');
    const bytes=await selected.arrayBuffer();
    const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))).map(v=>v.toString(16).padStart(2,'0')).join('');
    const gltf=await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(bytes,'');
    gltf.scene.updateMatrixWorld(true);
    const prepared=[];
    // Preserve every GLTF node's world transform. Upstream's simple upload path
    // assumes a particular hierarchy and can drop node transforms / primitives.
    gltf.scene.traverse(o=>{
      if(!o.isMesh)return;
      if(o.isSkinnedMesh||o.morphTargetInfluences?.length||Array.isArray(o.material))throw new Error('请导出静态 GLB；每个 primitive 使用一个材质');
      const geometry=o.geometry.clone().applyMatrix4(o.matrixWorld);
      if(o.matrixWorld.determinant()<0){
        const ix=geometry.index?Array.from(geometry.index.array):Array.from({length:geometry.attributes.position.count},(_,i)=>i);
        for(let i=0;i<ix.length;i+=3)[ix[i+1],ix[i+2]]=[ix[i+2],ix[i+1]];
        geometry.setIndex(ix);
      }
      if(!geometry.attributes.normal)geometry.computeVertexNormals();
      if(!geometry.attributes.uv)geometry.setAttribute('uv',new THREE.Float32BufferAttribute(new Float32Array(geometry.attributes.position.count*2),2));
      if(!o.material.isMeshStandardMaterial)throw new Error('请导出使用标准 PBR 材质的 GLB');
      const mesh=new Brush(geometry,o.material.clone());
      mesh.userData={source_file:selected.name,source_sha256:digest,asset_role:role.value,
                     metrology_status:'unmeasured',collision_method:'convexDecomposition',sdf_resolution:256};
      prepared.push(mesh);
    });
    if(!prepared.length)throw new Error('模型中没有可导入的三角网格');
    for(const mesh of prepared){
      editor.initializeMesh(mesh);
      // Environments remain static; new objects use the paper's rigid defaults.
      mesh.userData.rigid_body=role.value==='object';
      mesh.name=selected.name.replace(/\.glb$/i,'')+'_'+prepared.indexOf(mesh);
      editor.scene.add(mesh);
    }
    editor.scene.updateMatrixWorld(true);dirty=true;describe();
    const bounds=new THREE.Box3();for(const m of meshes(editor))bounds.expandByObject(m);
    const center=bounds.getCenter(new THREE.Vector3()),size=bounds.getSize(new THREE.Vector3()).length();
    editor.controls.target.copy(center);editor.camera.position.copy(center).add(new THREE.Vector3(1,.7,1).multiplyScalar(Math.max(.15,size)));
    editor.camera.near=Math.max(.0001,size/10000);editor.camera.far=Math.max(100,size*10);editor.camera.updateProjectionMatrix();
    status.textContent=`已添加 ${selected.name}，${prepared.length} 个网格组件；点击保存场景。`;
    return inventory(editor);
  }
  async function save(){
    if(!loaded)throw new Error('等待场景加载完成');
    editor.scene.updateMatrixWorld(true);
    const group=new THREE.Group();for(const m of meshes(editor)){const clone=m.clone(false);clone.uuid=m.uuid;group.add(clone);}
    const result=await api('scene-project-save',{id,revision,editor:{schema:'rialto.project.v1',scene:group.toJSON(),
      tree:editor.treeData,objects:inventory(editor),camera:{position:editor.camera.position.toArray(),target:editor.controls.target.toArray()}}});
    revision=result.revision;dirty=false;describe();status.textContent=`已保存 · 版本 ${revision} · ${result.objects.length} 个网格组件`;
    return result;
  }
  async function restore(data){
    const group=await new THREE.ObjectLoader().parseAsync(data.scene);
    const ids=new Map(),objects=new Map(data.objects.map(o=>[o.uuid,o]));
    for(const m of group.children){
      if(!m.isMesh)continue;
      const brush=new Brush(m.geometry,m.material);brush.copy(m,false);brush.uuid=m.uuid;
      const old=objects.get(m.uuid);if(!old)throw new Error('场景物体索引缺失');
      ids.set(old.id,brush.id);editor.scene.add(brush);
    }
    const replacePath=value=>typeof value==='string'?value.replace(/Object_(\d+)(?=[/>])/g,(s,n)=>'Object_'+(ids.get(Number(n))??n)):value;
    const tree=data.tree.map(row=>({...row,id:ids.get(row.id)??row.id,parent:ids.get(row.parent)??row.parent,
      text:typeof row.id==='number'&&ids.has(row.id)?'Object_'+ids.get(row.id):row.text}));
    for(const m of meshes(editor)){
      if(m.userData.parent_id)m.userData.parent_id=ids.get(m.userData.parent_id)??m.userData.parent_id;
      for(const j of m.userData.joint_info||[]){j.body0=replacePath(j.body0);j.body1=replacePath(j.body1);}
    }
    editor.treeData=tree;editor.setTreeData([...tree]);
    if(data.camera){editor.camera.position.fromArray(data.camera.position);editor.controls.target.fromArray(data.camera.target);}
    editor.scene.updateMatrixWorld(true);describe();
  }
  async function prepare(){
    await save();
    const savedRevision=revision;
    editor.scene.updateMatrixWorld(true);
    const bytes=await new USDZExporter().parse(editor.scene,editor.treeData);
    const encoded=await new Promise((resolve,reject)=>{
      const reader=new FileReader();reader.onerror=()=>reject(reader.error);
      reader.onload=()=>resolve(reader.result.split(',')[1]);
      reader.readAsDataURL(new Blob([bytes]));
    });
    await api('scene-project-usd',{id,revision:savedRevision,usdz:encoded});
    status.textContent=`版本 ${savedRevision} 已准备好；返回 Scene 建模，选择此项目生成 MuJoCo 场景。`;
  }
  editor.consoleBridge={save,importFile,inventory:()=>inventory(editor),get loaded(){return loaded;}};
  importButton.onclick=()=>file.click();
  file.onchange=()=>{if(file.files[0])wrapped(()=>importFile(file.files[0])).catch(()=>{});};
  saveButton.onclick=()=>wrapped(save).catch(()=>{});
  prepareButton.onclick=async()=>{prepareButton.disabled=true;try{await wrapped(prepare);}catch{}finally{prepareButton.disabled=false;}};
  exportButton.onclick=()=>wrapped(async()=>{await save();editor.scene.updateMatrixWorld(true);await editor.downloadMesh();status.textContent='已导出 RialTo USDZ（Isaac Sim / PhysX）';}).catch(()=>{});
  // Route upstream local-upload controls through the same exact-transform import.
  editor.previewFile=()=>file.click();
  window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue='';}});
  editor.transformControls.addEventListener('objectChange',()=>{dirty=true;});
  wrapped(async()=>{
    const state=await (await fetch('/api/state')).json();token=state.token;config=state.profiles.profiles[state.profiles.active];
    if(query.get('root'))config={...config,'local.root':query.get('root')};
    if(!id)throw new Error('请从 Scene 建模页面创建或选择场景');
    const data=await api('scene-project-open',{id});revision=data.project.revision;title.textContent=data.project.name+' · RialTo';
    if(data.editor)await restore(data.editor);
    loaded=true;status.textContent=role.value==='object'?'场景已打开，可导入新物体。':'场景已打开，可导入背景扫描。';
  }).catch(()=>{});
}
