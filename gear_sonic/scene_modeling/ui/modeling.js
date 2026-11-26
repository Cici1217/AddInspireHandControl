"use strict";
// RialTo scan/edit workflow, with a MuJoCo backend for the existing G1.
ConsoleSettings.hints['modeling.name']='英文、数字、下划线或连字符；每次导出使用新名称，已有结果不会覆盖。';
function modelingSections(){
  return [{title:'RialTo 场景建模',keys:['@modeling'],
    note:'扫描真实场景 → RialTo GUI 编辑 → G1 MuJoCo。扫描与编辑遵循 RialTo，仿真后端适配你的 G1。'}];
}
function modelingLink(label,url){
  const link=node('a',label);link.href=url;link.target='_blank';link.rel='noopener';return link;
}
function modelingTable(headers,rows){
  const table=node('table',undefined,'modeling-table'),head=node('thead'),body=node('tbody'),heading=node('tr');
  for(const label of headers){const cell=node('th',label);cell.scope='col';heading.append(cell);}
  head.append(heading);
  for(const values of rows){const row=node('tr');for(const value of values)row.append(node('td',value));body.append(row);}
  table.append(head,body);return table;
}
function rialtoProjectsControls(){
  const box=node('div',undefined,'modeling-projects'),notice=node('p','正在读取场景…','section-note');
  notice.setAttribute('role','status');
  const create=node('section',undefined,'modeling-project-card'),existing=node('section',undefined,'modeling-project-card');
  const name=node('input');ConsoleI18n.attr(name,'placeholder','例如：实验室桌面');ConsoleI18n.attr(name,'aria-label','新场景名称');name.maxLength=100;
  const choose=node('select');ConsoleI18n.attr(choose,'aria-label','已有场景');
  const info=node('p',undefined,'section-note'),buttons=node('div');
  let projects=[],ready=false;
  const href=(id,mode)=>'/rialto/?'+new URLSearchParams({project:id,mode,root:absolutePath(config['local.root'])});
  create.append(node('h4','创建场景'),node('p','导入扫描得到的 GLB，在编辑器中分割、摆放和保存。','section-note'),name,
    action('创建并打开场景',async()=>{if(!ready)throw new Error('先执行下方安装 RialTo 编辑器');const p=await api('scene-project-create',{config,name:name.value});window.location.href=href(p.id,'environment');}));
  existing.append(node('h4','继续编辑已有场景'),node('p','打开已保存的场景，或加入单独扫描的物体。','section-note'),choose,info,buttons);
  function selection(){
    const p=projects.find(p=>p.id===choose.value);buttons.replaceChildren();if(!p)return;
    ConsoleI18n.text(info,fmt('版本 {0} · {1} 个背景组件 · {2} 个物体组件',p.revision,p.objects.filter(o=>o.role==='environment').length,p.objects.filter(o=>o.role==='object').length));
    for(const [label,mode] of [['打开场景','environment'],['添加新物体','object']]){
      buttons.append(action(label,()=>{if(!ready)throw new Error('先执行下方安装 RialTo 编辑器');window.location.href=href(p.id,mode);}));
    }
  }
  choose.onchange=selection;
  async function refresh(){
    const selected=choose.value,data=await api('scene-projects',{config});projects=data.projects;ready=data.editor_ready;
    ConsoleI18n.text(notice,ready?'RialTo 编辑器已就绪':'首次使用：执行下方「安装 / 更新 RialTo 作者编辑器」。');
    choose.replaceChildren(...projects.map(p=>{const o=node('option');ConsoleI18n.raw(o,p.name);o.value=p.id;return o;}));choose.disabled=!projects.length;
    if(projects.some(p=>p.id===selected))choose.value=selected;
    if(!projects.length)ConsoleI18n.text(info,'创建第一个场景后，可以在这里继续添加物体。');
    selection();
  }
  const cards=node('div',undefined,'modeling-project-grid');cards.append(create,existing);
  box.append(notice,cards,action('刷新场景列表',refresh,'quiet'));
  refresh().catch(e=>ConsoleI18n.text(notice,e.message));return box;
}
function modelingControls(){
  const box=node('div',undefined,'modeling-paper');
  const scan=node('section',undefined,'modeling-stage');
  scan.append(node('h3','1. 扫描真实场景与物体'),
    node('p','按对象选择一种扫描工具，得到带纹理的三角网格。','section-note'),
    modelingTable(['扫描对象','论文使用的工具','网格输出'],[
      ['房间、厨房等大场景','Polycam','GLTF'],
      ['可环绕 360° 拍摄的独立物体','AR Code','USD'],
      ['盘架等细结构','Nerfstudio 默认 nerfacto + Poisson','OBJ'],
    ]),node('p','将网格转换为 GLB 后导入 RialTo GUI。','section-note'));
  const edit=node('section',undefined,'modeling-stage');
  edit.append(node('h3','2. 在 RialTo GUI 中构建可交互场景'),
    node('p','导入桌面扫描作为固定背景，再导入或切分出可移动物体；调整位置、朝向和米制尺度。G1 导出目前支持固定背景与独立刚体。','section-note'),rialtoProjectsControls());
  const physics=node('details',undefined,'modeling-physics');
  physics.append(node('summary','论文的碰撞与物理参数'),modelingTable(['项目','论文设置'],[
    ['常规碰撞','凸分解：32 个凸包，每个最多 64 个顶点'],
    ['精细盘架的碰撞','SDF，分辨率 256'],
    ['物体质量','0.41 kg'],
    ['静摩擦 / 动摩擦','0.5 / 0.5'],
    ['关节摩擦','0.1'],
  ]),node('p','这是论文参数。MuJoCo 使用显式凸分解，摩擦映射为滑动摩擦；PhysX SDF 和带关节物体暂不支持此导出。实际质量、摩擦与扫描尺度仍需测量校正。','section-note'));
  edit.append(physics);
  const output=node('section',undefined,'modeling-stage');
  output.append(node('h3','3. 导出到 G1 MuJoCo'),
    node('p','先在编辑器点击「准备 MuJoCo 导出」。回到这里选择项目、设置相对 G1 的位置，然后生成并执行下方导出任务。','section-note'),
    modelingExportControls(),
    node('p','论文原版使用 Isaac Sim；这里保留 RialTo 场景编辑与 USDZ，并适配 G1 的 MuJoCo。导出会检查物体质量、落物接触和机器人接口，通过后才加入场景库。','section-note'));
  const sources=node('p',undefined,'modeling-sources');
  const references=[['RialTo 场景构建','https://arxiv.org/html/2403.03949v3#S3.SS2'],['扫描方法','https://arxiv.org/html/2403.03949v3#S12'],['仿真参数','https://arxiv.org/html/2403.03949v3#S8.SS1'],['作者 GUI 教程','https://github.com/real-to-sim-to-real/RialToGUI#tutorial']];
  for(const [i,[label,url]] of references.entries()){if(i)sources.append(document.createTextNode(' · '));sources.append(modelingLink(label,url));}
  box.append(scan,edit,output,sources);return box;
}

function modelingExportControls(){
  const box=node('div',undefined,'modeling-project-card'),choose=node('select'),info=node('p','','section-note'),results=node('div');
  ConsoleI18n.attr(choose,'aria-label','待导出 RialTo 项目');
  let projects=[];
  function selection(){
    const p=projects.find(p=>p.id===choose.value);
    ConsoleI18n.text(info,p?`已准备版本 ${p.revision}`:'尚无可导出项目；在编辑器中保存并准备导出后刷新。');
  }
  choose.onchange=selection;
  async function refresh(){
    const data=await api('scene-projects',{config});
    projects=data.projects.filter(p=>p.revision>0&&p.prepared_revision===p.revision);
    choose.replaceChildren(...projects.map(p=>{const o=node('option');ConsoleI18n.raw(o,p.name);o.value=p.id;return o;}));
    if(projects.some(p=>p.id===config['modeling.project']))choose.value=config['modeling.project'];
    choose.disabled=!projects.length;selection();
    results.replaceChildren(...data.exports.map(e=>node('p',`${e.name} · 版本 ${e.revision} · scenes/inspire/${e.name}/scene.xml`,'output-preview')));
  }
  box.append(node('h4','准备好的场景'),choose,info,
    ...['modeling.name','modeling.alignment'].map(key=>fieldElement(state.fields.find(f=>f.key===key))),
    node('p','先在编辑器校正扫描尺度。这里的 x y z 是转换到 MuJoCo Z 向上坐标后的位置偏移；朝向绕 Z 轴旋转。','section-note'),
    action('生成 MuJoCo 导出任务',()=>{
      const p=projects.find(p=>p.id===choose.value);if(!p)throw new Error('请先准备一个 RialTo 项目');
      config['modeling.workflow']='rialto_export';config['modeling.project']=p.id;config['modeling.revision']=p.revision;
      schedulePreview();message('导出任务已生成，请执行下方「导出并校验 G1 MuJoCo 场景」。');
    }),action('安装 / 检查建模工具',()=>{config['modeling.workflow']='rialto';schedulePreview();},'quiet'),
    action('刷新导出与场景库',refresh,'quiet'),results,
    node('p','导出完成后，在身体控制或遥操的仿真页面，选择 Inspire 和对应场景名称。','section-note'));
  refresh().catch(e=>ConsoleI18n.text(info,e.message));return box;
}
